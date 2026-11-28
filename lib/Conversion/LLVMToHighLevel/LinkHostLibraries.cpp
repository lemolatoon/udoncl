#include "VRC/Conversion/LLVMToHighLevel/LinkHostLibraries.h"
#include "VRC/Conversion/LLVMToHighLevel/Passes.h"
#include "VRC/Dialect/UdonHL/UdonHLDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include <deque>
#include <memory>
#include <optional>

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_LINKHOSTLIBRARIESPASS
#include "VRC/Conversion/LLVMToHighLevel/Passes.h.inc"

namespace {

//===----------------------------------------------------------------------===//
// Per-op symbol hooks
//===----------------------------------------------------------------------===//

// What a top-level symbol contributes to linking. A declaration names a
// symbol defined elsewhere; a local definition (a C static) binds only to
// references from its own module; a public definition can satisfy any
// module's references.
enum class SymbolRole { Declaration, LocalDefinition, PublicDefinition };

bool isLocalLinkage(LLVM::Linkage linkage) {
  return linkage == LLVM::Linkage::Internal ||
         linkage == LLVM::Linkage::Private;
}

SymbolRole definitionRole(bool local) {
  return local ? SymbolRole::LocalDefinition : SymbolRole::PublicDefinition;
}

SymbolRole classifySymbol(Operation *op) {
  return llvm::TypeSwitch<Operation *, SymbolRole>(op)
      .Case<LLVM::LLVMFuncOp>([](LLVM::LLVMFuncOp function) {
        // weak, linkonce_odr, ... definitions are public definitions.
        if (function.isExternal())
          return SymbolRole::Declaration;
        return definitionRole(isLocalLinkage(function.getLinkage()));
      })
      .Case<LLVM::GlobalOp>([](LLVM::GlobalOp global) {
        bool initialized =
            global.getValueOrNull() || !global.getInitializerRegion().empty();
        LLVM::Linkage linkage = global.getLinkage();
        if (!initialized && (linkage == LLVM::Linkage::External ||
                             linkage == LLVM::Linkage::ExternWeak))
          return SymbolRole::Declaration;
        return definitionRole(isLocalLinkage(linkage));
      })
      .Case<LLVM::AliasOp>([](LLVM::AliasOp alias) {
        return definitionRole(isLocalLinkage(alias.getLinkage()));
      })
      .Case<LLVM::IFuncOp>([](LLVM::IFuncOp ifunc) {
        return definitionRole(isLocalLinkage(ifunc.getLinkage()));
      })
      .Case<func::FuncOp>([](func::FuncOp function) {
        // A private func.func declaration still names an external symbol.
        if (function.isDeclaration())
          return SymbolRole::Declaration;
        return definitionRole(!function.isPublic());
      })
      .Case<udonhl::GlobalOp>([](udonhl::GlobalOp global) {
        // An external udonhl.global has no initializer: it declares storage
        // defined elsewhere.
        return global.getLinkage() == "internal" ? SymbolRole::LocalDefinition
                                                 : SymbolRole::Declaration;
      })
      .Default([](Operation *op) {
        auto symbol = cast<SymbolOpInterface>(op);
        if (symbol.isDeclaration())
          return SymbolRole::Declaration;
        return definitionRole(!symbol.isPublic());
      });
}

// Describes a library symbol form the linker cannot pull, or nullopt.
std::optional<StringRef> unsupportedForm(Operation *op) {
  return llvm::TypeSwitch<Operation *, std::optional<StringRef>>(op)
      .Case<LLVM::AliasOp>(
          [](auto) -> std::optional<StringRef> { return "with an LLVM alias"; })
      .Case<LLVM::IFuncOp>(
          [](auto) -> std::optional<StringRef> { return "with an LLVM ifunc"; })
      .Case<LLVM::ComdatOp>(
          [](auto) -> std::optional<StringRef> { return "as an LLVM comdat"; })
      .Case<LLVM::LLVMFuncOp, LLVM::GlobalOp>(
          [](auto op) -> std::optional<StringRef> {
            if (op.getComdat())
              return StringRef("in a comdat");
            return std::nullopt;
          })
      .Default([](Operation *) { return std::nullopt; });
}

// Makes a pulled definition invisible outside the program.
void makeInternal(Operation *op) {
  llvm::TypeSwitch<Operation *>(op)
      .Case<LLVM::LLVMFuncOp, LLVM::GlobalOp>([](auto op) {
        op.setLinkage(LLVM::Linkage::Internal);
        // LLVM requires local linkage to use the default visibility.
        op.setVisibility_(LLVM::Visibility::Default);
      })
      .Case<func::FuncOp>([](func::FuncOp function) { function.setPrivate(); })
      .Case<udonhl::GlobalOp>(
          [](udonhl::GlobalOp global) { global.setLinkage("internal"); })
      .Default([](Operation *op) {
        SymbolTable::setSymbolVisibility(op, SymbolTable::Visibility::Private);
      });
}

// The type two symbols bound to one name must agree on, or null if the op
// has none the linker knows.
Type symbolType(Operation *op) {
  return llvm::TypeSwitch<Operation *, Type>(op)
      .Case<FunctionOpInterface>([](FunctionOpInterface function) {
        return function.getFunctionType();
      })
      .Case<LLVM::GlobalOp>(
          [](LLVM::GlobalOp global) { return global.getGlobalType(); })
      .Case<udonhl::GlobalOp>(
          [](udonhl::GlobalOp global) { return global.getStorageType(); })
      .Default([](Operation *) { return Type(); });
}

//===----------------------------------------------------------------------===//
// Linker
//===----------------------------------------------------------------------===//

class HostLinker {
public:
  HostLinker(ModuleOp program, ArrayRef<HostLibrary> libraries)
      : program(program), programSymbols(program), sources(libraries) {
    for (const HostLibrary &library : libraries)
      librarySymbols.push_back(std::make_unique<SymbolTable>(library.module));
  }

  LogicalResult run();

private:
  // A reference to resolve; `library` is the index of the library whose
  // pulled code made it, or nullopt for a program reference.
  struct Request {
    std::optional<unsigned> library;
    StringAttr name;
    Operation *user;
  };
  struct Pulled {
    unsigned library;
    Operation *op;
    // False for a library declaration copied unchanged.
    bool definition;
  };

  LogicalResult enqueueReferences(Operation *op,
                                  std::optional<unsigned> library);
  LogicalResult process(const Request &request);
  FailureOr<Operation *> resolve(StringAttr name, Operation *user);
  LogicalResult pull(unsigned library, Operation *op, Operation *user);
  LogicalResult checkSupported(unsigned library, Operation *op,
                               Operation *user);
  LogicalResult checkLibraryBinding(unsigned library, Operation *expected,
                                    Operation *actual);
  LogicalResult materialize();

  StringRef libraryName(unsigned library) const {
    return sources[library].name;
  }

  ModuleOp program;
  SymbolTable programSymbols;
  ArrayRef<HostLibrary> sources;
  SmallVector<std::unique_ptr<SymbolTable>> librarySymbols;

  std::deque<Request> worklist;
  // The symbol every public name resolves to: a program symbol, a pulled
  // library definition, a copied library declaration, or null.
  DenseMap<StringAttr, Operation *> resolved;
  SmallVector<Pulled> pulled;
  DenseSet<Operation *> pulledOps;
  SmallVector<Operation *> replacedDeclarations;
};

LogicalResult HostLinker::enqueueReferences(Operation *op,
                                            std::optional<unsigned> library) {
  std::optional<SymbolTable::UseRange> uses = SymbolTable::getSymbolUses(op);
  if (!uses)
    return op->emitError(
        "cannot enumerate the symbol references of this operation");
  for (const SymbolTable::SymbolUse &use : *uses)
    worklist.push_back(
        {library, use.getSymbolRef().getRootReference(), use.getUser()});
  return success();
}

LogicalResult HostLinker::run() {
  for (Operation &op : program.getBody()->getOperations())
    if (failed(enqueueReferences(&op, std::nullopt)))
      return failure();
  program->getAttrDictionary().walk([&](SymbolRefAttr reference) {
    worklist.push_back(
        {std::nullopt, reference.getRootReference(), program.getOperation()});
  });
  while (!worklist.empty()) {
    Request request = worklist.front();
    worklist.pop_front();
    if (failed(process(request)))
      return failure();
  }
  return materialize();
}

LogicalResult HostLinker::process(const Request &request) {
  Operation *own = nullptr;
  if (request.library) {
    own = librarySymbols[*request.library]->lookup(request.name);
    // A library static binds only to references from its own library.
    if (own && classifySymbol(own) == SymbolRole::LocalDefinition)
      return pull(*request.library, own, request.user);
  }
  FailureOr<Operation *> target = resolve(request.name, request.user);
  if (failed(target))
    return failure();
  if (!request.library || !own)
    return success();
  if (!*target) {
    // Nothing defines the symbol: keep pulled code valid with the
    // library's own declaration, for a later pass to resolve or report.
    if (classifySymbol(own) != SymbolRole::Declaration)
      return success();
    resolved[request.name] = own;
    pulledOps.insert(own);
    pulled.push_back({*request.library, own, /*definition=*/false});
    return success();
  }
  if (*target == own)
    return success();
  if ((*target)->getParentOp() == program.getOperation() &&
      classifySymbol(*target) == SymbolRole::LocalDefinition)
    return request.user->emitError()
           << "host library '" << libraryName(*request.library)
           << "' references '" << request.name.getValue()
           << "', which the program defines with internal linkage";
  return checkLibraryBinding(*request.library, own, *target);
}

FailureOr<Operation *> HostLinker::resolve(StringAttr name, Operation *user) {
  if (auto it = resolved.find(name); it != resolved.end())
    return it->second;
  Operation *own = programSymbols.lookup(name);
  if (own && classifySymbol(own) != SymbolRole::Declaration)
    return resolved[name] = own;

  SmallVector<std::pair<unsigned, Operation *>, 2> definitions;
  for (unsigned library = 0; library < librarySymbols.size(); ++library)
    if (Operation *op = librarySymbols[library]->lookup(name))
      if (classifySymbol(op) == SymbolRole::PublicDefinition)
        definitions.push_back({library, op});
  if (definitions.empty())
    return resolved[name] = own;
  if (definitions.size() > 1) {
    InFlightDiagnostic diagnostic = user->emitError()
                                    << "'" << name.getValue()
                                    << "' is defined by host library '"
                                    << libraryName(definitions[0].first)
                                    << "' and by host library '"
                                    << libraryName(definitions[1].first) << "'";
    diagnostic.attachNote(definitions[0].second->getLoc())
        << "first definition";
    diagnostic.attachNote(definitions[1].second->getLoc())
        << "second definition";
    return failure();
  }

  auto [library, definition] = definitions.front();
  if (failed(checkSupported(library, definition, user)))
    return failure();
  if (own) {
    Type declared = symbolType(own);
    Type defined = symbolType(definition);
    if (own->getName() != definition->getName()) {
      InFlightDiagnostic diagnostic =
          own->emitError() << "'" << name.getValue() << "' is declared as '"
                           << own->getName() << "' but host library '"
                           << libraryName(library) << "' defines it as '"
                           << definition->getName() << "'";
      diagnostic.attachNote(definition->getLoc()) << "library definition";
      return diagnostic;
    }
    if (declared && defined && declared != defined) {
      InFlightDiagnostic diagnostic =
          own->emitError() << "'" << name.getValue()
                           << "' is declared with type " << declared
                           << " but host library '" << libraryName(library)
                           << "' defines it with type " << defined;
      diagnostic.attachNote(definition->getLoc()) << "library definition";
      return diagnostic;
    }
    replacedDeclarations.push_back(own);
  }
  resolved[name] = definition;
  if (failed(pull(library, definition, user)))
    return failure();
  return definition;
}

LogicalResult HostLinker::pull(unsigned library, Operation *op,
                               Operation *user) {
  if (!pulledOps.insert(op).second)
    return success();
  if (failed(checkSupported(library, op, user)))
    return failure();
  pulled.push_back({library, op, /*definition=*/true});
  return enqueueReferences(op, library);
}

LogicalResult HostLinker::checkSupported(unsigned library, Operation *op,
                                         Operation *user) {
  std::optional<StringRef> form = unsupportedForm(op);
  if (!form)
    return success();
  return user->emitError() << "host library '" << libraryName(library)
                           << "' defines '"
                           << SymbolTable::getSymbolName(op).getValue() << "' "
                           << *form
                           << ", which LinkHostLibraries does not support";
}

LogicalResult HostLinker::checkLibraryBinding(unsigned library,
                                              Operation *expected,
                                              Operation *actual) {
  Type expectedType = symbolType(expected);
  Type actualType = symbolType(actual);
  if (expected->getName() == actual->getName() &&
      (!expectedType || !actualType || expectedType == actualType))
    return success();
  InFlightDiagnostic diagnostic =
      expected->emitError()
      << "host library '" << libraryName(library) << "' expects '"
      << SymbolTable::getSymbolName(expected).getValue() << "' to be a '"
      << expected->getName() << "'";
  if (expectedType)
    diagnostic << " of type " << expectedType;
  diagnostic << " but it resolves to a '" << actual->getName() << "'";
  if (actualType)
    diagnostic << " of type " << actualType;
  diagnostic.attachNote(actual->getLoc()) << "resolved symbol";
  return diagnostic;
}

LogicalResult HostLinker::materialize() {
  // Names a pulled static must not take: every program symbol and every
  // public name some reference resolves (or fails to resolve) to.
  llvm::StringSet<> reserved;
  for (Operation &op : program.getBody()->getOperations())
    if (auto name =
            op.getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()))
      reserved.insert(name.getValue());
  for (auto &entry : resolved)
    reserved.insert(entry.first.getValue());

  // A renamed static also avoids every name of its own library, so renaming
  // one static never captures the references to another.
  DenseMap<unsigned, SmallVector<std::pair<StringAttr, StringAttr>>> renames;
  for (const Pulled &entry : pulled) {
    if (!entry.definition ||
        classifySymbol(entry.op) != SymbolRole::LocalDefinition)
      continue;
    StringAttr name = SymbolTable::getSymbolName(entry.op);
    if (reserved.insert(name.getValue()).second)
      continue;
    unsigned counter = 0;
    SmallString<64> unique = SymbolTable::generateSymbolName<64>(
        name.getValue(),
        [&](StringRef candidate) {
          return reserved.contains(candidate) ||
                 librarySymbols[entry.library]->lookup(candidate);
        },
        counter);
    reserved.insert(unique);
    renames[entry.library].push_back(
        {name, StringAttr::get(program.getContext(), unique)});
  }

  // Copy the pulled symbols of each library into a scratch module and rename
  // there: the region form of replaceAllSymbolUses also rewrites references
  // held by the top-level ops themselves (for example the relocations of a
  // udonhl.global), and only the pulled copies are touched.
  SmallVector<OwningOpRef<ModuleOp>> scratch;
  for (const HostLibrary &library : sources)
    scratch.push_back(ModuleOp::create(library.module->getLoc()));
  SmallVector<Operation *> copies;
  for (const Pulled &entry : pulled) {
    Operation *copy = entry.op->clone();
    scratch[entry.library]->getBody()->push_back(copy);
    copies.push_back(copy);
  }
  for (auto &[library, pairs] : renames) {
    Region &region = scratch[library]->getBodyRegion();
    for (auto [from, to] : pairs) {
      if (failed(SymbolTable::replaceAllSymbolUses(from, to, &region)))
        return emitError(sources[library].module->getLoc())
               << "cannot rename the references to '" << from.getValue()
               << "' pulled from host library '" << libraryName(library) << "'";
      if (Operation *symbol = SymbolTable::lookupSymbolIn(
              scratch[library]->getOperation(), from))
        SymbolTable::setSymbolName(symbol, to);
    }
  }

  for (Operation *declaration : replacedDeclarations)
    declaration->erase();
  for (auto [entry, copy] : llvm::zip_equal(pulled, copies)) {
    if (entry.definition)
      makeInternal(copy);
    copy->remove();
    program.getBody()->push_back(copy);
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Object linking of nested recovered Host libraries
//===----------------------------------------------------------------------===//

constexpr StringLiteral objectLibraryAttribute = "udoncl.host_library";

/// Merges the recovered Host library `library`, nested in `destination`, into
/// it and erases it, as the LLVM linker links an object file: the whole
/// library is kept, only symbols of external linkage resolve by name, and a
/// local symbol of either module that shares a name with a symbol of the
/// other is renamed, the library's own first. Recovery accepts only external,
/// internal and private linkage (weak and linkonce symbols fail it), so there
/// is nothing else to resolve.
LogicalResult linkObjectLibrary(ModuleOp destination, ModuleOp library) {
  for (NamedAttribute attribute : library->getAttrs())
    if (attribute.getName() != objectLibraryAttribute &&
        !destination->hasAttr(attribute.getName()))
      destination->setAttr(attribute.getName(), attribute.getValue());

  SymbolTable symbols(destination);
  SymbolTable librarySymbols(library);
  // Rename every colliding local symbol before anything moves, so each
  // module's references still name its own symbols: a library local takes
  // a name neither module has, and so does a Host local that a library
  // declaration or external definition shares its name with.
  for (Operation &operation : library.getBody()->getOperations()) {
    auto symbol = dyn_cast<SymbolOpInterface>(&operation);
    if (!symbol)
      continue;
    Operation *existing = symbols.lookup(symbol.getName());
    if (!existing)
      continue;
    FailureOr<StringAttr> renamed =
        classifySymbol(&operation) == SymbolRole::LocalDefinition
            ? librarySymbols.renameToUnique(&operation, {&symbols})
        : classifySymbol(existing) == SymbolRole::LocalDefinition
            ? symbols.renameToUnique(existing, {&librarySymbols})
            : FailureOr<StringAttr>(StringAttr());
    if (failed(renamed))
      return operation.emitError("cannot rename Host library symbol ")
             << symbol.getName();
  }

  for (Operation &operation :
       llvm::make_early_inc_range(library.getBody()->getOperations())) {
    auto symbol = dyn_cast<SymbolOpInterface>(&operation);
    if (!symbol) {
      operation.moveBefore(destination.getBody(), destination.getBody()->end());
      continue;
    }
    // Only a declaration or an external definition of either side is left
    // under a shared name: a library function replaces the Host's
    // declaration of it, an external definition in both modules fails, as
    // in the LLVM linker, and any other library symbol is dropped for the
    // Host's.
    if (Operation *existing = symbols.lookup(symbol.getName())) {
      auto existingFunction = dyn_cast<func::FuncOp>(existing);
      auto libraryFunction = dyn_cast<func::FuncOp>(&operation);
      if (classifySymbol(&operation) == SymbolRole::PublicDefinition &&
          classifySymbol(existing) == SymbolRole::PublicDefinition)
        return operation.emitError("Host library redefines ")
               << symbol.getName() << ", which the Host defines";
      if (existingFunction && libraryFunction &&
          existingFunction.isDeclaration()) {
        if (existingFunction.getFunctionType() !=
            libraryFunction.getFunctionType())
          return existingFunction.emitError(
                     "Host library definition has a mismatched ABI for ")
                 << symbol.getName() << ": expected "
                 << existingFunction.getFunctionType() << ", recovered "
                 << libraryFunction.getFunctionType();
        symbols.erase(existingFunction);
      } else {
        operation.erase();
        continue;
      }
    }
    operation.moveBefore(destination.getBody(), destination.getBody()->end());
    symbols.insert(&operation);
  }
  library.erase();
  return success();
}

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

struct LoadedHostLibrary {
  std::string path;
  OwningOpRef<ModuleOp> module;
};

struct LinkHostLibrariesPass
    : impl::LinkHostLibrariesPassBase<LinkHostLibrariesPass> {
  LinkHostLibrariesPass() = default;
  explicit LinkHostLibrariesPass(LinkHostLibrariesPassOptions options)
      : Base(std::move(options)) {}
  LinkHostLibrariesPass(const LinkHostLibrariesPass &other)
      : Base(other), loaded(other.loaded) {}

  // Libraries are parsed before the pass manager enters multi-threaded
  // execution, so the dialects they use can still be loaded.
  LogicalResult initialize(MLIRContext *context) override {
    auto modules = std::make_shared<SmallVector<LoadedHostLibrary>>();
    for (const std::string &path : libraries) {
      OwningOpRef<ModuleOp> module = loadHostLibrary(path, context);
      if (!module)
        return failure();
      modules->push_back({path, std::move(module)});
    }
    loaded = std::move(modules);
    return success();
  }

  void runOnOperation() override {
    // Objects first, then archives, as in the LLVM linker: the archive
    // members resolve the references of the Host and of every merged
    // object.
    ModuleOp module = getOperation();
    SmallVector<ModuleOp> objects;
    for (ModuleOp object : module.getOps<ModuleOp>())
      if (object->hasAttr(objectLibraryAttribute))
        objects.push_back(object);
    for (ModuleOp object : objects)
      if (failed(linkObjectLibrary(module, object)))
        return signalPassFailure();

    if (!loaded || loaded->empty())
      return;
    SmallVector<HostLibrary> views;
    for (LoadedHostLibrary &library : *loaded)
      views.push_back({library.path, library.module.get()});
    if (failed(linkHostLibraries(module, views)))
      signalPassFailure();
  }

  std::shared_ptr<SmallVector<LoadedHostLibrary>> loaded;
};

} // namespace

LogicalResult linkHostLibraries(ModuleOp program,
                                ArrayRef<HostLibrary> libraries) {
  return HostLinker(program, libraries).run();
}

OwningOpRef<ModuleOp> loadHostLibrary(StringRef path, MLIRContext *context) {
  // parseSourceFile accepts both textual MLIR and MLIR bytecode.
  OwningOpRef<ModuleOp> module =
      parseSourceFile<ModuleOp>(path, ParserConfig(context));
  if (!module)
    emitError(UnknownLoc::get(context))
        << "cannot load host library '" << path << "'";
  return module;
}

} // namespace vrc
