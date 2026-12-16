// Folds the constant model name of every UdonONNX session into the index of
// its model, and the constant tensor name of every UdonONNX bind into the
// index of its graph input or output. A session or a bind whose name is only
// known at run time would need a run-time lookup and would store into a
// session slot the static Device resource analysis cannot tell apart, so it
// is rejected. Every bind, run and release then names the model of its
// session, so the generated dispatcher each reaches is a compile-time
// constant. In a Host of several models (vrc-link-onnx-hosts) the model of a
// session is that of the udononnxCreateSession storing into the variable the
// session is loaded from.
#include "ONNXModels.h"
#include "VRC/Analysis/HostPointsTo.h"
#include "VRC/Conversion/Passes.h"
#include "VRC/Dialect/UdonHL/UdonHLDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringExtras.h"
#include <map>
#include <optional>
#include <string>
using namespace mlir;
namespace vrc {
#define GEN_PASS_DEF_RESOLVEONNXMODELNAMESPASS
#define GEN_PASS_DEF_RESOLVEONNXTENSORNAMESPASS
#define GEN_PASS_DEF_SPECIALIZEONNXSESSIONCONSTRUCTORSPASS
#include "VRC/Conversion/Passes.h.inc"
namespace {
namespace host = ::vrc::udonhl;

/// The NUL-terminated string the pointer `name` addresses in a constant
/// byte global (its address moved by constant byte offsets).
std::optional<std::string> constantString(Value name, SymbolTable &symbols) {
  int64_t offset = 0;
  while (auto add = name.getDefiningOp<host::PtrAddOp>()) {
    APInt delta;
    if (!matchPattern(add.getByteOffset(), m_ConstantInt(&delta)))
      return std::nullopt;
    offset += delta.getSExtValue();
    name = add.getPointer();
  }
  auto address = name.getDefiningOp<host::AddressOfOp>();
  if (!address)
    return std::nullopt;
  auto global =
      symbols.lookup<host::GlobalOp>(address.getGlobalAttr().getValue());
  auto bytes =
      global ? dyn_cast_or_null<DenseI8ArrayAttr>(global.getInitialValueAttr())
             : DenseI8ArrayAttr();
  if (!global || !global.getConstant() || global.getRelocations() || !bytes ||
      offset < 0 || offset >= static_cast<int64_t>(bytes.size()))
    return std::nullopt;
  std::string text;
  for (int8_t byte : bytes.asArrayRef().drop_front(offset)) {
    if (!byte)
      return text;
    text.push_back(static_cast<char>(byte));
  }
  return std::nullopt;
}

/// The index of the graph tensor `name` among `tensors` (the inputs or
/// outputs of an ONNX binding).
std::optional<int64_t> tensorIndex(ArrayAttr tensors, StringRef name) {
  for (Attribute attribute : tensors) {
    auto tensor = dyn_cast<DictionaryAttr>(attribute);
    auto tensorName = tensor ? tensor.getAs<StringAttr>("name") : StringAttr();
    auto index = tensor ? tensor.getAs<IntegerAttr>("index") : IntegerAttr();
    if (tensorName && index && tensorName.getValue() == name)
      return index.getInt();
  }
  return std::nullopt;
}

std::string tensorNames(ArrayAttr tensors) {
  SmallVector<std::string> names;
  for (Attribute attribute : tensors)
    if (auto tensor = dyn_cast<DictionaryAttr>(attribute))
      if (auto name = tensor.getAs<StringAttr>("name"))
        names.push_back(("\"" + name.getValue() + "\"").str());
  return names.empty() ? std::string("none") : llvm::join(names, ", ");
}

/// Declares `name` with the operand and result types of `call` unless the
/// module has it.
void declareLike(ModuleOp module, SymbolTable &symbols, func::CallOp call,
                 StringRef name, ValueRange operands) {
  if (symbols.lookup(name))
    return;
  OpBuilder builder(module.getBodyRegion());
  builder.setInsertionPointToEnd(module.getBody());
  auto declaration = func::FuncOp::create(
      builder, call.getLoc(), name,
      FunctionType::get(module.getContext(), operands.getTypes(),
                        call.getResultTypes()));
  declaration.setPrivate();
  symbols.insert(declaration);
}

struct ResolveONNXModelNamesPass
    : impl::ResolveONNXModelNamesPassBase<ResolveONNXModelNamesPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    FailureOr<ONNXModels> models = getONNXModels(module);
    if (failed(models))
      return signalPassFailure();
    if (models->empty())
      return;
    SmallVector<func::CallOp> creates;
    module.walk([&](func::CallOp call) {
      if (call.getCallee() == "udononnxCreateSession")
        creates.push_back(call);
    });
    if (creates.empty())
      return;
    for (DictionaryAttr binding : models->bindings)
      if (!binding.getAs<StringAttr>("model_name") ||
          !binding.getAs<IntegerAttr>("model_index")) {
        module.emitError("ONNX binding has no model name or index");
        return signalPassFailure();
      }
    std::string names = models->names();
    SymbolTable symbols(module);
    bool failedCreate = false;
    for (func::CallOp call : creates) {
      if (call.getNumOperands() != 4 || call.getNumResults() != 1) {
        call.emitError("udononnxCreateSession requires (context, queue, "
                       "model, session)");
        failedCreate = true;
        continue;
      }
      std::optional<std::string> name =
          constantString(call.getOperand(2), symbols);
      if (!name) {
        call.emitError() << "udononnxCreateSession requires a model name "
                            "known at compile time (models: "
                         << names << ")";
        failedCreate = true;
        continue;
      }
      IntegerAttr modelIndex;
      for (DictionaryAttr binding : models->bindings)
        if (binding.getAs<StringAttr>("model_name").getValue() == *name)
          modelIndex = binding.getAs<IntegerAttr>("model_index");
      if (!modelIndex) {
        call.emitError() << "udononnxCreateSession: the Host has no model \""
                         << *name << "\" (models: " << names << ")";
        failedCreate = true;
        continue;
      }
      OpBuilder builder(call);
      SmallVector<Value> operands(call.getOperands());
      operands[2] = arith::ConstantIntOp::create(builder, call.getLoc(),
                                                 modelIndex.getInt(), 32);
      declareLike(module, symbols, call, "udononnxCreateSessionAt", operands);
      auto replacement = func::CallOp::create(builder, call.getLoc(),
                                              "udononnxCreateSessionAt",
                                              call.getResultTypes(), operands);
      call.replaceAllUsesWith(replacement.getResults());
      call.erase();
    }
    if (failedCreate)
      signalPassFailure();
  }
};

/// The model of every session of a Host of several models: the variable a
/// session is loaded from is stored only by the udononnxCreateSessionAt of
/// one model.
class SessionModels {
public:
  explicit SessionModels(ModuleOp module) : analysis(module) {}

  /// Records the variable every session is created into; false after an
  /// error.
  bool record(ModuleOp module) {
    analysis.run();
    bool valid = true;
    module.walk([&](func::CallOp call) {
      if (call.getCallee() != "udononnxCreateSessionAt" ||
          call.getNumOperands() != 4)
        return;
      // A model only known at run time is the lookup of
      // udononnxCreateSession itself, which nothing calls once
      // vrc-resolve-onnx-model-names resolved every session.
      APInt model;
      if (!matchPattern(call.getOperand(2), m_ConstantInt(&model)))
        return;
      auto variable = analysis.exactAddress(call.getOperand(3));
      if (!variable) {
        call.emitError("udononnxCreateSession of a Host of several models "
                       "must create its session into one variable known at "
                       "compile time");
        valid = false;
        return;
      }
      auto [entry, inserted] =
          models.try_emplace(*variable, model.getSExtValue());
      if (!inserted && entry->second != model.getSExtValue()) {
        call.emitError("the sessions of two ONNX models are created into one "
                       "variable; keep the session of each model in its own "
                       "variable");
        valid = false;
      }
    });
    return valid;
  }

  /// The model of the session `session`, if it is loaded from a variable
  /// sessions of one model are created into.
  std::optional<int64_t> modelOf(Value session) const {
    auto load = session.getDefiningOp<host::LoadOp>();
    auto variable =
        load ? analysis.exactAddress(load.getPointer())
             : std::optional<std::pair<HostMemoryObject *, int64_t>>();
    if (!variable)
      return std::nullopt;
    auto found = models.find(*variable);
    if (found == models.end())
      return std::nullopt;
    return found->second;
  }

private:
  HostPointsTo analysis;
  std::map<std::pair<HostMemoryObject *, int64_t>, int64_t> models;
};

struct ResolveONNXTensorNamesPass
    : impl::ResolveONNXTensorNamesPassBase<ResolveONNXTensorNamesPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    FailureOr<ONNXModels> models = getONNXModels(module);
    if (failed(models))
      return signalPassFailure();
    if (models->empty())
      return;
    for (DictionaryAttr binding : models->bindings) {
      if (!binding.getAs<ArrayAttr>("inputs") ||
          !binding.getAs<ArrayAttr>("outputs")) {
        module.emitError("ONNX binding has no input/output metadata");
        return signalPassFailure();
      }
      if (!binding.getAs<IntegerAttr>("model_index")) {
        module.emitError("ONNX binding has no model index");
        return signalPassFailure();
      }
    }
    SymbolTable symbols(module);
    SmallVector<func::CallOp> binds, sessionCalls;
    module.walk([&](func::CallOp call) {
      if (call.getCallee() == "udononnxBindInput" ||
          call.getCallee() == "udononnxBindOutput")
        binds.push_back(call);
      if (call.getCallee() == "udononnxRun" ||
          call.getCallee() == "udononnxReleaseSession")
        sessionCalls.push_back(call);
    });
    if (binds.empty() && sessionCalls.empty())
      return;
    std::optional<SessionModels> sessions;
    if (models->linked) {
      sessions.emplace(module);
      if (!sessions->record(module))
        return signalPassFailure();
    }
    // The binding of the model of the session `session` of `call`: the
    // Host's one model, or the model the session is created for.
    auto bindingOf = [&](func::CallOp call,
                         Value session) -> std::optional<DictionaryAttr> {
      if (!sessions)
        return models->bindings.front();
      if (std::optional<int64_t> model = sessions->modelOf(session))
        return models->bindings[*model];
      call.emitError() << call.getCallee()
                       << ": the model of the session is not known at "
                          "compile time (models: "
                       << models->names()
                       << "); load the session from the variable "
                          "udononnxCreateSession created it into";
      return std::nullopt;
    };
    auto modelOperand = [&](OpBuilder &builder, Location location,
                            DictionaryAttr binding) -> Value {
      return arith::ConstantIntOp::create(
          builder, location, binding.getAs<IntegerAttr>("model_index").getInt(),
          32);
    };
    bool failedBind = false;
    for (func::CallOp call : sessionCalls) {
      StringRef callee = call.getCallee();
      if (call.getNumOperands() != 1 || call.getNumResults() != 1) {
        call.emitError() << callee << " requires (session)";
        failedBind = true;
        continue;
      }
      std::optional<DictionaryAttr> binding =
          bindingOf(call, call.getOperand(0));
      if (!binding) {
        failedBind = true;
        continue;
      }
      OpBuilder builder(call);
      std::string modeled = (callee + "At").str();
      SmallVector<Value> operands{
          call.getOperand(0), modelOperand(builder, call.getLoc(), *binding)};
      declareLike(module, symbols, call, modeled, operands);
      auto replacement = func::CallOp::create(builder, call.getLoc(), modeled,
                                              call.getResultTypes(), operands);
      call.replaceAllUsesWith(replacement.getResults());
      call.erase();
    }
    for (func::CallOp call : binds) {
      bool output = call.getCallee() == "udononnxBindOutput";
      StringRef callee = call.getCallee();
      if (call.getNumOperands() != 6 || call.getNumResults() != 1) {
        call.emitError() << callee
                         << " requires (session, name, memory, rank, dims, "
                            "buffer_dims)";
        failedBind = true;
        continue;
      }
      std::optional<std::string> name =
          constantString(call.getOperand(1), symbols);
      if (!name) {
        call.emitError() << callee
                         << " requires a tensor name known at compile time";
        failedBind = true;
        continue;
      }
      std::optional<DictionaryAttr> binding =
          bindingOf(call, call.getOperand(0));
      if (!binding) {
        failedBind = true;
        continue;
      }
      auto inputs = binding->getAs<ArrayAttr>("inputs");
      auto outputs = binding->getAs<ArrayAttr>("outputs");
      std::optional<int64_t> index =
          tensorIndex(output ? outputs : inputs, *name);
      if (!index) {
        InFlightDiagnostic diagnostic = call.emitError();
        diagnostic << callee << ": the model ";
        if (models->linked)
          diagnostic << "\""
                     << binding->getAs<StringAttr>("model_name").getValue()
                     << "\" ";
        diagnostic << "has no graph " << (output ? "output" : "input") << " \""
                   << *name << "\"";
        if (tensorIndex(output ? inputs : outputs, *name))
          diagnostic << "; it is a graph " << (output ? "input" : "output")
                     << ", bound with "
                     << (output ? "udononnxBindInput" : "udononnxBindOutput");
        else
          diagnostic << " (graph " << (output ? "outputs" : "inputs") << ": "
                     << tensorNames(output ? outputs : inputs) << ")";
        failedBind = true;
        continue;
      }
      OpBuilder builder(call);
      StringRef indexed =
          output ? "udononnxBindOutputAt" : "udononnxBindInputAt";
      SmallVector<Value> operands(call.getOperands());
      operands[1] =
          arith::ConstantIntOp::create(builder, call.getLoc(), *index, 32);
      operands.insert(operands.begin() + 1,
                      modelOperand(builder, call.getLoc(), *binding));
      declareLike(module, symbols, call, indexed, operands);
      auto replacement = func::CallOp::create(builder, call.getLoc(), indexed,
                                              call.getResultTypes(), operands);
      call.replaceAllUsesWith(replacement.getResults());
      call.erase();
    }
    if (failedBind)
      signalPassFailure();
  }
};

/// The C runtime forwards the model index to the linked graph switch. Keep
/// its status checks and session bookkeeping, with the selected graph's
/// constructor as the only allocation path in the specialized copy.
struct SpecializeONNXSessionConstructorsPass
    : impl::SpecializeONNXSessionConstructorsPassBase<
          SpecializeONNXSessionConstructorsPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto models = getONNXModels(module);
    if (failed(models))
      return signalPassFailure();
    if (!models->linked)
      return;

    SymbolTable symbols(module);
    auto create = symbols.lookup<func::FuncOp>("udononnxCreateSessionAt");
    auto dispatch = symbols.lookup<func::FuncOp>("udononnxGeneratedCreate");
    if (!create || create.isExternal() || create.getNumArguments() != 4 ||
        !create.getArgument(2).getType().isInteger(32) || !dispatch ||
        dispatch.isExternal() || dispatch.getNumArguments() != 2 ||
        !dispatch.getArgument(0).getType().isInteger(32))
      return;
    auto modelSwitch =
        dyn_cast<cf::SwitchOp>(dispatch.getBody().front().getTerminator());
    if (!modelSwitch || modelSwitch.getFlag() != dispatch.getArgument(0))
      return;

    auto forwardsModel = [&](func::CallOp call, func::FuncOp function) {
      return call.getCallee() == dispatch.getSymName() &&
             call.getNumOperands() == 2 &&
             call.getOperand(0) == function.getArgument(2);
    };
    bool foundForwarding = false;
    create.walk([&](func::CallOp call) {
      foundForwarding |= forwardsModel(call, create);
    });
    if (!foundForwarding)
      return;

    SmallVector<std::pair<func::CallOp, int64_t>> fixedCalls;
    module.walk([&](func::CallOp call) {
      APInt model;
      if (call.getCallee() == create.getSymName() &&
          call.getNumOperands() == create.getNumArguments() &&
          matchPattern(call.getOperand(2), m_ConstantInt(&model)) &&
          !model.isNegative() && model.getZExtValue() < models->bindings.size())
        fixedCalls.emplace_back(call, model.getZExtValue());
    });
    llvm::DenseMap<int64_t, func::FuncOp> variants;
    for (auto [call, model] : fixedCalls) {
      auto [variant, inserted] = variants.try_emplace(model);
      if (inserted) {
        std::string suffix = ".model" + std::to_string(model);
        auto selectedDispatch = cast<func::FuncOp>(dispatch->clone());
        selectedDispatch.setSymName(dispatch.getSymName().str() + suffix);
        selectedDispatch.setPrivate();
        symbols.insert(selectedDispatch);
        OpBuilder builder(&selectedDispatch.getBody().front(),
                          selectedDispatch.getBody().front().begin());
        Value index = arith::ConstantIntOp::create(
            builder, selectedDispatch.getLoc(), model, 32);
        selectedDispatch.getArgument(0).replaceAllUsesWith(index);
        RewritePatternSet patterns(module.getContext());
        cf::SwitchOp::getCanonicalizationPatterns(patterns,
                                                  module.getContext());
        if (failed(
                applyPatternsGreedily(selectedDispatch, std::move(patterns))))
          return signalPassFailure();

        auto selectedCreate = cast<func::FuncOp>(create->clone());
        selectedCreate.setSymName(create.getSymName().str() + suffix);
        selectedCreate.setPrivate();
        symbols.insert(selectedCreate);
        selectedCreate.walk([&](func::CallOp inner) {
          if (forwardsModel(inner, selectedCreate))
            inner.setCallee(selectedDispatch.getSymName());
        });
        variant->second = selectedCreate;
      }
      call.setCallee(variant->second.getSymName());
    }
  }
};
} // namespace
} // namespace vrc
