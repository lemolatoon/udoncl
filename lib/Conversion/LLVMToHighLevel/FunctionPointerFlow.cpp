// A flow-insensitive, interprocedural analysis of the functions whose
// addresses each pointer value of a linked Host program may hold. Values
// flow through selects, block arguments, the arguments and results of
// direct calls and of the candidates of indirect calls, and memory. Memory
// is a set of locations, each with the functions stored there: a global
// initializer entry, a pointer store, or the destination of a memcpy. A
// pointer load reads every location that may alias its own. Two different
// objects (globals or allocas) never alias; otherwise two locations alias
// unless both have struct-path TBAA fields and the fields differ, which is
// the strict aliasing that Clang's own TBAA metadata states; by the same
// rule, a pointer loaded or stored with the TBAA type of a data pointer
// holds no function. An alloca whose address does not escape is reached
// only through its own address, so it aliases no access through a pointer
// of unknown origin. A value whose
// origin the analysis does not follow (an integer cast to a pointer, the
// result of a declared function, an aggregate, a va_arg) may be any
// function.

#include "FunctionPointerFlow.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace vrc {

bool FunctionSources::merge(const FunctionSources &other) {
  bool changed = other.unknown && !unknown;
  unknown |= other.unknown;
  unsigned before = functions.count();
  functions |= other.functions;
  return changed || functions.count() != before;
}

bool FunctionPointerLocation::operator==(
    const FunctionPointerLocation &other) const {
  return root == other.root && offset == other.offset &&
         anyField == other.anyField && fields == other.fields;
}

bool FunctionPointerLocation::mayAlias(
    const FunctionPointerLocation &other) const {
  if (root && other.root)
    return root == other.root &&
           (!offset || !other.offset || *offset == *other.offset);
  if ((root && privateRoot) || (other.root && other.privateRoot))
    return false;
  if (anyField || other.anyField)
    return true;
  for (const auto &field : fields)
    if (llvm::is_contained(other.fields, field))
      return true;
  return false;
}

namespace {

std::optional<int64_t> constantIndex(Value value) {
  auto constant = value.getDefiningOp<LLVM::ConstantOp>();
  auto integer =
      constant ? dyn_cast<IntegerAttr>(constant.getValue()) : IntegerAttr();
  if (!integer)
    return std::nullopt;
  return integer.getInt();
}

uint64_t allocationSize(Type type, const DataLayout &layout) {
  return llvm::alignTo(layout.getTypeSize(type),
                       layout.getTypeABIAlignment(type));
}

/// The byte offsets of the fields of a structure.
SmallVector<int64_t> fieldOffsets(LLVM::LLVMStructType structure,
                                  const DataLayout &layout) {
  SmallVector<int64_t> offsets;
  uint64_t offset = 0;
  for (Type field : structure.getBody()) {
    if (!structure.isPacked())
      offset = llvm::alignTo(offset, layout.getTypeABIAlignment(field));
    offsets.push_back(static_cast<int64_t>(offset));
    offset += layout.getTypeSize(field);
  }
  return offsets;
}

/// The constant byte offset of a GEP, or none when an index is dynamic.
std::optional<int64_t> gepOffset(LLVM::GEPOp gep, const DataLayout &layout) {
  Type type = gep.getElemType();
  int64_t offset = 0;
  bool first = true;
  for (auto index : gep.getIndices()) {
    std::optional<int64_t> value;
    if (auto attribute = llvm::dyn_cast_if_present<IntegerAttr>(index))
      value = attribute.getInt();
    else
      value = constantIndex(llvm::cast<Value>(index));
    if (!value)
      return std::nullopt;
    if (first) {
      offset += *value * static_cast<int64_t>(allocationSize(type, layout));
      first = false;
    } else if (auto structure = dyn_cast<LLVM::LLVMStructType>(type)) {
      if (*value < 0 ||
          static_cast<size_t>(*value) >= structure.getBody().size())
        return std::nullopt;
      offset += fieldOffsets(structure, layout)[*value];
      type = structure.getBody()[*value];
    } else if (auto array = dyn_cast<LLVM::LLVMArrayType>(type)) {
      type = array.getElementType();
      offset += *value * static_cast<int64_t>(allocationSize(type, layout));
    } else {
      return std::nullopt;
    }
  }
  return offset;
}

bool isRawPointer(Type type) {
  auto pointer = dyn_cast<LLVM::LLVMPointerType>(type);
  return pointer && pointer.getAddressSpace() == 0;
}

/// Whether an access with the TBAA `tags` is one of a data pointer: Clang
/// gives a C function pointer the type `any pointer` and a data pointer its
/// own type below it (`p1 <pointee>`), so by strict aliasing such an access
/// reads or writes no function pointer.
bool accessesDataPointer(ArrayAttr tags) {
  auto tag = tags && tags.size() == 1 ? dyn_cast<LLVM::TBAATagAttr>(tags[0])
                                      : LLVM::TBAATagAttr();
  if (!tag || tag.getAccessType().getId() == "any pointer")
    return false;
  for (Attribute type = tag.getAccessType(); type;) {
    auto descriptor = dyn_cast<LLVM::TBAATypeDescriptorAttr>(type);
    if (!descriptor || descriptor.getMembers().size() != 1)
      return false;
    type = descriptor.getMembers().front().getTypeDesc();
    if (auto parent = dyn_cast<LLVM::TBAATypeDescriptorAttr>(type);
        parent && parent.getId() == "any pointer")
      return true;
  }
  return false;
}

/// Whether the address `pointer` (an alloca or an address computed from it)
/// may be used other than to access its own memory: stored as a value,
/// passed to a call, returned, selected, compared or cast. Loads, stores to
/// it, GEPs and the intrinsics that only access the memory they are given
/// keep it private.
bool escapes(Value pointer) {
  for (OpOperand &use : pointer.getUses()) {
    Operation *user = use.getOwner();
    if (isa<LLVM::LoadOp, LLVM::VaStartOp, LLVM::VaEndOp, LLVM::VaCopyOp,
            LLVM::LifetimeStartOp, LLVM::LifetimeEndOp, LLVM::MemcpyOp,
            LLVM::MemcpyInlineOp, LLVM::MemmoveOp, LLVM::MemsetOp>(user))
      continue;
    if (auto store = dyn_cast<LLVM::StoreOp>(user)) {
      if (store.getAddr() == pointer && store.getValue() != pointer)
        continue;
      return true;
    }
    if (auto gep = dyn_cast<LLVM::GEPOp>(user)) {
      if (gep.getBase() == pointer && !escapes(gep.getResult()))
        continue;
      return true;
    }
    return true;
  }
  return false;
}

/// The TBAA name of an identified `struct.<tag>` type, without the
/// uniquing suffix of a linked module.
std::optional<StringRef> structureName(LLVM::LLVMStructType structure) {
  if (!structure.isIdentified())
    return std::nullopt;
  StringRef name = structure.getName();
  if (!name.consume_front("struct."))
    return std::nullopt;
  return name.take_until([](char c) { return c == '.'; });
}

/// Padding that Clang spells out in a literal structure.
bool isPadding(Type type) {
  if (auto array = dyn_cast<LLVM::LLVMArrayType>(type))
    type = array.getElementType();
  return type.isInteger(8);
}

/// Whether a TBAA structure type descriptor describes an LLVM structure:
/// each member is at the offset of a field, and every other field is
/// padding.
bool describes(LLVM::TBAATypeDescriptorAttr descriptor,
               LLVM::LLVMStructType structure, const DataLayout &layout) {
  ArrayRef<LLVM::TBAAMemberAttr> members = descriptor.getMembers();
  if (members.empty())
    return false;
  SmallVector<int64_t> offsets = fieldOffsets(structure, layout);
  for (LLVM::TBAAMemberAttr member : members)
    if (!llvm::is_contained(offsets, member.getOffset()))
      return false;
  for (auto [field, offset] : llvm::zip(structure.getBody(), offsets))
    if (!isPadding(field) &&
        llvm::none_of(members, [&](LLVM::TBAAMemberAttr member) {
          return member.getOffset() == offset;
        }))
      return false;
  return true;
}

} // namespace

FunctionPointerFlow::FunctionPointerFlow(ModuleOp module, SymbolTable &symbols,
                                         ArrayRef<LLVM::LLVMFuncOp> functions)
    : module(module), symbols(symbols), layout(module), functions(functions) {
  for (auto [index, function] : llvm::enumerate(functions))
    indices[function] = index;
  module.walk([&](LLVM::AllocaOp alloca) {
    if (!escapes(alloca.getResult()))
      privateAllocas.insert(alloca);
  });
  // The structure type descriptors that the accesses name.
  llvm::SmallPtrSet<Attribute, 16> seen;
  std::function<void(LLVM::TBAATypeDescriptorAttr)> collect =
      [&](LLVM::TBAATypeDescriptorAttr descriptor) {
        if (!seen.insert(descriptor).second)
          return;
        structures[StringAttr::get(module.getContext(), descriptor.getId())]
            .push_back(descriptor);
        for (LLVM::TBAAMemberAttr member : descriptor.getMembers())
          if (auto inner =
                  dyn_cast<LLVM::TBAATypeDescriptorAttr>(member.getTypeDesc()))
            collect(inner);
      };
  module.walk([&](LLVM::AliasAnalysisOpInterface op) {
    if (ArrayAttr tags = op.getTBAATagsOrNull())
      for (Attribute tag : tags)
        if (auto access = dyn_cast<LLVM::TBAATagAttr>(tag))
          collect(access.getBaseType());
  });
}

FunctionSources FunctionPointerFlow::none() {
  FunctionSources sources;
  sources.functions.resize(functions.size());
  return sources;
}

FunctionSources FunctionPointerFlow::sourcesOf(Value value) {
  auto found = values.find(value);
  return found == values.end() ? none() : found->second;
}

bool FunctionPointerFlow::flow(Value to, const FunctionSources &from) {
  if (from.empty())
    return false;
  FunctionSources copy = from;
  auto [entry, inserted] = values.try_emplace(to, none());
  return entry->second.merge(copy);
}

bool FunctionPointerFlow::store(const FunctionPointerLocation &location,
                                const FunctionSources &from) {
  if (from.empty())
    return false;
  for (auto &[stored, sources] : memory)
    if (stored == location)
      return sources.merge(from);
  memory.emplace_back(location, from);
  return true;
}

FunctionSources
FunctionPointerFlow::load(const FunctionPointerLocation &location) {
  FunctionSources result = none();
  for (const auto &[stored, sources] : memory)
    if (stored.mayAlias(location))
      result.merge(sources);
  return result;
}

FunctionPointerLocation FunctionPointerFlow::locate(Value address,
                                                    ArrayAttr tags) {
  FunctionPointerLocation location;
  std::optional<int64_t> offset = 0;
  Value base = address;
  while (auto gep = base.getDefiningOp<LLVM::GEPOp>()) {
    std::optional<int64_t> step = gepOffset(gep, layout);
    offset =
        offset && step ? std::optional<int64_t>(*offset + *step) : std::nullopt;
    base = gep.getBase();
  }
  if (auto global = base.getDefiningOp<LLVM::AddressOfOp>())
    location.root = symbols.lookup<LLVM::GlobalOp>(global.getGlobalName());
  else if (auto alloca = base.getDefiningOp<LLVM::AllocaOp>()) {
    location.root = alloca;
    location.privateRoot = privateAllocas.contains(alloca);
  }
  if (location.root)
    location.offset = offset;
  // The structure path of the access: its base structure, then each
  // structure nested at the accessed offset, down to the accessed type.
  auto tag = tags && tags.size() == 1 ? dyn_cast<LLVM::TBAATagAttr>(tags[0])
                                      : LLVM::TBAATagAttr();
  if (!tag || tag.getBaseType() == tag.getAccessType())
    return location;
  location.anyField = false;
  LLVM::TBAATypeDescriptorAttr structure = tag.getBaseType();
  int64_t field = tag.getOffset();
  while (structure) {
    location.fields.emplace_back(
        StringAttr::get(module.getContext(), structure.getId()), field);
    LLVM::TBAAMemberAttr containing;
    for (LLVM::TBAAMemberAttr member : structure.getMembers())
      if (member.getOffset() <= field)
        containing = member;
    if (!containing)
      break;
    auto inner =
        dyn_cast<LLVM::TBAATypeDescriptorAttr>(containing.getTypeDesc());
    if (!inner || inner == tag.getAccessType())
      break;
    field -= containing.getOffset();
    structure = inner;
  }
  return location;
}

void FunctionPointerFlow::initializerFields(Type type, int64_t offset,
                                            FunctionPointerLocation &location) {
  // The outermost structure that holds the entry.
  while (auto array = dyn_cast<LLVM::LLVMArrayType>(type)) {
    uint64_t size = allocationSize(array.getElementType(), layout);
    if (size == 0)
      return;
    offset %= static_cast<int64_t>(size);
    type = array.getElementType();
  }
  auto structure = dyn_cast<LLVM::LLVMStructType>(type);
  if (!structure)
    return;
  // The type descriptors of its layout: of its name when it has one,
  // otherwise of every structure with that layout (Clang initializes a
  // global with a literal structure that spells out the padding).
  SmallVector<LLVM::TBAATypeDescriptorAttr> matching;
  if (std::optional<StringRef> name = structureName(structure))
    for (LLVM::TBAATypeDescriptorAttr descriptor :
         structures.lookup(StringAttr::get(module.getContext(), *name)))
      if (describes(descriptor, structure, layout))
        matching.push_back(descriptor);
  if (matching.empty())
    for (const auto &[name, descriptors] : structures)
      for (LLVM::TBAATypeDescriptorAttr descriptor : descriptors)
        if (describes(descriptor, structure, layout))
          matching.push_back(descriptor);
  if (matching.empty())
    return;
  location.anyField = false;
  for (LLVM::TBAATypeDescriptorAttr descriptor : matching) {
    int64_t field = offset;
    while (descriptor) {
      location.fields.emplace_back(
          StringAttr::get(module.getContext(), descriptor.getId()), field);
      LLVM::TBAAMemberAttr containing;
      for (LLVM::TBAAMemberAttr member : descriptor.getMembers())
        if (member.getOffset() <= field)
          containing = member;
      if (!containing)
        break;
      field -= containing.getOffset();
      descriptor =
          dyn_cast<LLVM::TBAATypeDescriptorAttr>(containing.getTypeDesc());
    }
  }
  llvm::sort(location.fields, [](const auto &left, const auto &right) {
    return std::make_pair(left.first.getValue(), left.second) <
           std::make_pair(right.first.getValue(), right.second);
  });
  location.fields.erase(llvm::unique(location.fields), location.fields.end());
}

void FunctionPointerFlow::readInitializers() {
  for (auto global : module.getOps<LLVM::GlobalOp>()) {
    Block *block = global.getInitializerBlock();
    if (!block || global.getSymName().starts_with("llvm."))
      continue;
    auto returned = dyn_cast<LLVM::ReturnOp>(block->getTerminator());
    if (!returned || returned.getNumOperands() != 1)
      continue;
    std::function<void(Value, Type, int64_t)> visit =
        [&](Value value, Type type, int64_t offset) {
          if (auto address = value.getDefiningOp<LLVM::AddressOfOp>()) {
            auto index = indices.find(symbols.lookup(address.getGlobalName()));
            if (index == indices.end())
              return;
            FunctionPointerLocation location;
            location.root = global;
            location.offset = offset;
            initializerFields(global.getGlobalType(), offset, location);
            FunctionSources sources = none();
            sources.functions.set(index->second);
            store(location, sources);
            return;
          }
          auto insert = value.getDefiningOp<LLVM::InsertValueOp>();
          if (!insert)
            return;
          visit(insert.getContainer(), type, offset);
          Type element = type;
          int64_t position = 0;
          for (int64_t selected : insert.getPosition()) {
            if (auto structure = dyn_cast<LLVM::LLVMStructType>(element)) {
              if (selected < 0 ||
                  static_cast<size_t>(selected) >= structure.getBody().size())
                return;
              position += fieldOffsets(structure, layout)[selected];
              element = structure.getBody()[selected];
            } else if (auto array = dyn_cast<LLVM::LLVMArrayType>(element)) {
              element = array.getElementType();
              position += selected *
                          static_cast<int64_t>(allocationSize(element, layout));
            } else {
              return;
            }
          }
          visit(insert.getValue(), element, offset + position);
        };
    visit(returned.getOperand(0), global.getGlobalType(), 0);
  }
}

SmallVector<LLVM::LLVMFuncOp>
FunctionPointerFlow::candidates(const FunctionSources &sources,
                                LLVM::LLVMFunctionType type) {
  SmallVector<LLVM::LLVMFuncOp> result;
  for (auto [index, function] : llvm::enumerate(functions))
    if ((sources.unknown || sources.functions.test(index)) &&
        function.getFunctionType() == type)
      result.push_back(function);
  return result;
}

SmallVector<LLVM::LLVMFuncOp>
FunctionPointerFlow::candidates(Value callee, LLVM::LLVMFunctionType type) {
  return candidates(sourcesOf(callee), type);
}

bool FunctionPointerFlow::transfer(Operation *op) {
  FunctionSources unknown = none();
  unknown.unknown = true;
  bool changed = false;
  // The arguments and result of a call of `callee`.
  auto call = [&](LLVM::LLVMFuncOp callee, LLVM::CallOp site) {
    if (!callee || callee.isExternal()) {
      for (Value result : site.getResults())
        if (isRawPointer(result.getType()))
          changed |= flow(result, unknown);
      return;
    }
    for (auto [argument, parameter] :
         llvm::zip(site.getArgOperands(), callee.getArguments()))
      changed |= flow(parameter, sourcesOf(argument));
    auto returned = returns.find(callee);
    if (returned != returns.end())
      for (Value result : site.getResults())
        changed |= flow(result, returned->second);
  };
  if (auto address = dyn_cast<LLVM::AddressOfOp>(op)) {
    auto index = indices.find(symbols.lookup(address.getGlobalName()));
    if (index != indices.end()) {
      FunctionSources sources = none();
      sources.functions.set(index->second);
      changed |= flow(address.getResult(), sources);
    }
    return changed;
  }
  if (auto cast = dyn_cast<LLVM::IntToPtrOp>(op)) {
    if (!constantIndex(cast.getArg()))
      changed |= flow(cast.getResult(), unknown);
    return changed;
  }
  if (auto select = dyn_cast<LLVM::SelectOp>(op)) {
    changed |= flow(select.getResult(), sourcesOf(select.getTrueValue()));
    changed |= flow(select.getResult(), sourcesOf(select.getFalseValue()));
    return changed;
  }
  if (auto branch = dyn_cast<BranchOpInterface>(op)) {
    for (unsigned index = 0; index < op->getNumSuccessors(); ++index) {
      SuccessorOperands operands = branch.getSuccessorOperands(index);
      Block *successor = op->getSuccessor(index);
      for (auto [position, operand] :
           llvm::enumerate(operands.getForwardedOperands()))
        changed |= flow(successor->getArgument(
                            operands.getProducedOperandCount() + position),
                        sourcesOf(operand));
    }
    return changed;
  }
  if (auto load = dyn_cast<LLVM::LoadOp>(op)) {
    if (isRawPointer(load.getType()) &&
        !accessesDataPointer(load.getTbaaAttr()))
      changed |= flow(load.getResult(),
                      this->load(locate(load.getAddr(), load.getTbaaAttr())));
    return changed;
  }
  if (auto store = dyn_cast<LLVM::StoreOp>(op)) {
    if (isRawPointer(store.getValue().getType()) &&
        !accessesDataPointer(store.getTbaaAttr()))
      changed |= this->store(locate(store.getAddr(), store.getTbaaAttr()),
                             sourcesOf(store.getValue()));
    return changed;
  }
  if (isa<LLVM::MemcpyOp, LLVM::MemcpyInlineOp, LLVM::MemmoveOp>(op)) {
    // A copy of a range of any type.
    auto range = [&](Value address) {
      FunctionPointerLocation location = locate(address, ArrayAttr());
      location.offset.reset();
      return location;
    };
    changed |= this->store(range(op->getOperand(0)),
                           this->load(range(op->getOperand(1))));
    return changed;
  }
  if (auto site = dyn_cast<LLVM::CallOp>(op)) {
    if (auto callee = site.getCallee()) {
      call(symbols.lookup<LLVM::LLVMFuncOp>(*callee), site);
    } else {
      for (LLVM::LLVMFuncOp candidate : candidates(
               sourcesOf(site.getOperand(0)), site.getCalleeFunctionType()))
        call(candidate, site);
    }
    return changed;
  }
  if (auto returned = dyn_cast<LLVM::ReturnOp>(op)) {
    auto function = op->getParentOfType<LLVM::LLVMFuncOp>();
    for (Value operand : returned.getOperands()) {
      FunctionSources sources = sourcesOf(operand);
      if (sources.empty())
        continue;
      auto [entry, inserted] = returns.try_emplace(function, none());
      changed |= entry->second.merge(sources);
    }
    return changed;
  }
  // Data pointers hold no function.
  if (isa<LLVM::GEPOp, LLVM::AllocaOp, LLVM::ZeroOp, LLVM::UndefOp,
          LLVM::PoisonOp>(op))
    return changed;
  for (Value result : op->getResults())
    if (isRawPointer(result.getType()))
      changed |= flow(result, unknown);
  return changed;
}

void FunctionPointerFlow::run() {
  readInitializers();
  SmallVector<Operation *> operations;
  for (auto function : module.getOps<LLVM::LLVMFuncOp>())
    function.walk([&](Operation *op) {
      if (op != function)
        operations.push_back(op);
    });
  bool changed = true;
  while (changed) {
    changed = false;
    for (Operation *op : operations)
      changed |= transfer(op);
  }
}

} // namespace vrc
