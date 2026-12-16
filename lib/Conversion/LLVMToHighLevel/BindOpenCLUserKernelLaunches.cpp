#include "VRC/Conversion/LLVMToHighLevel/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_BINDOPENCLUSERKERNELLAUNCHESPASS
#include "VRC/Conversion/LLVMToHighLevel/Passes.h.inc"

namespace {

constexpr StringLiteral kernelsAttribute = "udoncl.opencl_user_kernels";
constexpr StringLiteral sizesAttribute = "udoncl.opencl_user_launch_sizes";
constexpr StringLiteral enqueuePrefix = "__vrc_enqueue_user_";
/// What clEnqueueNDRangeKernel returns for a kernel object that is not one.
constexpr int32_t invalidKernel = -48; // CL_INVALID_KERNEL

/// A user kernel as udonclc discovered it (OpenCLUserKernels.h).
struct UserKernel {
  std::string name;
  int32_t id = 0;
  unsigned bufferCount = 0;
  /// 'i' or 'f' for every scalar after the buffers.
  std::string scalarKinds;
  /// "float32", "int32", "int64" or empty for every buffer argument.
  std::vector<std::string> bufferElementTypes;
  DenseI32ArrayAttr outputs;
  BoolAttr inPlace;
};

std::string enqueueName(const UserKernel &kernel) {
  return (enqueuePrefix + Twine(kernel.id) + "_" + Twine(kernel.bufferCount) +
          "_" + kernel.name)
      .str();
}

/// The C type of a UDONCL_PUBLIC element type.
StringRef publicTypeName(StringRef elementType) {
  return elementType == "float32" ? "float"
         : elementType == "int32" ? "int"
                                  : "long";
}

bool calls(LLVM::CallOp call, StringRef name) {
  std::optional<StringRef> callee = call.getCallee();
  return callee && *callee == name;
}

Value stripPointerCasts(Value value) {
  while (true) {
    if (auto cast = value.getDefiningOp<LLVM::BitcastOp>())
      value = cast.getArg();
    else if (auto cast = value.getDefiningOp<LLVM::AddrSpaceCastOp>())
      value = cast.getArg();
    else
      return value;
  }
}

/// The byte stride of `type` in memory.
uint64_t allocationSize(const DataLayout &layout, Type type) {
  return llvm::alignTo(layout.getTypeSize(type).getFixedValue(),
                       layout.getTypeABIAlignment(type));
}

/// The root a pointer reaches through casts and GEPs with constant indices,
/// and the byte offset from it, like LLVM's stripAndAccumulateConstantOffsets.
Value accumulateConstantOffsets(Value pointer, const DataLayout &layout,
                                int64_t &offset) {
  offset = 0;
  while (true) {
    pointer = stripPointerCasts(pointer);
    auto gep = pointer.getDefiningOp<LLVM::GEPOp>();
    if (!gep)
      return pointer;
    int64_t step = 0;
    Type type = gep.getElemType();
    bool first = true;
    for (auto index : gep.getIndices()) {
      std::optional<int64_t> value;
      if (auto attribute = dyn_cast<IntegerAttr>(index))
        value = attribute.getValue().getSExtValue();
      else if (auto constant =
                   cast<Value>(index).getDefiningOp<LLVM::ConstantOp>())
        if (auto attribute = dyn_cast<IntegerAttr>(constant.getValue()))
          value = attribute.getValue().getSExtValue();
      if (!value)
        return pointer;
      if (first) {
        step += *value * static_cast<int64_t>(allocationSize(layout, type));
        first = false;
        continue;
      }
      if (auto array = dyn_cast<LLVM::LLVMArrayType>(type)) {
        type = array.getElementType();
        step += *value * static_cast<int64_t>(allocationSize(layout, type));
      } else if (auto structure = dyn_cast<LLVM::LLVMStructType>(type)) {
        uint64_t field = 0;
        ArrayRef<Type> body = structure.getBody();
        if (*value < 0 || static_cast<size_t>(*value) >= body.size())
          return pointer;
        for (auto [position, element] : llvm::enumerate(body)) {
          if (!structure.isPacked())
            field = llvm::alignTo(field, layout.getTypeABIAlignment(element));
          if (position == static_cast<size_t>(*value))
            break;
          field += layout.getTypeSize(element).getFixedValue();
        }
        step += static_cast<int64_t>(field);
        type = body[*value];
      } else {
        return pointer;
      }
    }
    offset += step;
    pointer = gep.getBase();
  }
}

/// A memory slot: a global symbol or another root value, at a byte offset.
struct Slot {
  std::string global;
  Value root;
  int64_t offset = 0;
  bool operator==(const Slot &other) const {
    return global == other.global && root == other.root &&
           offset == other.offset;
  }
};

Slot slotOf(Value pointer, const DataLayout &layout) {
  Slot slot;
  slot.root = accumulateConstantOffsets(pointer, layout, slot.offset);
  if (auto address = slot.root.getDefiningOp<LLVM::AddressOfOp>()) {
    slot.global = address.getGlobalName().str();
    slot.root = Value();
  }
  return slot;
}

class Binder {
public:
  Binder(ModuleOp module) : module(module), layout(module) {
    module.walk([&](LLVM::StoreOp store) { stores.push_back(store); });
  }

  /// The constant C string a pointer names: a constant i8 array global.
  std::optional<std::string> constantString(Value value) {
    auto address = stripPointerCasts(value).getDefiningOp<LLVM::AddressOfOp>();
    auto global =
        address
            ? module.lookupSymbol<LLVM::GlobalOp>(address.getGlobalNameAttr())
            : LLVM::GlobalOp();
    if (!global || !global.getConstant() || !global.getValue())
      return std::nullopt;
    auto text = dyn_cast<StringAttr>(*global.getValue());
    if (!text || text.getValue().empty() || text.getValue().back() != '\0' ||
        text.getValue().drop_back().contains('\0'))
      return std::nullopt;
    return text.getValue().drop_back().str();
  }

  /// The kernel names a cl_kernel value may hold: the constant name of the
  /// clCreateKernel that made it, through loads of the slots and the call
  /// sites of the arguments it was stored to or passed through. A 0 the Host
  /// clears the handle with is no kernel; `null` tells it may hold one.
  void kernelNames(Value value, std::set<std::string> &names,
                   llvm::SmallPtrSetImpl<void *> &visited, bool &unknown,
                   bool &null) {
    value = stripPointerCasts(value);
    if (!visited.insert(value.getAsOpaquePointer()).second)
      return;
    if (value.getDefiningOp<LLVM::ZeroOp>()) {
      null = true;
      return;
    }
    if (auto call = value.getDefiningOp<LLVM::CallOp>()) {
      std::optional<std::string> name =
          calls(call, "clCreateKernel") && call.getArgOperands().size() >= 2
              ? constantString(call.getArgOperands()[1])
              : std::nullopt;
      if (name)
        names.insert(*name);
      else
        unknown = true;
      return;
    }
    if (auto load = value.getDefiningOp<LLVM::LoadOp>()) {
      Slot slot = slotOf(load.getAddr(), layout);
      bool stored = false;
      for (LLVM::StoreOp store : stores)
        if (slotOf(store.getAddr(), layout) == slot) {
          stored = true;
          kernelNames(store.getValue(), names, visited, unknown, null);
        }
      if (!stored)
        unknown = true;
      return;
    }
    if (auto argument = dyn_cast<BlockArgument>(value)) {
      Block *block = argument.getOwner();
      auto function = dyn_cast<LLVM::LLVMFuncOp>(block->getParentOp());
      if (function && block->isEntryBlock()) {
        bool called = false;
        module.walk([&](LLVM::CallOp call) {
          if (calls(call, function.getSymName()) &&
              argument.getArgNumber() < call.getArgOperands().size()) {
            called = true;
            kernelNames(call.getArgOperands()[argument.getArgNumber()], names,
                        visited, unknown, null);
          }
        });
        if (!called)
          unknown = true;
        return;
      }
      // A merge of the values the predecessors pass.
      bool merged = false;
      for (Block *predecessor : block->getPredecessors()) {
        auto branch = dyn_cast<BranchOpInterface>(predecessor->getTerminator());
        if (!branch) {
          unknown = true;
          continue;
        }
        for (auto [index, successor] :
             llvm::enumerate(branch->getSuccessors())) {
          if (successor != block)
            continue;
          SuccessorOperands operands = branch.getSuccessorOperands(index);
          Value incoming = operands[argument.getArgNumber()];
          if (!incoming) {
            unknown = true;
            continue;
          }
          merged = true;
          kernelNames(incoming, names, visited, unknown, null);
        }
      }
      if (!merged)
        unknown = true;
      return;
    }
    if (auto select = value.getDefiningOp<LLVM::SelectOp>()) {
      kernelNames(select.getTrueValue(), names, visited, unknown, null);
      kernelNames(select.getFalseValue(), names, visited, unknown, null);
      return;
    }
    unknown = true;
  }

  /// Little-endian bytes of a constant attribute of `type`, or false.
  bool appendBytes(Attribute value, Type type, std::vector<uint8_t> &bytes) {
    auto integerBytes = [&](const APInt &integer, unsigned width) {
      for (unsigned byte = 0; byte < width; ++byte)
        bytes.push_back(
            static_cast<uint8_t>(integer.extractBitsAsZExtValue(8, byte * 8)));
    };
    if (auto integer = dyn_cast<IntegerAttr>(value)) {
      if (!integer.getType().isInteger())
        return false;
      unsigned width = layout.getTypeSize(integer.getType()).getFixedValue();
      if (integer.getValue().getBitWidth() > width * 8)
        return false;
      integerBytes(integer.getValue().zext(width * 8), width);
      return true;
    }
    if (auto dense = dyn_cast<DenseIntElementsAttr>(value)) {
      Type element = dense.getElementType();
      unsigned width = layout.getTypeSize(element).getFixedValue();
      for (const APInt &integer : dense.getValues<APInt>())
        integerBytes(integer.zext(width * 8), width);
      return true;
    }
    (void)type;
    return false;
  }

  /// The bytes a constant value operand of a store holds.
  bool appendValueBytes(Value value, std::vector<uint8_t> &bytes) {
    if (auto constant = value.getDefiningOp<LLVM::ConstantOp>())
      return appendBytes(constant.getValue(), value.getType(), bytes);
    if (value.getDefiningOp<LLVM::ZeroOp>()) {
      bytes.resize(bytes.size() +
                       layout.getTypeSize(value.getType()).getFixedValue(),
                   0);
      return true;
    }
    return false;
  }

  /// The bytes of the initializer of a constant global.
  bool appendGlobalBytes(LLVM::GlobalOp global, std::vector<uint8_t> &bytes) {
    if (!global || !global.getConstant() || !global.getValue())
      return false;
    return appendBytes(*global.getValue(), global.getGlobalType(), bytes);
  }

  /// The constant size_t values at `pointer`: a constant global, or a stack
  /// slot whose bytes are each written once by a constant store or a copy of
  /// a constant global.
  std::optional<std::vector<int64_t>> constantSizes(Value pointer,
                                                    unsigned count) {
    unsigned width = layout.getTypeSize(pointer.getType()).getFixedValue();
    std::vector<std::optional<uint8_t>> bytes(count * width);
    auto record = [&](int64_t offset, ArrayRef<uint8_t> values) {
      for (auto [index, value] : llvm::enumerate(values)) {
        int64_t at = offset + static_cast<int64_t>(index);
        if (at < 0 || at >= static_cast<int64_t>(bytes.size()))
          continue;
        if (bytes[at] && *bytes[at] != value)
          return false;
        bytes[at] = value;
      }
      return true;
    };
    int64_t base = 0;
    Value root = accumulateConstantOffsets(pointer, layout, base);
    if (auto address = root.getDefiningOp<LLVM::AddressOfOp>()) {
      std::vector<uint8_t> values;
      if (!appendGlobalBytes(
              module.lookupSymbol<LLVM::GlobalOp>(address.getGlobalNameAttr()),
              values))
        return std::nullopt;
      for (unsigned index = 0; index < bytes.size(); ++index)
        if (base + index < values.size())
          bytes[index] = values[base + index];
    } else if (root.getDefiningOp<LLVM::AllocaOp>()) {
      std::vector<Value> pointers{root};
      auto offsetOf = [&](Value address) -> std::optional<int64_t> {
        int64_t at = 0;
        if (accumulateConstantOffsets(address, layout, at) != root)
          return std::nullopt;
        return at - base;
      };
      for (unsigned next = 0; next < pointers.size(); ++next)
        for (Operation *user : pointers[next].getUsers()) {
          if (auto gep = dyn_cast<LLVM::GEPOp>(user)) {
            if (!llvm::is_contained(pointers, gep.getResult()))
              pointers.push_back(gep.getResult());
            continue;
          }
          if (auto store = dyn_cast<LLVM::StoreOp>(user)) {
            if (store.getAddr() != pointers[next])
              return std::nullopt;
            std::vector<uint8_t> values;
            std::optional<int64_t> at = offsetOf(store.getAddr());
            if (!at || !appendValueBytes(store.getValue(), values) ||
                !record(*at, values))
              return std::nullopt;
            continue;
          }
          if (auto copy = dyn_cast<LLVM::MemcpyOp>(user)) {
            auto length = copy.getLen().getDefiningOp<LLVM::ConstantOp>();
            auto lengthValue = length ? dyn_cast<IntegerAttr>(length.getValue())
                                      : IntegerAttr();
            auto source = stripPointerCasts(copy.getSrc())
                              .getDefiningOp<LLVM::AddressOfOp>();
            std::optional<int64_t> at = offsetOf(copy.getDst());
            std::vector<uint8_t> values;
            if (copy.getDst() != pointers[next] || !lengthValue || !source ||
                !at ||
                !appendGlobalBytes(module.lookupSymbol<LLVM::GlobalOp>(
                                       source.getGlobalNameAttr()),
                                   values))
              return std::nullopt;
            values.resize(std::min<size_t>(
                values.size(), lengthValue.getValue().getZExtValue()));
            if (!record(*at, values))
              return std::nullopt;
            continue;
          }
          // Reading calls such as clEnqueueNDRangeKernel and lifetime
          // markers leave the slot unchanged.
          if (auto call = dyn_cast<LLVM::CallOp>(user)) {
            if (calls(call, "clEnqueueNDRangeKernel"))
              continue;
            return std::nullopt;
          }
          if (user->getName().getStringRef().starts_with("llvm.intr.") &&
              !isa<LLVM::MemcpyOp, LLVM::MemmoveOp, LLVM::MemsetOp>(user))
            continue;
          if (isa<LLVM::LoadOp>(user))
            continue;
          return std::nullopt;
        }
    } else {
      return std::nullopt;
    }
    std::vector<int64_t> sizes;
    for (unsigned element = 0; element < count; ++element) {
      uint64_t value = 0;
      for (unsigned byte = 0; byte < width; ++byte) {
        std::optional<uint8_t> part = bytes[element * width + byte];
        if (!part)
          return std::nullopt;
        value |= static_cast<uint64_t>(*part) << (8 * byte);
      }
      sizes.push_back(static_cast<int64_t>(value));
    }
    return sizes;
  }

  bool sameKernelHandle(Value left, Value right) {
    left = stripPointerCasts(left);
    right = stripPointerCasts(right);
    if (left == right)
      return true;
    auto leftLoad = left.getDefiningOp<LLVM::LoadOp>();
    auto rightLoad = right.getDefiningOp<LLVM::LoadOp>();
    return leftLoad && rightLoad &&
           slotOf(leftLoad.getAddr(), layout) ==
               slotOf(rightLoad.getAddr(), layout);
  }

  ModuleOp module;
  DataLayout layout;
  SmallVector<LLVM::StoreOp> stores;
};

FailureOr<std::vector<UserKernel>> parseKernels(ModuleOp module,
                                                ArrayAttr entries) {
  std::vector<UserKernel> kernels;
  for (Attribute attribute : entries) {
    auto entry = dyn_cast<DictionaryAttr>(attribute);
    auto name = entry ? entry.getAs<StringAttr>("name") : StringAttr();
    auto id = entry ? entry.getAs<IntegerAttr>("id") : IntegerAttr();
    auto buffers =
        entry ? entry.getAs<IntegerAttr>("buffer_count") : IntegerAttr();
    auto scalars =
        entry ? entry.getAs<StringAttr>("scalar_kinds") : StringAttr();
    auto types =
        entry ? entry.getAs<ArrayAttr>("buffer_element_types") : ArrayAttr();
    if (!name || !id || !buffers || !scalars || !types) {
      module.emitError("invalid OpenCL user kernel entry");
      return failure();
    }
    UserKernel kernel{name.str(),
                      static_cast<int32_t>(id.getInt()),
                      static_cast<unsigned>(buffers.getInt()),
                      scalars.str(),
                      {},
                      entry.getAs<DenseI32ArrayAttr>("outputs"),
                      entry.getAs<BoolAttr>("in_place")};
    for (Attribute type : types) {
      auto text = dyn_cast<StringAttr>(type);
      if (!text) {
        module.emitError("invalid OpenCL user kernel entry");
        return failure();
      }
      kernel.bufferElementTypes.push_back(text.str());
    }
    kernels.push_back(std::move(kernel));
  }
  return kernels;
}

struct BindOpenCLUserKernelLaunchesPass
    : impl::BindOpenCLUserKernelLaunchesPassBase<
          BindOpenCLUserKernelLaunchesPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto description = module->getAttrOfType<DictionaryAttr>(kernelsAttribute);
    if (!description)
      return;
    module->removeAttr(kernelsAttribute);
    auto entries = description.getAs<ArrayAttr>("kernels");
    auto publics = description.getAs<ArrayAttr>("public_globals");
    if (!entries || !publics) {
      module.emitError("invalid OpenCL user kernel description");
      return signalPassFailure();
    }
    auto parsed = parseKernels(module, entries);
    if (failed(parsed))
      return signalPassFailure();
    std::vector<UserKernel> &kernels = *parsed;
    if (kernels.empty())
      return;
    std::map<std::string, std::string> publicGlobals;
    for (Attribute attribute : publics) {
      auto entry = dyn_cast<DictionaryAttr>(attribute);
      auto symbol = entry ? entry.getAs<StringAttr>("symbol") : StringAttr();
      auto type =
          entry ? entry.getAs<StringAttr>("element_type") : StringAttr();
      if (!symbol || !type) {
        module.emitError("invalid OpenCL user kernel description");
        return signalPassFailure();
      }
      publicGlobals[symbol.str()] = type.str();
    }
    std::set<std::string> userNames;
    for (const UserKernel &kernel : kernels)
      userNames.insert(kernel.name);

    Binder binder(module);
    SmallVector<LLVM::CallOp> launches;
    module.walk([&](LLVM::CallOp call) {
      if (calls(call, "clEnqueueNDRangeKernel"))
        launches.push_back(call);
    });
    recordGlobalSizes(module, binder, launches, userNames);
    if (failed(bind(module, binder, launches, kernels, userNames)) ||
        failed(checkPublicArguments(module, kernels, publicGlobals)))
      return signalPassFailure();
  }

  /// Records the global work size every clEnqueueNDRangeKernel of a user
  /// kernel passes, by kernel, as `udoncl.opencl_user_launch_sizes`, or why
  /// a launch's size or kernel cannot be proven.
  void recordGlobalSizes(ModuleOp module, Binder &binder,
                         ArrayRef<LLVM::CallOp> launches,
                         const std::set<std::string> &userNames) {
    std::map<std::string, std::vector<int64_t>> globalSizes;
    std::map<std::string, std::string> unresolved;
    std::string unresolvedKernel;
    for (LLVM::CallOp call : launches) {
      if (call.getArgOperands().size() < 6)
        continue;
      auto function = call->getParentOfType<LLVM::LLVMFuncOp>();
      std::set<std::string> kernels;
      llvm::SmallPtrSet<void *, 16> visited;
      bool unknown = false, null = false;
      binder.kernelNames(call.getArgOperands()[1], kernels, visited, unknown,
                         null);
      // A launch of named library kernels only is no user launch, even when
      // its kernel slot may also hold an unknown value (a library that
      // clears it with 0).
      if (!kernels.empty() &&
          llvm::none_of(kernels, [&](const std::string &name) {
            return userNames.count(name);
          }))
        continue;
      for (auto it = kernels.begin(); it != kernels.end();)
        it = userNames.count(*it) ? std::next(it) : kernels.erase(it);
      if (kernels.empty() && unknown && userNames.size() == 1)
        kernels = userNames;
      else if (unknown || kernels.size() != 1) {
        if (!kernels.empty() || unknown)
          unresolvedKernel = function.getSymName().str();
        continue;
      }
      const std::string &kernel = *kernels.begin();
      auto dimensions =
          call.getArgOperands()[2].getDefiningOp<LLVM::ConstantOp>();
      auto dimensionValue = dimensions
                                ? dyn_cast<IntegerAttr>(dimensions.getValue())
                                : IntegerAttr();
      std::optional<std::vector<int64_t>> sizes =
          dimensionValue && dimensionValue.getValue().getZExtValue() >= 1 &&
                  dimensionValue.getValue().getZExtValue() <= 3
              ? binder.constantSizes(call.getArgOperands()[4],
                                     dimensionValue.getValue().getZExtValue())
              : std::nullopt;
      if (!sizes) {
        unresolved[kernel] =
            "the clEnqueueNDRangeKernel in " + function.getSymName().str() +
            " passes a work dimension or global work size that is not a "
            "compile-time constant";
        continue;
      }
      sizes->resize(3, 1);
      auto [found, inserted] = globalSizes.insert({kernel, *sizes});
      if (!inserted && found->second != *sizes)
        unresolved[kernel] = "its clEnqueueNDRangeKernel calls pass different "
                             "global work sizes";
    }
    Builder builder(module.getContext());
    SmallVector<NamedAttribute> sizeEntries, reasonEntries;
    for (auto &[kernel, sizes] : globalSizes)
      sizeEntries.push_back(
          builder.getNamedAttr(kernel, builder.getDenseI64ArrayAttr(sizes)));
    for (auto &[kernel, reason] : unresolved)
      reasonEntries.push_back(
          builder.getNamedAttr(kernel, builder.getStringAttr(reason)));
    SmallVector<NamedAttribute> fields{
        builder.getNamedAttr("global_sizes",
                             builder.getDictionaryAttr(sizeEntries)),
        builder.getNamedAttr("unresolved",
                             builder.getDictionaryAttr(reasonEntries))};
    if (!unresolvedKernel.empty())
      fields.push_back(builder.getNamedAttr(
          "unresolved_function", builder.getStringAttr(unresolvedKernel)));
    module->setAttr(sizesAttribute, builder.getDictionaryAttr(fields));
  }

  /// Binds every clEnqueueNDRangeKernel of a user kernel to its runtime entry
  /// point `__vrc_enqueue_user_<id>_<bufferCount>_<name>` with the values the
  /// last dominating clSetKernelArg of each argument set.
  LogicalResult bind(ModuleOp module, Binder &binder,
                     ArrayRef<LLVM::CallOp> candidates,
                     ArrayRef<UserKernel> kernels,
                     const std::set<std::string> &userNames) {
    MLIRContext *context = module.getContext();
    Type i32 = IntegerType::get(context, 32);
    Type f32 = Float32Type::get(context);
    Type pointer = LLVM::LLVMPointerType::get(context, 0);
    std::map<Operation *, std::unique_ptr<DominanceInfo>> dominance;
    for (LLVM::CallOp launch : candidates) {
      if (launch.getArgOperands().size() != 9)
        continue;
      auto function = launch->getParentOfType<LLVM::LLVMFuncOp>();
      std::set<std::string> names;
      llvm::SmallPtrSet<void *, 16> visited;
      bool unknown = false, null = false;
      binder.kernelNames(launch.getArgOperands()[1], names, visited, unknown,
                         null);
      std::set<std::string> user;
      for (const std::string &name : names)
        if (userNames.count(name))
          user.insert(name);
      if (user.empty() && unknown && userNames.size() == 1 && names.empty())
        user = userNames;
      if (user.empty())
        continue;
      auto fail = [&](const Twine &message) {
        return launch.emitError()
               << "cannot launch OpenCL kernel " << *user.begin() << " from "
               << function.getSymName() << ": " << message;
      };
      if (user.size() != 1 || unknown || names.size() != 1)
        return fail("the clEnqueueNDRangeKernel may launch more than one "
                    "kernel; create each kernel object with one "
                    "clCreateKernel of a constant name");
      const UserKernel &kernel =
          *llvm::find_if(kernels, [&](const UserKernel &entry) {
            return entry.name == *user.begin();
          });
      Value offset = stripPointerCasts(launch.getArgOperands()[3]);
      if (!offset.getDefiningOp<LLVM::ZeroOp>())
        return fail("a global work offset is not supported");
      std::unique_ptr<DominanceInfo> &tree = dominance[function];
      if (!tree)
        tree = std::make_unique<DominanceInfo>(function);
      unsigned arguments = kernel.bufferCount + kernel.scalarKinds.size();
      // The clSetKernelArg of every argument that sets the value this launch
      // passes: the last one of that kernel object dominating the launch.
      SmallVector<LLVM::CallOp> setters(arguments, LLVM::CallOp());
      for (Block &block : function.getBody())
        for (Operation &operation : block) {
          auto call = dyn_cast<LLVM::CallOp>(operation);
          if (!call || !calls(call, "clSetKernelArg") ||
              call.getArgOperands().size() != 4 ||
              !binder.sameKernelHandle(call.getArgOperands()[0],
                                       launch.getArgOperands()[1]))
            continue;
          auto index =
              call.getArgOperands()[1].getDefiningOp<LLVM::ConstantOp>();
          auto indexValue =
              index ? dyn_cast<IntegerAttr>(index.getValue()) : IntegerAttr();
          if (!indexValue || indexValue.getValue().getZExtValue() >= arguments)
            return fail(
                "clSetKernelArg needs a constant argument index below " +
                Twine(arguments));
          uint64_t position = indexValue.getValue().getZExtValue();
          if (tree->properlyDominates(launch.getOperation(), call))
            continue;
          if (!tree->properlyDominates(call.getOperation(), launch))
            return fail("clSetKernelArg of argument " + Twine(position) +
                        " does not dominate the clEnqueueNDRangeKernel");
          LLVM::CallOp &setter = setters[position];
          if (!setter || tree->properlyDominates(setter.getOperation(), call))
            setter = call;
        }
      SmallVector<Value> operands{launch.getArgOperands()[0]};
      SmallVector<Type> types{pointer};
      for (unsigned index = 0; index < arguments; ++index) {
        LLVM::CallOp setter = setters[index];
        if (!setter)
          return fail("argument " + Twine(index) +
                      " is not set by a clSetKernelArg in the same function");
        auto bytes =
            setter.getArgOperands()[2].getDefiningOp<LLVM::ConstantOp>();
        auto bytesValue =
            bytes ? dyn_cast<IntegerAttr>(bytes.getValue()) : IntegerAttr();
        if (!bytesValue || bytesValue.getValue().getZExtValue() != 4)
          return fail("clSetKernelArg of argument " + Twine(index) +
                      " must pass four bytes");
        Type type =
            index < kernel.bufferCount
                ? pointer
                : (kernel.scalarKinds[index - kernel.bufferCount] == 'f' ? f32
                                                                         : i32);
        // clSetKernelArg copies the value when it is called.
        OpBuilder builder(setter);
        builder.setInsertionPointAfter(setter);
        auto value = LLVM::LoadOp::create(builder, setter.getLoc(), type,
                                          setter.getArgOperands()[3], 4);
        operands.push_back(value);
        types.push_back(type);
      }
      for (unsigned index = 6; index < 9; ++index) {
        operands.push_back(launch.getArgOperands()[index]);
        types.push_back(launch.getArgOperands()[index].getType());
      }
      std::string entryName = enqueueName(kernel);
      auto entry = module.lookupSymbol<LLVM::LLVMFuncOp>(entryName);
      if (!entry) {
        OpBuilder builder = OpBuilder::atBlockEnd(module.getBody());
        entry =
            LLVM::LLVMFuncOp::create(builder, module.getLoc(), entryName,
                                     LLVM::LLVMFunctionType::get(i32, types));
      }
      if (kernel.outputs && !kernel.outputs.empty())
        entry->setAttr("vrc.opencl_output_arguments", kernel.outputs);
      if (kernel.inPlace && kernel.inPlace.getValue())
        entry->setAttr("vrc.opencl_in_place",
                       UnitAttr::get(module.getContext()));
      if (!null) {
        OpBuilder builder(launch);
        auto bound =
            LLVM::CallOp::create(builder, launch.getLoc(), entry, operands);
        launch.getResult().replaceAllUsesWith(bound.getResult());
        launch.erase();
        continue;
      }
      // The Host may have cleared the kernel object to 0: launch only a
      // kernel, and return CL_INVALID_KERNEL for 0, as
      // clEnqueueNDRangeKernel does.
      Location location = launch.getLoc();
      Block *before = launch->getBlock();
      Block *join = before->splitBlock(std::next(Block::iterator(launch)));
      Value status = join->addArgument(i32, location);
      auto *launching = new Block();
      auto *invalid = new Block();
      before->getParent()->getBlocks().insertAfter(Region::iterator(before),
                                                   launching);
      before->getParent()->getBlocks().insertAfter(Region::iterator(launching),
                                                   invalid);
      OpBuilder builder = OpBuilder::atBlockEnd(before);
      Value zero = LLVM::ZeroOp::create(builder, location, pointer);
      Value cleared =
          LLVM::ICmpOp::create(builder, location, LLVM::ICmpPredicate::eq,
                               launch.getArgOperands()[1], zero);
      LLVM::CondBrOp::create(builder, location, cleared, invalid, launching);
      builder.setInsertionPointToEnd(launching);
      auto bound = LLVM::CallOp::create(builder, location, entry, operands);
      LLVM::BrOp::create(builder, location, bound.getResult(), join);
      builder.setInsertionPointToEnd(invalid);
      Value code = LLVM::ConstantOp::create(
          builder, location, i32, builder.getI32IntegerAttr(invalidKernel));
      LLVM::BrOp::create(builder, location, code, join);
      launch.getResult().replaceAllUsesWith(status);
      launch.erase();
      // The function has new blocks.
      dominance.erase(function);
    }
    return success();
  }

  /// Rejects a UDONCL_PUBLIC variable a bound launch passes, by its address,
  /// to a buffer argument whose element type differs from the annotated one.
  LogicalResult
  checkPublicArguments(ModuleOp module, ArrayRef<UserKernel> kernels,
                       const std::map<std::string, std::string> &publics) {
    if (publics.empty())
      return success();
    for (const UserKernel &kernel : kernels) {
      std::string entryName = enqueueName(kernel);
      LogicalResult result = success();
      module.walk([&](LLVM::CallOp call) {
        if (!calls(call, entryName))
          return WalkResult::advance();
        // The buffer operands follow the queue; each loads the handle at the
        // address its clSetKernelArg passed.
        for (unsigned index = 0; index < kernel.bufferCount &&
                                 index + 1 < call.getArgOperands().size() &&
                                 index < kernel.bufferElementTypes.size();
             ++index) {
          auto load =
              call.getArgOperands()[index + 1].getDefiningOp<LLVM::LoadOp>();
          auto address = load ? stripPointerCasts(load.getAddr())
                                    .getDefiningOp<LLVM::AddressOfOp>()
                              : LLVM::AddressOfOp();
          auto found = address ? publics.find(address.getGlobalName().str())
                               : publics.end();
          const std::string &expected = kernel.bufferElementTypes[index];
          if (found == publics.end() || expected.empty() ||
              found->second == expected)
            continue;
          call.emitError() << "UDONCL_PUBLIC(" << publicTypeName(found->second)
                           << ") variable " << found->first
                           << " is passed to argument " << index
                           << " of OpenCL kernel " << kernel.name << ", a "
                           << publicTypeName(expected) << " buffer";
          result = failure();
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      });
      if (failed(result))
        return failure();
    }
    return success();
  }
};

} // namespace
} // namespace vrc
