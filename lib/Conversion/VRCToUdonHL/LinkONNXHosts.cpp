// Links the ONNX Hosts of several models into one Host. Each model keeps its
// own definitions under a suffix of its name and is reached by its graph_id
// through generated dispatchers that call it directly, so a Host that runs
// several models still has no execution-plan interpreter and every call
// stays visible to the whole-program analyses.
#include "VRC/Conversion/Passes.h"
#include "VRC/Dialect/UdonHL/UdonHLDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include <map>
#include <string>
using namespace mlir;
namespace vrc {
#define GEN_PASS_DEF_LINKONNXHOSTSPASS
#include "VRC/Conversion/Passes.h.inc"
namespace {
namespace host = ::vrc::udonhl;

// The ONNX Host ABI (lib/Conversion/ONNXToUdonHost/ONNXHostABI.h and
// udoncl/udon_abi_layout.h).
constexpr StringLiteral bindingAttr = "udoncl.onnx_binding";
constexpr StringLiteral bindingsAttr = "udoncl.onnx_bindings";
constexpr StringLiteral modelStorageSymbol = "__udon_onnx_model_storage";
constexpr unsigned modelGraphIdOffset = 4;
constexpr StringLiteral staticTensorFunction = "__vrc_opencl_static_tensor";
constexpr StringLiteral synthesizedDispatchAttr = "vrc.synthesized_dispatch";
constexpr StringLiteral getModelCountFunction =
    "udononnxGeneratedGetModelCount";
constexpr StringLiteral getModelFunction = "udononnxGeneratedGetModel";
// The dispatchers whose first argument is the graph_id of the model.
constexpr StringLiteral graphFunctions[] = {
    "udononnxGeneratedCreate", "udononnxGeneratedBindMemory",
    "udononnxGeneratedRun", "udononnxGeneratedDispose"};
// UDONONNX_STATUS_INVALID_VALUE, what a model returns for another graph_id.
constexpr int64_t invalidValueStatus = 1;

/// One ONNX Host to link.
struct Model {
  // Ops are handles: a const Model still edits its module.
  mutable ModuleOp module;
  std::string name;
  std::string suffix;
};

/// The module attributes of the linked Host.
struct LinkedAttributes {
  SmallVector<Attribute> bindings;
  SmallVector<int64_t> bufferBytes;
  int64_t handleCapacity = 0;
  bool anyCapacity = false;
  std::map<std::string, int64_t> operatorCounts;
  bool anyOperatorCounts = false;
  std::optional<bool> deviceGraph;
  SmallVector<Attribute> unsupported;
  llvm::StringSet<> unsupportedNames;
  bool anyUnsupported = false;
  std::optional<StringAttr> lowering;
  bool finalized = true;
  bool sourceCleaned = true;
  SmallVector<Attribute> staticTensors;
  bool anyStaticTensors = false;
};

/// Whether `operation` is a definition of model `model` that takes its
/// suffix: anything but the external declarations the Hosts share.
bool isModelDefinition(Operation *operation) {
  if (auto function = dyn_cast<func::FuncOp>(operation))
    return !function.isExternal() || function->hasAttr(synthesizedDispatchAttr);
  if (auto global = dyn_cast<host::GlobalOp>(operation))
    return global.getLinkage() == "internal";
  return isa<gpu::GPUModuleOp>(operation);
}

struct LinkONNXHostsPass : impl::LinkONNXHostsPassBase<LinkONNXHostsPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<ModuleOp> nested;
    bool other = false;
    for (Operation &operation : *module.getBody()) {
      if (auto inner = dyn_cast<ModuleOp>(operation))
        nested.push_back(inner);
      else
        other = true;
    }
    if (nested.empty())
      return;
    if (other) {
      module.emitError("ONNX Hosts link only from nested modules");
      return signalPassFailure();
    }
    SmallVector<Model> models;
    llvm::StringSet<> names;
    for (ModuleOp inner : nested) {
      auto binding = inner->getAttrOfType<DictionaryAttr>(bindingAttr);
      auto name =
          binding ? binding.getAs<StringAttr>("model_name") : StringAttr();
      if (!name || name.getValue().empty()) {
        inner.emitError("an ONNX Host to link has no ONNX binding metadata "
                        "with a model name");
        return signalPassFailure();
      }
      if (!names.insert(name.getValue()).second) {
        inner.emitError() << "two ONNX models are named \"" << name.getValue()
                          << "\"";
        return signalPassFailure();
      }
      models.push_back(
          {inner, name.getValue().str(), ("__" + name.getValue()).str()});
    }
    if (models.size() == 1) {
      if (failed(moveSingle(module, models.front().module)))
        return signalPassFailure();
      return;
    }
    if (failed(link(module, models)))
      signalPassFailure();
  }

  /// One Host: its operations and attributes move into `module`.
  LogicalResult moveSingle(ModuleOp module, ModuleOp inner) {
    for (NamedAttribute attribute : inner->getAttrs()) {
      if (attribute.getName() == SymbolTable::getSymbolAttrName())
        continue;
      if (module->hasAttr(attribute.getName()))
        return module.emitError("the module and its ONNX Host both have ")
               << attribute.getName();
      module->setAttr(attribute.getName(), attribute.getValue());
    }
    Block *body = module.getBody();
    body->getOperations().splice(Block::iterator(inner),
                                 inner.getBody()->getOperations());
    inner.erase();
    return success();
  }

  LogicalResult link(ModuleOp module, ArrayRef<Model> models) {
    LinkedAttributes linked;
    int64_t staticTensorBase = 0;
    for (auto [index, model] : llvm::enumerate(models)) {
      if (failed(combineAttributes(model, index, staticTensorBase, linked)))
        return failure();
      if (failed(renameDefinitions(model, index)))
        return failure();
    }
    if (failed(checkDispatched(models)))
      return failure();
    // Move every model into the module, keeping one of each shared
    // external declaration.
    Block *body = module.getBody();
    llvm::StringMap<Operation *> declarations;
    for (const Model &model : models) {
      for (Operation &operation :
           llvm::make_early_inc_range(*model.module.getBody())) {
        if (!isModelDefinition(&operation)) {
          auto symbol = operation.getAttrOfType<StringAttr>(
              SymbolTable::getSymbolAttrName());
          if (symbol) {
            auto [existing, inserted] =
                declarations.try_emplace(symbol.getValue(), &operation);
            if (!inserted) {
              if (existing->second->getName() != operation.getName() ||
                  existing->second->getAttrDictionary() !=
                      operation.getAttrDictionary())
                return operation.emitError("ONNX Hosts declare @")
                       << symbol.getValue() << " differently";
              operation.erase();
              continue;
            }
          }
        }
        operation.moveBefore(body, body->end());
      }
    }
    for (const Model &model : models)
      model.module.erase();

    if (failed(createDispatchers(module, models)))
      return failure();
    setAttributes(module, linked);
    return success();
  }

  /// Folds the module attributes of model `index` into `linked` and moves
  /// its static tensors after those of the models before it.
  LogicalResult combineAttributes(const Model &model, unsigned index,
                                  int64_t &staticTensorBase,
                                  LinkedAttributes &linked) {
    ModuleOp inner = model.module;
    Builder builder(inner.getContext());
    for (NamedAttribute attribute : inner->getAttrs()) {
      StringRef name = attribute.getName().getValue();
      Attribute value = attribute.getValue();
      if (name == bindingAttr) {
        NamedAttrList entries(cast<DictionaryAttr>(value));
        entries.set("model_index", builder.getI32IntegerAttr(index));
        linked.bindings.push_back(entries.getDictionary(inner.getContext()));
      } else if (name == "udoncl.mutable_handle_capacity") {
        auto capacity = dyn_cast<IntegerAttr>(value);
        if (!capacity)
          return inner.emitError("ONNX Host has a malformed ") << name;
        linked.handleCapacity += capacity.getInt();
        linked.anyCapacity = true;
      } else if (name == "udoncl.mutable_buffer_bytes") {
        auto bytes = dyn_cast<DenseI64ArrayAttr>(value);
        if (!bytes)
          return inner.emitError("ONNX Host has a malformed ") << name;
        llvm::append_range(linked.bufferBytes, bytes.asArrayRef());
        linked.anyCapacity = true;
      } else if (name == "udoncl.onnx_operator_counts") {
        auto counts = dyn_cast<DictionaryAttr>(value);
        if (!counts)
          return inner.emitError("ONNX Host has a malformed ") << name;
        for (NamedAttribute count : counts) {
          auto number = dyn_cast<IntegerAttr>(count.getValue());
          if (!number)
            return inner.emitError("ONNX Host has a malformed ") << name;
          linked.operatorCounts[count.getName().str()] += number.getInt();
        }
        linked.anyOperatorCounts = true;
      } else if (name == "udoncl.onnx_device_graph") {
        auto flag = dyn_cast<BoolAttr>(value);
        if (!flag)
          return inner.emitError("ONNX Host has a malformed ") << name;
        linked.deviceGraph =
            linked.deviceGraph.value_or(true) && flag.getValue();
      } else if (name == "udoncl.onnx_device_unsupported") {
        auto operators = dyn_cast<ArrayAttr>(value);
        if (!operators)
          return inner.emitError("ONNX Host has a malformed ") << name;
        for (Attribute op : operators) {
          auto text = dyn_cast<StringAttr>(op);
          if (!text)
            return inner.emitError("ONNX Host has a malformed ") << name;
          if (linked.unsupportedNames.insert(text.getValue()).second)
            linked.unsupported.push_back(text);
        }
        linked.anyUnsupported = true;
      } else if (name == "udoncl.onnx_lowering") {
        auto lowering = dyn_cast<StringAttr>(value);
        if (!lowering)
          return inner.emitError("ONNX Host has a malformed ") << name;
        if (linked.lowering && *linked.lowering != lowering)
          return inner.emitError("ONNX Hosts lowered as \"")
                 << lowering.getValue() << "\" and \""
                 << linked.lowering->getValue() << "\" do not link";
        linked.lowering = lowering;
      } else if (name == "udoncl.static_tensors") {
        auto tensors = dyn_cast<ArrayAttr>(value);
        if (!tensors)
          return inner.emitError("ONNX Host has a malformed ") << name;
        if (failed(moveStaticTensors(model, index, tensors, staticTensorBase,
                                     linked)))
          return failure();
        linked.anyStaticTensors = true;
      } else if (name != "udoncl.onnx_host_finalized" &&
                 name != "udoncl.onnx_host_source_cleaned" &&
                 name != "udoncl.onnx_model_name" &&
                 name != "udoncl.dimension_bounds" &&
                 name != SymbolTable::getSymbolAttrName()) {
        return inner.emitError("ONNX Hosts do not link the module attribute ")
               << name;
      }
    }
    linked.finalized &= inner->hasAttr("udoncl.onnx_host_finalized");
    linked.sourceCleaned &= inner->hasAttr("udoncl.onnx_host_source_cleaned");
    return success();
  }

  /// Gives the static tensors of model `index` the ids after
  /// `staticTensorBase` in its records and in every
  /// __vrc_opencl_static_tensor call.
  LogicalResult moveStaticTensors(const Model &model, unsigned index,
                                  ArrayAttr tensors, int64_t &staticTensorBase,
                                  LinkedAttributes &linked) {
    ModuleOp inner = model.module;
    Builder builder(inner.getContext());
    int64_t base = staticTensorBase;
    int64_t next = staticTensorBase;
    for (Attribute attribute : tensors) {
      auto tensor = dyn_cast<DictionaryAttr>(attribute);
      auto id = tensor ? tensor.getAs<IntegerAttr>("id") : IntegerAttr();
      if (!id || id.getInt() < 0)
        return inner.emitError(
            "ONNX Host has a static tensor without a valid id");
      int64_t moved = base + id.getInt();
      next = std::max(next, moved + 1);
      NamedAttrList entries(tensor);
      entries.set("id", builder.getI32IntegerAttr(moved));
      entries.set("source_id", builder.getI32IntegerAttr(id.getInt()));
      entries.set("source_model", builder.getI32IntegerAttr(index));
      if (tensor.get("symbol"))
        entries.set("symbol", builder.getStringAttr("__udoncl_static_tensor_" +
                                                    std::to_string(moved)));
      linked.staticTensors.push_back(entries.getDictionary(inner.getContext()));
    }
    staticTensorBase = next;
    if (base == 0)
      return success();
    WalkResult walked = inner.walk([&](func::CallOp call) {
      if (call.getCallee() != staticTensorFunction)
        return WalkResult::advance();
      APInt id;
      if (call.getNumOperands() < 1 ||
          !matchPattern(call.getOperand(0), m_ConstantInt(&id))) {
        call.emitError("the static tensor id of an ONNX Host is not a "
                       "constant");
        return WalkResult::interrupt();
      }
      OpBuilder constantBuilder(call);
      Value moved = arith::ConstantIntOp::create(constantBuilder, call.getLoc(),
                                                 call.getOperand(0).getType(),
                                                 base + id.getSExtValue());
      call->setOperand(0, moved);
      return WalkResult::advance();
    });
    return failure(walked.wasInterrupted());
  }

  /// Renames the definitions of model `index` with its suffix and records
  /// graph_id `index` in its registry entry.
  LogicalResult renameDefinitions(const Model &model, unsigned index) {
    ModuleOp inner = model.module;
    SmallVector<Operation *> definitions;
    for (Operation &operation : *inner.getBody())
      if (isModelDefinition(&operation))
        definitions.push_back(&operation);
    for (Operation *definition : definitions) {
      StringAttr name = SymbolTable::getSymbolName(definition);
      StringAttr renamed =
          StringAttr::get(inner.getContext(), name.getValue() + model.suffix);
      if (failed(SymbolTable::replaceAllSymbolUses(definition, renamed, inner)))
        return definition->emitError("cannot rename the uses of @")
               << name.getValue();
      SymbolTable::setSymbolName(definition, renamed);
      if (name.getValue() != modelStorageSymbol || index == 0)
        continue;
      auto storage = dyn_cast<host::GlobalOp>(definition);
      auto image = storage ? dyn_cast_or_null<DenseI8ArrayAttr>(
                                 storage.getInitialValueAttr())
                           : DenseI8ArrayAttr();
      if (!image || image.size() < modelGraphIdOffset + 4)
        return definition->emitError(
            "the ONNX model registry entry has no graph_id");
      SmallVector<int8_t> bytes(image.asArrayRef());
      for (unsigned byte = 0; byte < 4; ++byte)
        bytes[modelGraphIdOffset + byte] =
            static_cast<int8_t>((index >> (8 * byte)) & 0xff);
      storage.setInitialValueAttr(
          DenseI8ArrayAttr::get(inner.getContext(), bytes));
    }
    return success();
  }

  /// The names of the generated functions dispatched by graph_id (by index
  /// for GetModel).
  static SmallVector<StringRef> dispatchedFunctions() {
    SmallVector<StringRef> names = {getModelFunction};
    llvm::append_range(names, graphFunctions);
    return names;
  }

  /// Every model has each dispatched function with one type whose first
  /// argument is the graph_id, or none has it.
  LogicalResult checkDispatched(ArrayRef<Model> models) {
    Type i32 = IntegerType::get(&getContext(), 32);
    for (StringRef name : dispatchedFunctions()) {
      SmallVector<func::FuncOp> callees;
      for (const Model &model : models)
        callees.push_back(
            model.module.lookupSymbol<func::FuncOp>(name.str() + model.suffix));
      if (llvm::none_of(callees, [](func::FuncOp f) { return bool(f); }))
        continue;
      FunctionType type;
      for (auto [model, callee] : llvm::zip(models, callees)) {
        if (!callee)
          return model.module.emitError("ONNX model \"")
                 << model.name << "\" has no " << name;
        if (!type)
          type = callee.getFunctionType();
        if (callee.getFunctionType() != type || type.getNumInputs() < 1 ||
            type.getInput(0) != i32 || type.getNumResults() != 1 ||
            type.getResult(0) != i32)
          return callee.emitError("ONNX models declare ")
                 << name << " differently";
      }
    }
    return success();
  }

  /// Creates udononnxGeneratedGetModelCount and the dispatchers of the
  /// models' generated functions.
  LogicalResult createDispatchers(ModuleOp module, ArrayRef<Model> models) {
    MLIRContext *context = module.getContext();
    SymbolTable symbols(module);
    OpBuilder builder(context);
    builder.setInsertionPointToEnd(module.getBody());
    Location location = module.getLoc();
    Type i32 = builder.getI32Type();

    // The models' own counts are replaced by the count of the models.
    bool anyCount = false;
    for (const Model &model : models)
      if (Operation *count =
              symbols.lookup(getModelCountFunction.str() + model.suffix)) {
        anyCount = true;
        symbols.erase(count);
      }
    if (anyCount) {
      auto count =
          func::FuncOp::create(builder, location, getModelCountFunction,
                               FunctionType::get(context, {}, {i32}));
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToStart(count.addEntryBlock());
      Value models_ = arith::ConstantIntOp::create(
          builder, location, i32, static_cast<int64_t>(models.size()));
      func::ReturnOp::create(builder, location, models_);
    }

    for (StringRef name : dispatchedFunctions()) {
      SmallVector<func::FuncOp> callees;
      for (const Model &model : models)
        callees.push_back(
            symbols.lookup<func::FuncOp>(name.str() + model.suffix));
      // checkDispatched: all or none of the models have it.
      if (!callees.front())
        continue;
      FunctionType type = callees.front().getFunctionType();
      auto dispatcher = func::FuncOp::create(builder, location, name, type);
      // The dispatcher has the effects of every model's function.
      for (func::FuncOp callee : callees)
        for (NamedAttribute attribute : callee->getDiscardableAttrs()) {
          Attribute existing = dispatcher->getAttr(attribute.getName());
          if (existing && existing != attribute.getValue())
            return callee.emitError("ONNX models give ")
                   << name << " different " << attribute.getName();
          dispatcher->setAttr(attribute.getName(), attribute.getValue());
        }
      OpBuilder::InsertionGuard guard(builder);
      Block *entry = dispatcher.addEntryBlock();
      SmallVector<Block *> cases;
      for (auto [index, callee] : llvm::enumerate(callees)) {
        Block *block = builder.createBlock(&dispatcher.getBody());
        Value zero = arith::ConstantIntOp::create(builder, location, i32, 0);
        SmallVector<Value> operands(entry->getArguments());
        operands[0] = zero;
        auto call = func::CallOp::create(builder, location, callee, operands);
        func::ReturnOp::create(builder, location, call.getResults());
        cases.push_back(block);
      }
      Block *none = builder.createBlock(&dispatcher.getBody());
      Value invalid = arith::ConstantIntOp::create(builder, location, i32,
                                                   invalidValueStatus);
      func::ReturnOp::create(builder, location, invalid);
      builder.setInsertionPointToEnd(entry);
      SmallVector<int32_t> values;
      for (unsigned index = 0; index < cases.size(); ++index)
        values.push_back(static_cast<int32_t>(index));
      SmallVector<ValueRange> noOperands(cases.size(), ValueRange{});
      cf::SwitchOp::create(builder, location, entry->getArgument(0), none,
                           ValueRange{}, builder.getI32VectorAttr(values),
                           cases, noOperands);
    }
    return success();
  }

  void setAttributes(ModuleOp module, const LinkedAttributes &linked) {
    Builder builder(module.getContext());
    module->setAttr(bindingsAttr, builder.getArrayAttr(linked.bindings));
    if (linked.anyCapacity) {
      module->setAttr("udoncl.mutable_handle_capacity",
                      builder.getI64IntegerAttr(linked.handleCapacity));
      module->setAttr("udoncl.mutable_buffer_bytes",
                      builder.getDenseI64ArrayAttr(linked.bufferBytes));
    }
    if (linked.anyOperatorCounts) {
      SmallVector<NamedAttribute> counts;
      for (const auto &[name, count] : linked.operatorCounts)
        counts.push_back(
            builder.getNamedAttr(name, builder.getI64IntegerAttr(count)));
      module->setAttr("udoncl.onnx_operator_counts",
                      builder.getDictionaryAttr(counts));
    }
    if (linked.deviceGraph)
      module->setAttr("udoncl.onnx_device_graph",
                      builder.getBoolAttr(*linked.deviceGraph));
    if (linked.anyUnsupported)
      module->setAttr("udoncl.onnx_device_unsupported",
                      builder.getArrayAttr(linked.unsupported));
    if (linked.lowering)
      module->setAttr("udoncl.onnx_lowering", *linked.lowering);
    if (linked.finalized)
      module->setAttr("udoncl.onnx_host_finalized", builder.getUnitAttr());
    if (linked.sourceCleaned)
      module->setAttr("udoncl.onnx_host_source_cleaned", builder.getUnitAttr());
    if (linked.anyStaticTensors)
      module->setAttr("udoncl.static_tensors",
                      builder.getArrayAttr(linked.staticTensors));
  }
};

} // namespace
} // namespace vrc
