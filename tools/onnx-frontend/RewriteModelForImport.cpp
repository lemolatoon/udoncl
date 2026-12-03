#include "RewriteModelForImport.h"

#include "onnx/onnx_pb.h"

#include <cstdint>
#include <map>
#include <set>

namespace vrc {
namespace {
constexpr const char *udonclDomain = "com.lemolatoon.udoncl";

bool isFourBit(int type) {
  return type == onnx::TensorProto::INT4 || type == onnx::TensorProto::UINT4;
}

bool isEightBit(int type) {
  return type == onnx::TensorProto::INT8 || type == onnx::TensorProto::UINT8;
}

int64_t elementCount(const onnx::TensorProto &tensor) {
  int64_t count = 1;
  for (int64_t dimension : tensor.dims())
    count *= dimension;
  return count;
}

/// The packed bytes of an int4/uint4 or int8/uint8 tensor.
bool packedBytes(const onnx::TensorProto &tensor, std::string &bytes,
                 std::string &error) {
  int64_t count = elementCount(tensor);
  int64_t size = isFourBit(tensor.data_type()) ? (count + 1) / 2 : count;
  if (tensor.data_location() == onnx::TensorProto::EXTERNAL) {
    error = "quantized tensor " + tensor.name() + " has external data";
    return false;
  }
  if (tensor.has_raw_data()) {
    bytes = tensor.raw_data();
  } else {
    // int32_data holds one byte per entry: an int8/uint8 value, or two
    // packed int4/uint4 values.
    bytes.clear();
    for (int32_t value : tensor.int32_data())
      bytes.push_back(static_cast<char>(value & 0xff));
  }
  if (static_cast<int64_t>(bytes.size()) != size) {
    error = "quantized tensor " + tensor.name() + " holds " +
            std::to_string(bytes.size()) + " bytes, expected " +
            std::to_string(size);
    return false;
  }
  return true;
}

const onnx::AttributeProto *attribute(const onnx::NodeProto &node,
                                      const std::string &name) {
  for (const onnx::AttributeProto &item : node.attribute())
    if (item.name() == name)
      return &item;
  return nullptr;
}
} // namespace

bool rewriteModelForImport(onnx::ModelProto &model, std::string &error) {
  onnx::GraphProto &graph = *model.mutable_graph();
  std::map<std::string, int> initializers;
  for (int index = 0; index < graph.initializer_size(); ++index)
    initializers[graph.initializer(index).name()] = index;
  std::map<std::string, int> uses;
  for (const onnx::NodeProto &node : graph.node())
    for (const std::string &input : node.input())
      ++uses[input];
  for (const onnx::ValueInfoProto &output : graph.output())
    ++uses[output.name()];
  std::set<std::string> removed;
  std::vector<onnx::TensorProto> added;
  bool changed = false;
  for (onnx::NodeProto &node : *graph.mutable_node()) {
    if (node.op_type() != "DequantizeLinear" ||
        !(node.domain().empty() || node.domain() == "ai.onnx") ||
        node.input_size() < 2 || node.output_size() != 1)
      continue;
    auto values = initializers.find(node.input(0));
    if (values == initializers.end())
      continue;
    const onnx::TensorProto &x = graph.initializer(values->second);
    const onnx::AttributeProto *block = attribute(node, "block_size");
    int64_t blockSize = block ? block->i() : 0;
    if (!isFourBit(x.data_type()) &&
        !(isEightBit(x.data_type()) && blockSize > 0))
      continue;
    std::vector<std::string> inputs{node.input().begin(), node.input().end()};
    for (size_t operand : {size_t{0}, size_t{2}}) {
      if (operand >= inputs.size() || inputs[operand].empty())
        continue;
      auto found = initializers.find(inputs[operand]);
      if (found == initializers.end()) {
        if (operand == 0)
          break;
        error = "DequantizeLinear zero point " + inputs[operand] +
                " is not a constant";
        return false;
      }
      const onnx::TensorProto &tensor = graph.initializer(found->second);
      onnx::TensorProto packed;
      std::string bytes;
      if (!packedBytes(tensor, bytes, error))
        return false;
      packed.set_name(tensor.name() + "__udoncl_packed");
      packed.set_data_type(onnx::TensorProto::UINT8);
      packed.add_dims(static_cast<int64_t>(bytes.size()));
      packed.set_raw_data(bytes);
      if (--uses[tensor.name()] == 0)
        removed.insert(tensor.name());
      inputs[operand] = packed.name();
      added.push_back(std::move(packed));
    }
    const onnx::AttributeProto *axis = attribute(node, "axis");
    onnx::NodeProto rewritten;
    rewritten.set_name(node.name());
    // A name of its own: ONNX-MLIR imports a known operator name as that
    // operator whatever its domain.
    rewritten.set_op_type("UdonclDequantizeLinear");
    rewritten.set_domain(udonclDomain);
    for (const std::string &input : inputs)
      rewritten.add_input(input);
    rewritten.add_output(node.output(0));
    auto integer = [&](const char *name, int64_t value) {
      onnx::AttributeProto *item = rewritten.add_attribute();
      item->set_name(name);
      item->set_type(onnx::AttributeProto::INT);
      item->set_i(value);
    };
    integer("axis", axis ? axis->i() : 1);
    integer("block_size", blockSize);
    integer("element_type", x.data_type());
    onnx::AttributeProto *shape = rewritten.add_attribute();
    shape->set_name("shape");
    shape->set_type(onnx::AttributeProto::INTS);
    for (int64_t dimension : x.dims())
      shape->add_ints(dimension);
    // The f32 result, typed for the importer.
    onnx::ValueInfoProto *info = graph.add_value_info();
    info->set_name(node.output(0));
    auto *tensorType = info->mutable_type()->mutable_tensor_type();
    tensorType->set_elem_type(onnx::TensorProto::FLOAT);
    for (int64_t dimension : x.dims())
      tensorType->mutable_shape()->add_dim()->set_dim_value(dimension);
    node = std::move(rewritten);
    changed = true;
  }
  if (!changed)
    return false;
  google::protobuf::RepeatedPtrField<onnx::TensorProto> kept;
  for (onnx::TensorProto &tensor : *graph.mutable_initializer())
    if (!removed.count(tensor.name()))
      *kept.Add() = std::move(tensor);
  for (onnx::TensorProto &tensor : added)
    *kept.Add() = std::move(tensor);
  graph.mutable_initializer()->Swap(&kept);
  bool hasDomain = false;
  for (const onnx::OperatorSetIdProto &opset : model.opset_import())
    hasDomain |= opset.domain() == udonclDomain;
  if (!hasDomain) {
    onnx::OperatorSetIdProto *opset = model.add_opset_import();
    opset->set_domain(udonclDomain);
    opset->set_version(1);
  }
  return true;
}
} // namespace vrc
