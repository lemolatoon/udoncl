#pragma once

#include <string>

namespace onnx {
class ModelProto;
} // namespace onnx

namespace vrc {
/// Rewrites, before ONNX-MLIR imports `model`, the ONNX constructs its
/// opset 19 DequantizeLinear cannot represent: a DequantizeLinear of a
/// constant with int4 or uint4 values, or with blocks (opset 21
/// block_size), becomes com.lemolatoon.udoncl UdonclDequantizeLinear of the
/// same values packed as uint8 bytes (int4/uint4 two to a byte, low nibble
/// first, as ONNX stores them), with attributes axis, block_size,
/// element_type (the ONNX data type) and shape (the values' shape), and a
/// float value_info for its result. Returns whether `model` changed; sets
/// `error` for a malformed tensor.
bool rewriteModelForImport(onnx::ModelProto &model, std::string &error);
} // namespace vrc
