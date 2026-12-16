#include "OpenCLUserLauncher.h"
#include "OpenCLUserKernels.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/ToolOutputFile.h"

using namespace mlir;

namespace udoncl {
namespace {

StringRef launchType(Type type) {
  if (isa<MemRefType>(type))
    return "!llvm.ptr";
  return type.isF32() ? "f32" : "i32";
}

bool matchesSignature(StringRef spelling, Type type) {
  if (auto buffer = dyn_cast<MemRefType>(type))
    return buffer.getElementType().isF32()
               ? spelling == "*fp32"
               : (spelling == "*i32" || spelling == "*u32");
  return type.isF32() ? spelling == "fp32"
                      : (spelling == "i32" || spelling == "u32");
}

std::string compactExpression(StringRef value) {
  std::string result;
  for (char character : value)
    if (!llvm::isSpace(character))
      result.push_back(character);
  return result;
}

bool matchesProgramGrid(gpu::GPUFuncOp kernel, const llvm::json::Array &grid) {
  auto programGrid =
      kernel->getAttrOfType<DenseI32ArrayAttr>("vrc.triton_program_grid");
  if (!programGrid || programGrid.size() != 3 || grid.size() != 3 ||
      llvm::any_of(programGrid.asArrayRef(),
                   [](int32_t value) { return value < 1; }))
    return false;
  auto countArgument =
      kernel->getAttrOfType<IntegerAttr>("vrc.triton_program_count_arg");
  bool dynamicGrid = false;
  for (auto [axis, dimension] : llvm::enumerate(grid)) {
    auto text = dimension.getAsString();
    if (!text)
      return false;
    int32_t extent = 0;
    if (text->trim().getAsInteger(10, extent)) {
      if (axis != 0 || !countArgument)
        return false;
      dynamicGrid = true;
    } else if (extent != programGrid[axis]) {
      return false;
    }
  }
  // A fixed grid may also launch a count-masked kernel over its full capacity.
  if (!dynamicGrid)
    return true;
  auto tile = kernel->getAttrOfType<IntegerAttr>("vrc.triton_program_size");
  auto bounds = kernel->getAttrOfType<ArrayAttr>("vrc.argument_bounds");
  int64_t argument = countArgument.getInt();
  if (argument < 0 || argument >= kernel.getNumArguments() ||
      !kernel.getArgument(argument).getType().isInteger(32) || !tile ||
      tile.getInt() < 1 || !bounds || programGrid[1] != 1 ||
      programGrid[2] != 1)
    return false;

  int64_t maximum = -1;
  for (Attribute attribute : bounds) {
    // The gather proof checked the shape of every bound.
    auto entry = cast<DictionaryAttr>(attribute);
    if (entry.getAs<IntegerAttr>("index").getInt() == argument &&
        entry.getAs<IntegerAttr>("min").getInt() == 0)
      maximum = entry.getAs<IntegerAttr>("max").getInt();
  }
  auto words = kernel->getAttrOfType<IntegerAttr>("vrc.words");
  if (!words || maximum != words.getInt() ||
      llvm::divideCeil(maximum, tile.getInt()) != programGrid[0])
    return false;

  std::string count = "arg" + std::to_string(argument);
  std::string divisor = std::to_string(tile.getInt());
  std::string expression = compactExpression(*grid[0].getAsString());
  return expression ==
             count + "/" + divisor + "+(" + count + "%" + divisor + "!=0)" ||
         expression == "(" + count + "+" + std::to_string(tile.getInt() - 1) +
                           ")/" + divisor;
}

/// Emit the pre-recovery LLVM dialect, matching the 32-bit SPIR C ABI.
/// The Host binder captures the arguments and launch geometry from the same
/// OpenCL call sequence used in ordinary C. The program and queue stay with
/// the C caller; this function owns the temporary kernel handle.
void writeLauncher(llvm::raw_ostream &out, StringRef name,
                   gpu::GPUFuncOp kernel, FunctionType signature) {
  auto grid = kernel->getAttrOfType<DenseI32ArrayAttr>("known_grid_size");
  auto types = signature.getInputs();
  unsigned dimension = grid[1] == 1 ? 1 : 2;
  out << "module {\n"
      << "  llvm.mlir.global private constant @" << name << "_kernel_name(\""
      << name << "\\00\") : !llvm.array<" << name.size() + 1 << " x i8>\n"
      << "  llvm.func @clCreateKernel(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> "
         "!llvm.ptr\n"
      << "  llvm.func @clSetKernelArg(!llvm.ptr, i32, i32, !llvm.ptr) -> i32\n"
      << "  llvm.func @clEnqueueNDRangeKernel(!llvm.ptr, !llvm.ptr, i32, "
         "!llvm.ptr, "
         "!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32\n"
      << "  llvm.func @clReleaseKernel(!llvm.ptr) -> i32\n"
      << "  llvm.func @" << name
      << "_launch(%program: !llvm.ptr, %queue: !llvm.ptr";
  for (auto [index, type] : llvm::enumerate(types))
    out << ", %arg" << index << ": " << launchType(type);
  out << ") -> i32 {\n"
      << "    %null = llvm.mlir.zero : !llvm.ptr\n"
      << "    %zero = llvm.mlir.constant(0 : i32) : i32\n"
      << "    %one = llvm.mlir.constant(1 : i32) : i32\n"
      << "    %bytes = llvm.mlir.constant(4 : i32) : i32\n"
      << "    %dimensions = llvm.mlir.constant(" << dimension
      << " : i32) : i32\n"
      << "    %err = llvm.alloca %one x i32 {alignment = 4 : i64} : (i32) -> "
         "!llvm.ptr\n"
      << "    %global = llvm.alloca %dimensions x i32 {alignment = 4 : i64} : "
         "(i32) -> !llvm.ptr\n"
      << "    %local = llvm.alloca %dimensions x i32 {alignment = 4 : i64} : "
         "(i32) -> !llvm.ptr\n"
      << "    %name = llvm.mlir.addressof @" << name
      << "_kernel_name : !llvm.ptr\n";
  for (unsigned axis = 0; axis < dimension; ++axis) {
    out << "    %global_word" << axis << " = llvm.getelementptr %global["
        << axis << "] : (!llvm.ptr) -> !llvm.ptr, i32\n"
        << "    %local_word" << axis << " = llvm.getelementptr %local[" << axis
        << "] : (!llvm.ptr) -> !llvm.ptr, i32\n"
        << "    %extent" << axis << " = llvm.mlir.constant(" << grid[axis]
        << " : i32) : i32\n"
        << "    llvm.store %extent" << axis << ", %global_word" << axis
        << " : i32, !llvm.ptr\n"
        << "    llvm.store %one, %local_word" << axis << " : i32, !llvm.ptr\n";
  }
  for (auto [index, type] : llvm::enumerate(types))
    out << "    %slot" << index << " = llvm.alloca %one x " << launchType(type)
        << " {alignment = 4 : i64} : (i32) -> !llvm.ptr\n"
        << "    llvm.store %arg" << index << ", %slot" << index << " : "
        << launchType(type) << ", !llvm.ptr\n";
  out << "    %kernel = llvm.call @clCreateKernel(%program, %name, %err) "
         ": (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr\n"
      << "    %creation = llvm.load %err : !llvm.ptr -> i32\n"
      << "    %valid = llvm.icmp \"eq\" %creation, %zero : i32\n"
      << "    llvm.cond_br %valid, ^set0, ^done(%creation : i32)\n";
  for (unsigned index = 0; index < types.size(); ++index) {
    out << "  ^set" << index << ":\n"
        << "    %index" << index << " = llvm.mlir.constant(" << index
        << " : i32) : i32\n"
        << "    %status" << index
        << " = llvm.call @clSetKernelArg(%kernel, %index" << index
        << ", %bytes, %slot" << index
        << ") : (!llvm.ptr, i32, i32, !llvm.ptr) -> i32\n"
        << "    %ok" << index << " = llvm.icmp \"eq\" %status" << index
        << ", %zero : i32\n"
        << "    llvm.cond_br %ok" << index << ", ";
    if (index + 1 < types.size())
      out << "^set" << index + 1;
    else
      out << "^launch";
    out << ", ^release(%status" << index << " : i32)\n";
  }
  out << "  ^launch:\n"
      << "    %launched = llvm.call @clEnqueueNDRangeKernel(%queue, %kernel, "
         "%dimensions, "
         "%null, %global, %local, %zero, %null, %null) : (!llvm.ptr, "
         "!llvm.ptr, i32, !llvm.ptr, "
         "!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32\n"
      << "    llvm.br ^release(%launched : i32)\n"
      << "  ^release(%status: i32):\n"
      << "    %released = llvm.call @clReleaseKernel(%kernel) : (!llvm.ptr) -> "
         "i32\n"
      << "    %ok = llvm.icmp \"eq\" %status, %zero : i32\n"
      << "    %result = llvm.select %ok, %released, %status : i1, i32\n"
      << "    llvm.br ^done(%result : i32)\n"
      << "  ^done(%final: i32):\n"
      << "    llvm.return %final : i32\n"
      << "  }\n}\n";
}

} // namespace

LogicalResult
emitOpenCLUserKernelLauncher(StringRef metadata, StringRef output,
                             const NamedUserDeviceLibraries &devices) {
  auto fail = [&](const llvm::Twine &message) {
    llvm::errs() << metadata << ": " << message << '\n';
    return failure();
  };
  auto file = llvm::MemoryBuffer::getFile(metadata);
  if (!file)
    return fail(file.getError().message());
  auto parsed = llvm::json::parse((*file)->getBuffer());
  if (!parsed)
    return fail(llvm::toString(parsed.takeError()));
  auto object = parsed->getAsObject();
  auto name = object ? object->getString("kernel") : std::nullopt;
  auto arguments = object ? object->getArray("arguments") : nullptr;
  auto grid = object ? object->getArray("grid") : nullptr;
  if (!name || !arguments || !grid || object->getInteger("schema_version") != 1)
    return fail("expected version 1 Triton launch metadata with kernel, "
                "arguments and grid");
  auto found = devices.kernels.find(*name);
  auto recipe = devices.recipes.find(*name);
  if ((found == devices.kernels.end() && recipe == devices.recipes.end()) ||
      devices.privateParts.count(*name))
    return fail("no verified named Device kernel '" + *name + "'");
  gpu::GPUFuncOp kernel = recipe == devices.recipes.end() ? found->second
                          : !recipe->second.scratchShapes.empty()
                              ? recipe->second.parts.back().kernel
                              : recipe->second.parts.front().kernel;
  FunctionType signature = recipe == devices.recipes.end()
                               ? namedOpenCLSignature(kernel)
                               : recipe->second.signature;
  auto types = signature.getInputs();
  if (arguments->size() != types.size())
    return fail(
        "kernel argument count disagrees with the verified Device signature");
  for (auto [argument, type] : llvm::zip_equal(*arguments, types)) {
    auto entry = argument.getAsObject();
    auto spelling = entry ? entry->getString("type") : std::nullopt;
    if (!spelling || !matchesSignature(*spelling, type))
      return fail(
          "kernel argument type disagrees with the verified Device signature");
  }
  if (!matchesProgramGrid(kernel, *grid))
    return fail("launch metadata disagrees with the verified logical Triton "
                "program grid");

  std::string assembly;
  llvm::raw_string_ostream generated(assembly);
  writeLauncher(generated, *name, kernel, signature);
  MLIRContext *context = kernel.getContext();
  context->getOrLoadDialect<LLVM::LLVMDialect>();
  auto module = parseSourceString<ModuleOp>(assembly, context);
  if (!module || failed(verify(*module)))
    return failure();
  std::error_code error;
  llvm::ToolOutputFile result(output, error, llvm::sys::fs::OF_Text);
  if (error)
    return fail(error.message());
  result.os() << assembly;
  result.keep();
  return success();
}

} // namespace udoncl
