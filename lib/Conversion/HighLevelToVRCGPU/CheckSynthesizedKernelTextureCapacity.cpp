// Checks that the texture shape the Device buffers of a Unity library share
// can hold the live output of every compiler-synthesized kernel.
#include "VRC/Conversion/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/STLExtras.h"
#include <algorithm>
#include <optional>
using namespace mlir;
namespace vrc {
#define GEN_PASS_DEF_CHECKSYNTHESIZEDKERNELTEXTURECAPACITYPASS
#include "VRC/Conversion/Passes.h.inc"
namespace {

// Use the proof that this kernel has a single output store indexed by the
// row-major fragment word. The producer's logical extent is only a candidate:
// the store must be predicated on that word or supply zero outside the extent.
bool guardsLogicalWords(Value condition, Value fragment, int64_t words) {
  auto compare = condition.getDefiningOp<arith::CmpIOp>();
  if (!compare || compare.getPredicate() != arith::CmpIPredicate::ult)
    return false;
  Value position = compare.getLhs();
  if (auto cast = position.getDefiningOp<arith::IndexCastOp>())
    position = cast.getIn();
  APInt bound;
  return position == fragment &&
         matchPattern(compare.getRhs(), m_ConstantInt(&bound)) &&
         bound.getLimitedValue() == static_cast<uint64_t>(words);
}

std::optional<int64_t> logicalOutputWords(gpu::GPUFuncOp kernel,
                                          int64_t launchWords) {
  auto logical =
      kernel->getAttrOfType<IntegerAttr>("vrc.gather_logical_output_words");
  if (!kernel->hasAttr("vrc.gather_proven") || !logical ||
      !logical.getType().isInteger(32) || logical.getInt() <= 0 ||
      logical.getInt() >= launchWords)
    return std::nullopt;

  memref::StoreOp store;
  auto stores = kernel.walk([&](memref::StoreOp candidate) {
    if (store)
      return WalkResult::interrupt();
    store = candidate;
    return WalkResult::advance();
  });
  if (stores.wasInterrupted() || !store || store.getIndices().size() != 1)
    return std::nullopt;
  Value fragment = store.getIndices().front();
  int64_t words = logical.getInt();

  if (auto guard = dyn_cast<scf::IfOp>(store->getParentOp());
      guard && !guard.getThenRegion().empty() &&
      store->getParentRegion() == &guard.getThenRegion() &&
      guardsLogicalWords(guard.getCondition(), fragment, words))
    return words;

  if (auto guard = store.getValue().getDefiningOp<scf::IfOp>();
      guard && !guard.getElseRegion().empty() &&
      guardsLogicalWords(guard.getCondition(), fragment, words)) {
    auto yield =
        cast<scf::YieldOp>(guard.getElseRegion().front().getTerminator());
    auto value = cast<OpResult>(store.getValue());
    if (matchPattern(yield.getOperand(value.getResultNumber()),
                     m_PosZeroFloat()))
      return words;
  }
  return std::nullopt;
}

struct CheckSynthesizedKernelTextureCapacityPass
    : impl::CheckSynthesizedKernelTextureCapacityPassBase<
          CheckSynthesizedKernelTextureCapacityPass> {
  using Base::Base;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (bufferWidths.size() != bufferHeights.size()) {
      module.emitError("buffer-widths and buffer-heights must list the same "
                       "number of Unity buffers");
      return signalPassFailure();
    }
    // Only a texture shape every buffer shares bounds a kernel's output.
    if (bufferWidths.empty() ||
        !llvm::all_of(llvm::zip(bufferWidths, bufferHeights), [&](auto shape) {
          return std::get<0>(shape) == bufferWidths.front() &&
                 std::get<1>(shape) == bufferHeights.front();
        }))
      return;
    int64_t width = bufferWidths.front();
    int64_t height = bufferHeights.front();
    WalkResult result = module.walk([&](gpu::GPUFuncOp kernel) {
      auto launchWords = kernel->getAttrOfType<IntegerAttr>("vrc.words");
      if (!kernel->hasAttr("vrc.synthesized_kernel") || !launchWords ||
          width * height >= launchWords.getInt())
        return WalkResult::advance();
      int64_t words = launchWords.getInt();
      if (auto logical = logicalOutputWords(kernel, words)) {
        words = *logical;
        auto grid = kernel->getAttrOfType<DenseI32ArrayAttr>("known_grid_size");
        // When the pitches differ, only the common prefix of the first row
        // retains its logical addressing.
        if (grid && grid.size() == 3 && words <= width * height &&
            (width == grid[0] || words <= std::min<int64_t>(width, grid[0])))
          return WalkResult::advance();
        if (words <= width * height) {
          kernel.emitError(
              "cannot clip the padded output of synthesized kernel @")
              << kernel.getName() << " from pitch "
              << (grid && !grid.empty() ? grid[0] : 0) << " to " << width;
          return WalkResult::interrupt();
        }
      }
      kernel.emitError("synthesized kernel @")
          << kernel.getName() << " writes " << words
          << " words but the Unity buffers are " << width << "x" << height
          << " textures";
      return WalkResult::interrupt();
    });
    if (result.wasInterrupted())
      signalPassFailure();
  }
};
} // namespace
} // namespace vrc
