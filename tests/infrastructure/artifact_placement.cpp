#include "VRC/Dialect/Artifact/ArtifactDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
#include <array>
#include <vector>

using namespace mlir;
using namespace vrc::artifact;

namespace {

bool expect(bool condition, llvm::StringRef message) {
  if (!condition)
    llvm::errs() << message << '\n';
  return condition;
}

using Segment = std::array<int64_t, 5>;

std::vector<Segment> segments(PackageOp package) {
  std::vector<Segment> result;
  for (PlacementOp placement : package.getBody().getOps<PlacementOp>())
    result.push_back({placement.getTensorIdAttr().getInt(),
                      placement.getShardIndexAttr().getInt(),
                      placement.getTensorOffsetAttr().getInt(),
                      placement.getShardOffsetAttr().getInt(),
                      placement.getByteLengthAttr().getInt()});
  return result;
}

} // namespace

int main() {
  MLIRContext context;
  context.loadDialect<ArtifactDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      "artifact.finalized"() ({
        module @host attributes {udonasm.stage = "scalar-v1", udonasm.data = [], udonasm.exports = []} {}
        "artifact.package"() ({
          "artifact.static_tensor"() {id = 7 : i64, name = "raw", byte_length = 3 : i64} : () -> ()
          "artifact.static_tensor"() {
            id = 2 : i64, name = "texture", byte_length = 5 : i64,
            fields = {texture = {width = 1 : i64, height = 1 : i64, format = "rgba32_float"}}
          } : () -> ()
        }) : () -> ()
      }) : () -> ()
    }
  )mlir",
                                            &context);
  if (!expect(bool(module), "failed to parse the finalized artifact"))
    return 1;

  FinalizedOp finalized = *module->getOps<FinalizedOp>().begin();
  PackageOp package = *finalized.getBody().getOps<PackageOp>().begin();
  if (!expect(succeeded(planStaticDataPlacement(package, {7, 2}, 10)),
              "failed to plan a two-shard placement") ||
      !expect(succeeded(verify(*module)), "the two-shard plan did not verify"))
    return 1;

  const std::vector<Segment> expected{
      {2, 0, 0, 0, 10}, {2, 1, 10, 0, 6}, {7, 1, 0, 6, 3}};
  if (!expect(segments(package) == expected,
              "placement did not split and pad the textures in ID order"))
    return 1;
  std::vector<int64_t> shardSizes;
  std::vector<llvm::StringRef> shardPaths;
  for (ShardOp shard : package.getBody().getOps<ShardOp>()) {
    shardSizes.push_back(shard.getByteLengthAttr().getInt());
    shardPaths.push_back(shard.getPath());
  }
  if (!expect(shardSizes == std::vector<int64_t>{10, 9},
              "final shard must record the used length") ||
      !expect(
          shardPaths ==
              std::vector<llvm::StringRef>{"static-shards/shard_0000.bytes",
                                           "static-shards/shard_0001.bytes"},
          "shard paths are not stable"))
    return 1;

  {
    ScopedDiagnosticHandler ignoreExpectedErrors(&context, [](Diagnostic &) {});
    if (!expect(failed(planStaticDataPlacement(package, {2, 7}, 0)),
                "accepted a zero shard capacity") ||
        !expect(failed(planStaticDataPlacement(package, {2, 2}, 10)),
                "accepted a duplicate tensor ID") ||
        !expect(failed(planStaticDataPlacement(package, {2, 9}, 10)),
                "accepted an unknown tensor ID") ||
        !expect(segments(package) == expected,
                "a failed placement replaced an existing plan"))
      return 1;
  }

  const std::vector<Segment> singleShard{{2, 0, 0, 0, 16}, {7, 0, 0, 16, 3}};
  if (!expect(succeeded(planStaticDataPlacement(package, {2, 7}, 19)),
              "failed to replace the plan at an exact capacity") ||
      !expect(segments(package) == singleShard,
              "replacement plan did not fill one shard exactly") ||
      !expect(succeeded(verify(*module)),
              "the replacement plan did not verify"))
    return 1;
}
