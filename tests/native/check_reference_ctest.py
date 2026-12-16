"""Check that configured Native reference cases will run in CTest."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


ONNX_CASES = {
    "OnnxTest.AttentionSplitsUnevenHeadChunks",
    "OnnxTest.TiledAttentionEightTiles",
    "OnnxTest.TiledAttentionThirtyTwoTiles",
    "BoundedKVTest.PreservesResidentCacheAcrossResetAndGrowth",
    "CartPoleTest.MatchesTrainedPolicy",
    "OnnxLinkedSessionsTest.ChainsTwoModelsAndRecreatesSession",
    "OnnxTest.DivideBroadcastInputs",
    "OnnxTest.DivideFusedProduct",
    "OnnxTest.DivideScalar",
    "OnnxTest.ErfBothRegions",
    "OnnxTest.ErfSmallAndBoundary",
    "OnnxTest.ErfSpecialValues",
    "OnnxTest.GatherInt32Ids",
    "OnnxTest.GatherInt64Ids",
    "OnnxTest.Gelu",
    "OnnxTest.GraphOutputConstant",
    "OnnxTest.GraphOutputForwardsInput",
    "OnnxTest.GraphOutputsInputAndProduct",
    "OnnxTest.GraphOutputsRepeatProduct",
    "OnnxTest.GraphOutputsForwardThreeDistinctInputs",
    "OnnxTest.ResizeNearestAsymmetricDownsample",
    "OnnxTest.ResizeNearestAsymmetricUpsample",
    "OnnxTest.ResizeNearestHalfPixelDownsample",
    "OnnxTest.ResizeNearestHalfPixelUpsample",
    "OnnxTest.ResizeNearestMaximumDeviceBuffer",
    "OnnxTest.ResizeNearestOpset19Upsample",
    "OnnxTest.ResizeNearestOutputSizes",
    "OnnxTest.ResizeNearestPyTorchHalfPixelUpsample",
    "OnnxTest.NormalizeGroupFromExportedPattern",
    "OnnxTest.NormalizeGroupRowsOf131072",
    "OnnxTest.NormalizeGroupRowsOf262144",
    "OnnxTest.NormalizeInstanceSpatialAxes",
    "OnnxTest.NormalizeLayerLastAxis",
    "OnnxTest.NormalizeLayerTrailingAxes",
    "OnnxTest.DequantizeBlockedInt4",
    "OnnxTest.DequantizeBlockedInt4MatMulWeight",
    "OnnxTest.DequantizeBlockedInt8PartialBlock",
    "OnnxTest.DequantizeBlockedUInt4ZeroPoint",
    "OnnxTest.DequantizeInt8ByNegativeAxis",
    "OnnxTest.DequantizeInt8ConvWeight",
    "OnnxTest.DequantizeInt8MatMulWeight",
    "OnnxTest.DequantizeOneElementScale",
    "OnnxTest.DequantizeUInt8ByFirstAxis",
    "OnnxTest.DequantizeWithoutZeroPoint",
    "OnnxTest.ContribRotaryEmbeddingKeyHeads",
    "OnnxTest.ContribRotaryEmbeddingQueryHeads",
    "OnnxTest.ContribDepthwiseConvolutionWithCache",
    "OnnxTest.ContribRmsNormAcrossHiddenAndHeadAxes",
    "OnnxTest.ContribSplitFeedsTwoSeparateOutputs",
    "OnnxTest.FusionGatedProduct",
    "OnnxTest.FusionKeyExpandReshapeTransposeScale",
    "OnnxTest.FusionMaskedSoftmaxSinglePass",
    "OnnxTest.FusionMaskedSoftmaxTwoPasses",
    "OnnxTest.FusionRotarySliceConcatScale",
    "OnnxTest.FusionTrigActivationMix",
    "OnnxTest.ContribMatMulNBitsPackedOddZeroPointBlock",
    "OnnxTest.ContribMatMulNBitsFullPackedZeroPointProjection",
    "OnnxTest.ContribMatMulNBitsPartialWeightBlock",
    "OnnxTest.ContribGatherBlockQuantizedThenRms",
    "OnnxTest.ContribBoundedGroupedAttentionEmptyPast",
    "OnnxTest.ContribBoundedGroupedAttentionInteriorPast",
    "OnnxTest.ContribBoundedGroupedAttentionMaximumPast",
    "OnnxTest.ContribMatMulNBitsDeepSplitK",
    "OnnxTest.ContribMatMulNBitsWideOutput",
    "OnnxTest.ContribQuantizedGatedMlp",
    "OnnxTest.ContribTiedEmbeddingDeduplicatesStaticBytes",
    "OnnxTest.MatMulRelu",
    "OnnxTest.MatMulBeyondLibraryOutput",
    "OnnxTest.MatMulBeyondLibraryAttentionScores",
    "OnnxTest.MatMulBeyondLibraryReduction",
    "OnnxTest.MatMulBroadcastsBothBatchOperands",
    "OnnxTest.ReduceMeanAxesInput",
    "OnnxTest.ReduceMeanEmptyAxesIdentity",
    "OnnxTest.ReduceMeanEveryAxis",
    "OnnxTest.ReduceMeanLastAxis",
    "OnnxTest.ReduceMeanLongRows",
    "OnnxTest.ReduceMeanNonAdjacentAxes",
    "OnnxTest.ReduceMeanOpset18EveryAxis",
    "OnnxTest.PowBroadcastFractional",
    "OnnxTest.PowBroadcastIntegers",
    "OnnxTest.PowFour",
    "OnnxTest.PowFractionalConstant",
    "OnnxTest.PowHalf",
    "OnnxTest.PowNegativeFractionalConstant",
    "OnnxTest.PowNegativeHalf",
    "OnnxTest.PowNegativeOne",
    "OnnxTest.PowNegativeThree",
    "OnnxTest.PowNegativeTwo",
    "OnnxTest.PowOne",
    "OnnxTest.PowThree",
    "OnnxTest.PowZero",
    "OnnxTest.SqrtMagnitudesAndZeros",
    "OnnxTest.SqrtOfVariance",
    "OnnxTest.SubtractBroadcastInputs",
    "OnnxTest.SubtractConstant",
}

CORE_CASES = {
    "DeviceWordTest.PreservesFloatBitsInByteTexels",
    "DeviceWordTest.PreservesUintBitsInByteTexels",
    "OpenCLTest.DispatchesOneKernelFromTwoBufferSites",
    "OpenCLTest.DisposesAndRecreatesTheKernel",
    "OpenCLTest.EvaluatesEqualityLatchAcrossSeeds",
    "OpenCLTest.IteratesTwoRowsBeforeReturning",
    "OpenCLTest.KeepsManagedStringAndBorrowedArrayThroughDeviceAwait",
    "OpenCLTest.LooksUpThreeNamedKernelsAfterHostLinking",
    "OpenCLTest.PassesSeparateBuffersThroughAHostHelper",
    "OpenCLTest.ReadsBothRowsOfAConstantTable",
    "OpenCLTest.ReadsConstantTableAtAnIndexedByteOffset",
    "OpenCLTest.RunsTwoUserKernelsWithIdenticalSyncAndAsyncResults",
    "OpenCLTest.SchedulesUserKernelsAcrossVirtualFrames",
    "WaterDeviceTest.BuildsNeighborListsNearestBandFirst",
    "WaterDeviceTest.ConservesEnergyAndConvergesWhenHalvingTheStep",
    "WaterDeviceTest.CountsAndRoundsLiquidParticlesPerCell",
    "WaterDeviceTest.CountsNeighborsAndExposesDenseOverflow",
    "WaterDeviceTest.DriftsParticlesAndReflectsAllSixWalls",
    "WaterDeviceTest.FiltersNonreciprocalNeighbors",
    "WaterDeviceTest.MatchesAnalyticalForcesAndEnergyAtTheCutoff",
    "WaterDeviceTest.MatchesSeededLangevinAndDeterministicKicks",
    "WaterDeviceTest.MeasuresTetrahedralOrderForIceDisorderedAndSparseStates",
    "WaterDeviceTest.MeltsOnlyTheHeatedHalfOfTheIceBlock",
    "WaterDeviceTest.ReachesBothTargetsAfterCoolingTheBath",
    "WaterDeviceTest.ThermostatSamplesTheTwoLocalTemperatureDistributions",
    "WaterMdTest.AcceptsTemperatureAndParametersAndRejectsInvalidValues",
    "WaterMdTest.AdvancesTwelveStepsAndRecreatesTheSimulation",
    "WaterMdTest.MeasuresLiquidFractionFromThePublishedState",
    "WaterMdTest.RestoresTheTemperatureGridAfterPremelting",
}

WINDOWS_RENDERER_CASES = {
    "DeviceWordTest.KeepsDivergentBranchesIndependentInFourWordTexels",
    "DeviceWordTest.PreservesFloatBitsInFloatTexels",
    "DeviceWordTest.PreservesUintBitsInFloatTexels",
    "ResidentDeviceTest.ReadsBackCopiesPaddingAndInPlaceWrites",
    "ResidentDeviceTest.RejectsBuffersLargerThanTheDeviceBudget",
    "ResidentDeviceTest.ReusesShaderCacheAndReplacesStaleEntries",
}

TRITON_CASES = {
    "TritonTest.DotWithFlattenedTiles",
    "TritonTest.DotWithLoopedInnerTiles",
    "TritonTest.DotWithStridesAndAccumulator",
    "TritonTest.DotWithTwoDimensionalTiles",
    "TritonTest.DotWithoutAccumulator",
    "TritonTest.GuardedIndirectGather",
    "TritonTest.MaskedAddSingleLane",
    "TritonTest.MaskedAddPartialSecondProgram",
    "TritonTest.MaskedAddFullGrid",
    "TritonTest.RowSumEmpty",
    "TritonTest.RowSumOneColumn",
    "TritonTest.RowSumNearFull",
    "TritonTest.RowSumFull",
    "TritonTest.RowSquareSum",
    "TritonTest.TransposedAffineView",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--triton", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(subprocess.check_output(
        ["ctest", "--test-dir", str(args.build_dir), "--show-only=json-v1"],
        encoding="utf-8",
    ))
    enabled = {
        test["name"]
        for test in manifest["tests"]
        if not any(
            prop["name"] == "DISABLED" and prop["value"]
            for prop in test.get("properties", [])
        )
    }
    required = CORE_CASES | ONNX_CASES
    if sys.platform == "win32":
        required |= WINDOWS_RENDERER_CASES
    if args.triton:
        required |= TRITON_CASES
    missing = required - enabled
    if missing:
        raise SystemExit(
            "Missing or disabled Native reference CTests: " + ", ".join(sorted(missing))
        )


if __name__ == "__main__":
    main()
