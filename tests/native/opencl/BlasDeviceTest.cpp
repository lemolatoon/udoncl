#include "DeviceTest.h"
#include "VRC/Runtime/OpenCL/Backend.h"
#include "VRC/Testing/NativeOpenCL/Runtime.h"
#include "udonblas.h"
#include "udonblas_device_source.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace udoncl::testing {
namespace {
struct Case {
  udonblasOperation_t transa, transb;
  int m, n, k, lda, ldb, ldc;
  float alpha, beta;
};

struct SaxpyCase {
  int n, incx, incy;
  float alpha;
};

struct GemvCase {
  udonblasOperation_t trans;
  int m, n, lda, incx, incy;
  float alpha, beta;
};

struct DotCase {
  int n, incx, incy;
};

int storedWords(udonblasOperation_t operation, int rows, int columns,
                int leadingDimension) {
  return leadingDimension * (operation == UDONBLAS_OP_N ? columns : rows);
}

float value(int index, int salt) {
  int bits = ((index + 3) * (salt * 7 + 11)) % 29;
  return (float(bits) - 14.0f) * 0.0625f;
}

void reference(const Case &test, const std::vector<float> &a,
               const std::vector<float> &b, std::vector<float> &c) {
  for (int column = 0; column < test.n; ++column)
    for (int row = 0; row < test.m; ++row) {
      float sum = 0.0f;
      for (int inner = 0; inner < test.k; ++inner) {
        int aIndex = test.transa == UDONBLAS_OP_N ? row + inner * test.lda
                                                  : inner + row * test.lda;
        int bIndex = test.transb == UDONBLAS_OP_N ? inner + column * test.ldb
                                                  : column + inner * test.ldb;
        sum += a[aIndex] * b[bIndex];
      }
      int cIndex = row + column * test.ldc;
      c[cIndex] = test.alpha * sum + test.beta * c[cIndex];
    }
}

void require(udonblasStatus_t actual, udonblasStatus_t expected,
             const char *operation) {
  if (actual != expected)
    throw std::runtime_error(std::string(operation) + " returned " +
                             std::to_string(actual) + ", expected " +
                             std::to_string(expected));
}

void gemvReference(const GemvCase &test, const std::vector<float> &a,
                   const std::vector<float> &x, std::vector<float> &y) {
  int inputLength = test.trans == UDONBLAS_OP_N ? test.n : test.m;
  int outputLength = test.trans == UDONBLAS_OP_N ? test.m : test.n;
  int xStart = test.incx < 0 ? (1 - inputLength) * test.incx : 0;
  int yStart = test.incy < 0 ? (1 - outputLength) * test.incy : 0;
  for (int row = 0; row < outputLength; ++row) {
    float sum = 0.0f;
    for (int inner = 0; inner < inputLength; ++inner) {
      int matrixIndex = test.trans == UDONBLAS_OP_N ? row + inner * test.lda
                                                    : inner + row * test.lda;
      sum += a[matrixIndex] * x[xStart + inner * test.incx];
    }
    int yIndex = yStart + row * test.incy;
    y[yIndex] = test.alpha * sum + test.beta * y[yIndex];
  }
}

class BlasDeviceTest : public DeviceTest {
protected:
  void SetUp() override {
    DeviceTest::SetUp();
    if (::testing::Test::HasFatalFailure())
      return;
    struct Kernel {
      const char *source;
      const char *name;
      uint32_t id, width, height, scalars;
    };
    constexpr Kernel kernels[] = {
        {"sgemm.cl", "udonblas_sgemm", 100, 32, 32, 10},
        {"sgemv.cl", "udonblas_sgemv", 101, 1024, 1, 8},
        {"saxpy.cl", "udonblas_saxpy", 102, 1024, 1, 4},
        {"sdot.cl", "udonblas_sdot_product", 103, 1024, 1, 3},
        {"sdot.cl", "udonblas_sdot_reduce", 104, 1024, 1, 2},
    };
    const auto artifact = outputDirectory() / "shaders";
    std::filesystem::create_directories(artifact / "kernels");
    std::vector<native_opencl::GatherBinding> bindings;
    for (const auto &kernel : kernels) {
      const auto input =
          sourceDirectory() / "libraries/udonblas/device" / kernel.source;
      const auto device =
          outputDirectory() / (std::string(kernel.source) + ".bc");
      if (!std::filesystem::exists(device)) {
        const auto compile = CompileDeviceOpenCL(input, device);
        ASSERT_EQ(compile.exitCode, 0) << compile;
      }
      const auto configure =
          outputDirectory() / (std::string(kernel.name) + ".json");
      std::ofstream(configure)
          << "{\"schema_version\":1,\"profile\":\"gather-f32\",\"words\":1024"
             ",\"kernel\":\""
          << kernel.name << "\",\"kernel_id\":" << kernel.id
          << ",\"global_size\":[" << kernel.width << ',' << kernel.height
          << ",1],\"local_size\":[1,1,1],\"global_offset\":[0,0,0]}";
      const auto bundle = outputDirectory() / kernel.name;
      const auto emit =
          Run(compiler(),
              {"--emit-native-device-bundle", configure.string(),
               "--device-llvm", device.string(), "-o", bundle.string()});
      ASSERT_EQ(emit.exitCode, 0) << emit;
      const std::string shader =
          "kernels/kernel_" + std::to_string(kernel.id) + ".hlsl";
      auto path = artifact / shader;
      std::filesystem::copy_file(bundle / shader, path);
#ifndef _WIN32
      path.replace_extension(".spv");
#endif
      bindings.push_back({kernel.id, 1024, kernel.scalars, kernel.name,
                          path.string(), kernel.width, kernel.height});
    }
    const auto shaders = PrepareNativeShaders(artifact);
    ASSERT_EQ(shaders.exitCode, 0) << shaders;
    std::string vertex;
#ifndef _WIN32
    vertex = (artifact / "fullscreen.spv").string();
    if (const auto icd = SoftwareVulkanIcd(); !icd.empty()) {
      ASSERT_EQ(setenv("VK_DRIVER_FILES", icd.c_str(), 0), 0);
      ASSERT_EQ(setenv("VK_ICD_FILENAMES", icd.c_str(), 0), 0);
    }
#endif
    session = std::make_unique<native_opencl::Session>(UDONBLAS_DEVICE_SOURCE,
                                                       bindings, vertex);
    ASSERT_EQ(udonblasCreate(&handle), UDONBLAS_STATUS_SUCCESS);
  }

  void TearDown() override {
    if (handle)
      EXPECT_EQ(udonblasDestroy(handle), UDONBLAS_STATUS_SUCCESS);
    if (session)
      EXPECT_EQ(udoncl_cl_live_objects(), 0);
  }

  udonblasHandle_t handle = 0;

private:
  std::unique_ptr<native_opencl::Session> session;
};

TEST_F(BlasDeviceTest, GemmWithTransposesAndBeta) {
  const std::array<Case, 5> cases{{
      {UDONBLAS_OP_N, UDONBLAS_OP_N, 4, 5, 3, 4, 3, 4, 1.0f, 0.0f},
      {UDONBLAS_OP_T, UDONBLAS_OP_N, 5, 3, 4, 4, 4, 5, 0.75f, -0.25f},
      {UDONBLAS_OP_N, UDONBLAS_OP_T, 3, 6, 5, 4, 7, 5, -1.25f, 0.5f},
      {UDONBLAS_OP_C, UDONBLAS_OP_T, 7, 2, 6, 8, 3, 9, 0.5f, 1.0f},
      {UDONBLAS_OP_N, UDONBLAS_OP_N, 16, 16, 16, 16, 16, 16, 1.0f, 0.125f},
  }};
  float maximumError = 0.0f;
  for (size_t caseIndex = 0; caseIndex < cases.size(); ++caseIndex) {
    SCOPED_TRACE(caseIndex);
    const Case &test = cases[caseIndex];
    int aWords = storedWords(test.transa, test.m, test.k, test.lda);
    int bWords = storedWords(test.transb, test.k, test.n, test.ldb);
    std::vector<float> a(aWords), b(bWords), actual(test.ldc * test.n),
        expected;
    for (int index = 0; index < aWords; ++index)
      a[index] = value(index, int(caseIndex) + 1);
    for (int index = 0; index < bWords; ++index)
      b[index] = value(index, int(caseIndex) + 7);
    for (size_t index = 0; index < actual.size(); ++index)
      actual[index] = value(int(index), int(caseIndex) + 13);
    expected = actual;
    reference(test, a, b, expected);
    require(udonblasSgemm(handle, test.transa, test.transb, test.m, test.n,
                          test.k, &test.alpha, a.data(), test.lda, b.data(),
                          test.ldb, &test.beta, actual.data(), test.ldc),
            UDONBLAS_STATUS_SUCCESS, "udonblasSgemm");
    for (int column = 0; column < test.n; ++column)
      for (int row = 0; row < test.m; ++row) {
        int index = row + column * test.ldc;
        maximumError =
            std::max(maximumError, std::abs(actual[index] - expected[index]));
      }
  }
  EXPECT_LE(maximumError, 0.0005f)
      << "UdonBLAS SGEMM CPU/Device results diverged";
}

TEST_F(BlasDeviceTest, GemmUsesTheFullMnistDenseInput) {
  // Exercise the exact logical Dense dimensions used by the ONNX MNIST graph
  // through one public SGEMM call. UdonBLAS owns the 16-word Device tiling.
  constexpr int denseM = 1, denseN = 10, denseK = 144;
  constexpr int denseLda = denseM, denseLdb = denseK, denseLdc = denseM;
  std::vector<float> denseA(denseLda * denseK);
  std::vector<float> denseB(denseLdb * denseN);
  std::vector<float> denseActual(denseLdc * denseN);
  for (size_t index = 0; index < denseA.size(); ++index)
    denseA[index] = value(int(index), 101);
  for (size_t index = 0; index < denseB.size(); ++index)
    denseB[index] = value(int(index), 103);
  for (size_t index = 0; index < denseActual.size(); ++index)
    denseActual[index] = value(int(index), 107);
  std::vector<float> denseExpected = denseActual;
  const Case denseCase{UDONBLAS_OP_N, UDONBLAS_OP_N, denseM,   denseN, denseK,
                       denseLda,      denseLdb,      denseLdc, 1.0f,   0.0f};
  reference(denseCase, denseA, denseB, denseExpected);
  require(udonblasSgemm(handle, denseCase.transa, denseCase.transb, denseCase.m,
                        denseCase.n, denseCase.k, &denseCase.alpha,
                        denseA.data(), denseCase.lda, denseB.data(),
                        denseCase.ldb, &denseCase.beta, denseActual.data(),
                        denseCase.ldc),
          UDONBLAS_STATUS_SUCCESS, "udonblasSgemm M1N10K144");
  float denseMaximumError = 0.0f;
  for (size_t index = 0; index < denseActual.size(); ++index)
    denseMaximumError = std::max(
        denseMaximumError, std::abs(denseActual[index] - denseExpected[index]));
  EXPECT_LE(denseMaximumError, 0.0005f)
      << "UdonBLAS tiled M1N10K144 SGEMM CPU/Device results diverged";
}

TEST_F(BlasDeviceTest, GemvHonorsStridedAndReversedVectors) {
  const std::array<GemvCase, 4> gemvCases{{
      {UDONBLAS_OP_N, 4, 6, 5, 1, 1, 0.75f, -0.25f},
      {UDONBLAS_OP_T, 5, 3, 7, 2, 3, -1.25f, 0.5f},
      {UDONBLAS_OP_C, 3, 5, 4, -2, -3, 0.5f, 1.0f},
      {UDONBLAS_OP_N, 16, 16, 16, 1, 1, 1.0f, 0.0f},
  }};
  float gemvMaximumError = 0.0f;
  for (size_t caseIndex = 0; caseIndex < gemvCases.size(); ++caseIndex) {
    const GemvCase &test = gemvCases[caseIndex];
    int inputLength = test.trans == UDONBLAS_OP_N ? test.n : test.m;
    int outputLength = test.trans == UDONBLAS_OP_N ? test.m : test.n;
    int xSpan = 1 + (inputLength - 1) * std::abs(test.incx);
    int ySpan = 1 + (outputLength - 1) * std::abs(test.incy);
    std::vector<float> a(test.lda * test.n), x(xSpan), actual(ySpan), expected;
    for (size_t index = 0; index < a.size(); ++index)
      a[index] = value(int(index), int(caseIndex) + 53);
    for (int index = 0; index < xSpan; ++index)
      x[index] = value(index, int(caseIndex) + 59);
    for (int index = 0; index < ySpan; ++index)
      actual[index] = value(index, int(caseIndex) + 61);
    expected = actual;
    gemvReference(test, a, x, expected);
    require(udonblasSgemv(handle, test.trans, test.m, test.n, &test.alpha,
                          a.data(), test.lda, x.data(), test.incx, &test.beta,
                          actual.data(), test.incy),
            UDONBLAS_STATUS_SUCCESS, "udonblasSgemv");
    int yStart = test.incy < 0 ? (1 - outputLength) * test.incy : 0;
    for (int element = 0; element < outputLength; ++element) {
      int index = yStart + element * test.incy;
      gemvMaximumError =
          std::max(gemvMaximumError, std::abs(actual[index] - expected[index]));
    }
  }
  EXPECT_LE(gemvMaximumError, 0.0005f)
      << "UdonBLAS SGEMV CPU/Device results diverged";
}

TEST_F(BlasDeviceTest, SaxpyHonorsStridedAndReversedVectors) {
  const std::array<SaxpyCase, 4> saxpyCases{{
      {7, 1, 1, 1.25f},
      {9, 2, 3, -0.75f},
      {8, -2, -3, 0.5f},
      {UDONBLAS_SAXPY_MAX_N, 1, 1, -0.125f},
  }};
  float saxpyMaximumError = 0.0f;
  for (size_t caseIndex = 0; caseIndex < saxpyCases.size(); ++caseIndex) {
    const SaxpyCase &test = saxpyCases[caseIndex];
    int xSpan = 1 + (test.n - 1) * std::abs(test.incx);
    int ySpan = 1 + (test.n - 1) * std::abs(test.incy);
    int xStart = test.incx < 0 ? (1 - test.n) * test.incx : 0;
    int yStart = test.incy < 0 ? (1 - test.n) * test.incy : 0;
    std::vector<float> x(xSpan), actual(ySpan), expected;
    for (int index = 0; index < xSpan; ++index)
      x[index] = value(index, int(caseIndex) + 37);
    for (int index = 0; index < ySpan; ++index)
      actual[index] = value(index, int(caseIndex) + 43);
    expected = actual;
    for (int element = 0; element < test.n; ++element) {
      int xIndex = xStart + element * test.incx;
      int yIndex = yStart + element * test.incy;
      expected[yIndex] = test.alpha * x[xIndex] + expected[yIndex];
    }
    require(udonblasSaxpy(handle, test.n, &test.alpha, x.data(), test.incx,
                          actual.data(), test.incy),
            UDONBLAS_STATUS_SUCCESS, "udonblasSaxpy");
    for (int element = 0; element < test.n; ++element) {
      int yIndex = yStart + element * test.incy;
      saxpyMaximumError = std::max(saxpyMaximumError,
                                   std::abs(actual[yIndex] - expected[yIndex]));
    }
  }
  EXPECT_LE(saxpyMaximumError, 0.0005f)
      << "UdonBLAS SAXPY CPU/Device results diverged";
}

TEST_F(BlasDeviceTest, DotHonorsStridesAndMaximumLength) {
  const std::array<DotCase, 4> dotCases{{
      {1, 1, 1},
      {7, 2, 3},
      {23, -2, -3},
      {UDONBLAS_SDOT_MAX_N, 1, 1},
  }};
  float dotMaximumError = 0.0f;
  for (size_t caseIndex = 0; caseIndex < dotCases.size(); ++caseIndex) {
    const DotCase &test = dotCases[caseIndex];
    int xSpan = 1 + (test.n - 1) * std::abs(test.incx);
    int ySpan = 1 + (test.n - 1) * std::abs(test.incy);
    int xStart = test.incx < 0 ? (1 - test.n) * test.incx : 0;
    int yStart = test.incy < 0 ? (1 - test.n) * test.incy : 0;
    std::vector<float> x(xSpan), y(ySpan);
    for (int index = 0; index < xSpan; ++index)
      x[index] = value(index, int(caseIndex) + 67);
    for (int index = 0; index < ySpan; ++index)
      y[index] = value(index, int(caseIndex) + 71);
    float expected = 0.0f;
    for (int element = 0; element < test.n; ++element)
      expected +=
          x[xStart + element * test.incx] * y[yStart + element * test.incy];
    float actual = 0.0f;
    require(udonblasSdot(handle, test.n, x.data(), test.incx, y.data(),
                         test.incy, &actual),
            UDONBLAS_STATUS_SUCCESS, "udonblasSdot");
    dotMaximumError = std::max(dotMaximumError, std::abs(actual - expected));
  }
  EXPECT_LE(dotMaximumError, 0.0005f)
      << "UdonBLAS SDOT CPU/Device results diverged";
}

TEST_F(BlasDeviceTest, RejectsUnsupportedShapesAndInvalidArguments) {
  float one = 1.0f, values[4]{};
  require(udonblasSgemm(0, UDONBLAS_OP_N, UDONBLAS_OP_N, 1, 1, 1, &one, values,
                        1, values, 1, &one, values, 1),
          UDONBLAS_STATUS_NOT_INITIALIZED, "invalid handle");
  require(udonblasSgemm(handle, UDONBLAS_OP_N, UDONBLAS_OP_N, 17, 1, 1, &one,
                        values, 17, values, 1, &one, values, 17),
          UDONBLAS_STATUS_NOT_SUPPORTED, "oversized matrix");
  require(udonblasSgemm(handle, udonblasOperation_t(9), UDONBLAS_OP_N, 1, 1, 1,
                        &one, values, 1, values, 1, &one, values, 1),
          UDONBLAS_STATUS_INVALID_VALUE, "invalid transpose");
  require(udonblasSaxpy(handle, 1, &one, values, 0, values, 1),
          UDONBLAS_STATUS_INVALID_VALUE, "zero SAXPY increment");
  require(udonblasSaxpy(handle, 129, &one, values, 2, values, 1),
          UDONBLAS_STATUS_NOT_SUPPORTED, "oversized SAXPY span");
  require(udonblasSgemv(handle, udonblasOperation_t(9), 1, 1, &one, values, 1,
                        values, 1, &one, values, 1),
          UDONBLAS_STATUS_INVALID_VALUE, "invalid GEMV transpose");
  require(udonblasSgemv(handle, UDONBLAS_OP_N, 2, 1, &one, values, 1, values, 1,
                        &one, values, 1),
          UDONBLAS_STATUS_INVALID_VALUE, "invalid GEMV lda");
  require(udonblasSgemv(handle, UDONBLAS_OP_N, 17, 1, &one, values, 17, values,
                        1, &one, values, 1),
          UDONBLAS_STATUS_NOT_SUPPORTED, "oversized GEMV matrix");
  float dotResult = 1.0f;
  require(udonblasSdot(handle, 0, values, 1, values, 1, &dotResult),
          UDONBLAS_STATUS_SUCCESS, "empty SDOT");
  if (dotResult != 0.0f)
    throw std::runtime_error("empty SDOT did not return zero");
  require(udonblasSdot(handle, 1, values, 0, values, 1, &dotResult),
          UDONBLAS_STATUS_INVALID_VALUE, "zero SDOT increment");
  require(udonblasSdot(handle, 129, values, 2, values, 1, &dotResult),
          UDONBLAS_STATUS_NOT_SUPPORTED, "oversized SDOT span");
  require(udonblasSdot(handle, 1, values, 1, values, 1, nullptr),
          UDONBLAS_STATUS_INVALID_VALUE, "null SDOT result");
}

} // namespace
} // namespace udoncl::testing
