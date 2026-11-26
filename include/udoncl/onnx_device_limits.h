#ifndef UDONCL_ONNX_DEVICE_LIMITS_H
#define UDONCL_ONNX_DEVICE_LIMITS_H

/* Element limits of the Device-resident UdonONNXOperators MatMulNBits Q4
 * kernel (udononnx_matmul_nbits_q4,
 * libraries/udononnxoperators/device/matmul_nbits.cl). The ONNX Host planner
 * accepts a node within them (isDeviceQ4Node), the OpenCL AOT runtime checks
 * them before it dispatches the kernel, and the Unity access contract of the
 * kernel (DescribeUnityDeviceKernels) sizes its input textures from them, so
 * this header is their only definition. It is plain C for the runtime. */

/* Rows of the activation, output columns N and reduction depth K. */
#define UDONCL_Q4_MAX_ROWS 4
#define UDONCL_Q4_MAX_COLUMNS 65536
#define UDONCL_Q4_MAX_DEPTH 8192
/* K blocks of 32 elements; a block is 16 packed bytes (four words) and one
 * scale. */
#define UDONCL_Q4_BLOCK_ELEMENTS 32
#define UDONCL_Q4_MAX_BLOCKS                                                   \
  ((UDONCL_Q4_MAX_DEPTH + UDONCL_Q4_BLOCK_ELEMENTS - 1) /                      \
   UDONCL_Q4_BLOCK_ELEMENTS)
#define UDONCL_Q4_BLOCK_WORDS 4
/* K blocks one fragment accumulates, partial planes one dispatch writes or
 * sums, and words of the output surface every dispatch rewrites. They must
 * equal UDONONNX_Q4_DISPATCH_BLOCKS, UDONONNX_Q4_MAX_SPLITS and
 * UDONONNX_Q4_SURFACE_WORDS of matmul_nbits.cl. */
#define UDONCL_Q4_DISPATCH_BLOCKS 256
#define UDONCL_Q4_MAX_SPLITS 64
#define UDONCL_Q4_SURFACE_WORDS 131072

/* udononnx_gather_block_quantized_q4 (GatherBlockQuantized with 4-bit
 * uint8 data, block size 32, gather_axis 0, quantize_axis 1): rows of the
 * table, unpacked columns (a multiple of the block), and output words. The
 * packed table then fills at most one 8192 x 8192-word Device buffer
 * texture. */
#define UDONCL_GBQ_MAX_ROWS 65536
#define UDONCL_GBQ_MAX_COLUMNS 8192
#define UDONCL_GBQ_BLOCK_ELEMENTS 32
#define UDONCL_GBQ_MAX_WORDS 16384

#endif
