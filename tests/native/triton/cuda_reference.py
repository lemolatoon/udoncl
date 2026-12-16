"""Check real CUDA Triton load/store masking without a PyTorch dependency."""

import ctypes as c
from pathlib import Path
import sys

import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "infrastructure/triton"))
from vector_add import add_kernel


@triton.jit
def add_masked_kernel(x, y, output, n_elements, BLOCK_SIZE: tl.constexpr):
    index = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = index < n_elements
    a = tl.load(x + index, mask=in_bounds & ((index & 3) != 1), other=7.0)
    b = tl.load(y + index, mask=in_bounds, other=0.0)
    tl.store(output + index, a + b, mask=in_bounds & ((index & 7) != 2))


class DeviceBuffer:
    dtype = 'float32'

    def __init__(self, address):
        self.address = address

    def data_ptr(self):
        return self.address.value


def main():
    driver = c.CDLL('libcuda.so.1')

    def check(name, types, *args):
        function = getattr(driver, name)
        function.argtypes = types
        function.restype = c.c_int
        status = function(*args)
        if status:
            raise RuntimeError(f'{name} returned CUDA status {status}')

    check('cuInit', [c.c_uint], 0)
    context = c.c_void_p()
    check('cuDevicePrimaryCtxRetain', [c.POINTER(c.c_void_p), c.c_int], c.byref(context), 0)
    check('cuCtxSetCurrent', [c.c_void_p], context)

    def validate(kernel, capacity, counts):
        array = c.c_float * capacity
        first = array(*range(capacity))
        second = array(*(2 * index for index in range(capacity)))
        sentinel = -1111.0
        baseline = array(*([sentinel] * capacity))
        actual = array()
        addresses = []
        size = c.sizeof(array)
        try:
            for values in (first, second, baseline):
                address = c.c_uint64()
                check('cuMemAlloc_v2', [c.POINTER(c.c_uint64), c.c_size_t], c.byref(address), size)
                addresses.append(address)
                check('cuMemcpyHtoD_v2', [c.c_uint64, c.c_void_p, c.c_size_t], address, values, size)
            buffers = [DeviceBuffer(address) for address in addresses]
            for count in counts:
                check('cuMemcpyHtoD_v2', [c.c_uint64, c.c_void_p, c.c_size_t], addresses[-1], baseline, size)
                kernel[(triton.cdiv(count, 256),)](*buffers, count, BLOCK_SIZE=256, num_warps=4)
                check('cuCtxSynchronize', [])
                check('cuMemcpyDtoH_v2', [c.c_void_p, c.c_uint64, c.c_size_t], actual, addresses[-1], size)
                for index in range(capacity):
                    masked = kernel is add_masked_kernel
                    expected = sentinel
                    if index < count and (not masked or (index & 7) != 2):
                        expected = (7.0 if masked and (index & 3) == 1 else first[index]) + second[index]
                    assert actual[index] == expected, (kernel.__name__, count, index, actual[index], expected)
        finally:
            for address in addresses:
                check('cuMemFree_v2', [c.c_uint64], address)

    try:
        validate(add_kernel, 259, (1, 255, 256, 257, 259))
        validate(add_masked_kernel, 512, (1, 259, 512))
    finally:
        check('cuCtxSetCurrent', [c.c_void_p], None)
        check('cuDevicePrimaryCtxRelease', [c.c_int], 0)


if __name__ == '__main__':
    main()
