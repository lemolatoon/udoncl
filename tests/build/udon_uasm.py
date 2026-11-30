"""A small interpreter of the Udon assembly that Host C compiles to.

The Host end-to-end tests compile C through the real pipeline and evaluate
the exported events of host.uasm with this interpreter. It runs the Udon
instructions and the externs the Host lowering emits for integer, raw heap,
Byte heap and float bit operations with the semantics of their C#
implementations: SystemInt32 and SystemInt64 arithmetic wraps, division
truncates toward zero and throws for a zero divisor or the minimum divided
by -1, shift counts are masked, System.Convert throws out of range (so
Convert.ToByte(300) halts the VM, as it does on the editor VM) and rounds a
double to the nearest float, and System.Single arithmetic rounds each
result. SystemUInt32 values are non-negative; their division throws for a
zero divisor. A SystemByteArray is a bytearray, a SystemSingleArray a
SingleArray of floats, a SystemUInt16Array a UInt16Array of integers from 0
to 65535, and Buffer.BlockCopy copies bytes between any two of them and a
SystemInt32Array, little-endian, with memmove semantics. Buffer.SetByte
writes one byte of any of them, Array.Clear zeroes elements (words of an
int[], floats of a float[], 16-bit elements of a ushort[], bytes of a
byte[]), and the five-argument Array.Copy copies elements between arrays of
one element type, with memmove semantics within one array.
Convert.ToUInt16(Int32) throws out of range (70000 or -1), and
Convert.ToInt32(UInt16) is exact, as on the editor VM. Like the binding, a
Program sets the raw heap and every typed heap the manifest names from their
images (typed_heap_images).
"""

import math
import re
import struct

# The Host flags of udoncl_add_host_library (UdonCLConfig.cmake).
HOST_FLAGS = [
    '-target', 'spir-unknown-unknown', '-x', 'c', '-std=c11', '-nostdlibinc',
    '-Xclang', '-fdefault-calling-conv=cdecl', '-O1', '-fno-inline',
    '-fno-discard-value-names', '-fomit-frame-pointer', '-ffp-contract=off',
    '-emit-llvm', '-c',
]


def signed(value, bits):
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


def quotient(lhs, rhs):
    """The C (and C#) quotient, rounded toward zero."""
    magnitude = abs(lhs) // abs(rhs)
    return magnitude if (lhs < 0) == (rhs < 0) else -magnitude


# Instruction sizes in bytes; a jump to 0xFFFFFFFC returns.
SIZES = {'NOP': 4, 'POP': 4, 'COPY': 4, 'PUSH': 8, 'JUMP_IF_FALSE': 8,
         'JUMP': 8, 'EXTERN': 8, 'JUMP_INDIRECT': 8, 'ANNOTATION': 8}
RETURN = 0xFFFFFFFC


def parse_value(kind, text):
    if text == 'null':
        if kind == 'SystemBoolean':
            return False
        if kind in ('SystemSingle', 'SystemDouble'):
            return 0.0
        if kind.startswith('SystemInt') or kind in ('SystemByte',
                                                   'SystemUInt16'):
            return 0
        return None
    if kind == 'SystemBoolean':
        return text == 'true'
    if kind in ('SystemSingle', 'SystemDouble'):
        return float(text)
    return int(text, 0)


def single(value):
    """`value` rounded to the nearest System.Single, ties to even."""
    try:
        return struct.unpack('<f', struct.pack('<f', value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def checked(value, bits):
    """System.Convert of an integer, which throws out of range."""
    if not -(1 << (bits - 1)) <= value < 1 << (bits - 1):
        raise OverflowError(f'{value} does not fit Int{bits}')
    return value


def checked_unsigned(value, bits):
    """System.Convert to an unsigned integer, which throws out of range."""
    if not 0 <= value < 1 << bits:
        raise OverflowError(f'{value} does not fit UInt{bits}')
    return value


def divide(bits):
    def apply(lhs, rhs):
        if rhs == 0 or (lhs == -(1 << (bits - 1)) and rhs == -1):
            raise ArithmeticError(f'{lhs} / {rhs} throws in C#')
        return quotient(lhs, rhs)
    return apply


def remainder(bits):
    def apply(lhs, rhs):
        if rhs == 0 or (lhs == -(1 << (bits - 1)) and rhs == -1):
            raise ArithmeticError(f'{lhs} % {rhs} throws in C#')
        return lhs - quotient(lhs, rhs) * rhs
    return apply


def integer_operators(bits):
    mask = bits - 1
    return {
        'op_Addition': lambda a, b: signed(a + b, bits),
        'op_Subtraction': lambda a, b: signed(a - b, bits),
        'op_Multiplication': lambda a, b: signed(a * b, bits),
        'op_Division': divide(bits),
        'op_Remainder': remainder(bits),
        'op_LogicalAnd': lambda a, b: a & b,
        'op_LogicalOr': lambda a, b: a | b,
        'op_LogicalXor': lambda a, b: a ^ b,
        'op_LeftShift': lambda a, b: signed(a << (b & mask), bits),
        'op_RightShift': lambda a, b: a >> (b & mask),
        'op_UnaryMinus': lambda a: signed(-a, bits),
        'op_UnaryNegation': lambda a: signed(~a, bits),
        'op_LessThan': lambda a, b: a < b,
        'op_LessThanOrEqual': lambda a, b: a <= b,
        'op_GreaterThan': lambda a, b: a > b,
        'op_GreaterThanOrEqual': lambda a, b: a >= b,
        'op_Equality': lambda a, b: a == b,
        'op_Inequality': lambda a, b: a != b,
    }


def float_divide(lhs, rhs):
    if rhs == 0:
        if lhs == 0 or math.isnan(lhs):
            return math.nan
        return math.copysign(math.inf, lhs) * math.copysign(1.0, rhs)
    return lhs / rhs


def float_operators(rounding):
    """IEEE arithmetic of a double, rounded to the operand type: exact for
    System.Single, whose results a double holds before rounding."""
    return {
        'op_Addition': lambda a, b: rounding(a + b),
        'op_Subtraction': lambda a, b: rounding(a - b),
        'op_Multiplication': lambda a, b: rounding(a * b),
        'op_Division': lambda a, b: rounding(float_divide(a, b)),
        'op_UnaryMinus': lambda a: -a,
        'op_LessThan': lambda a, b: a < b,
        'op_LessThanOrEqual': lambda a, b: a <= b,
        'op_GreaterThan': lambda a, b: a > b,
        'op_GreaterThanOrEqual': lambda a, b: a >= b,
        'op_Equality': lambda a, b: a == b,
        'op_Inequality': lambda a, b: a != b,
    }


def bits_to_single(bits):
    return struct.unpack('<f', struct.pack('<i', bits))[0]


def single_to_bits(value):
    return struct.unpack('<i', struct.pack('<f', value))[0]


def bits_to_double(bits):
    return struct.unpack('<d', struct.pack('<q', bits))[0]


def double_to_bits(value):
    return struct.unpack('<q', struct.pack('<d', value))[0]


def array_get(array, index):
    if not 0 <= index < len(array):
        raise IndexError(f'array index {index} of {len(array)}')
    return array[index]


def array_set(array, index, value):
    if not 0 <= index < len(array):
        raise IndexError(f'array index {index} of {len(array)}')
    array[index] = value


class SingleArray(list):
    """A SystemSingleArray: its elements are floats."""


class UInt16Array(list):
    """A SystemUInt16Array: its elements are integers from 0 to 65535."""


def array_bytes(array):
    """The bytes of a SystemByteArray, SystemSingleArray, SystemUInt16Array
    or SystemInt32Array."""
    if isinstance(array, bytearray):
        return bytes(array)
    if isinstance(array, SingleArray):
        return struct.pack(f'<{len(array)}f', *array)
    if isinstance(array, UInt16Array):
        return struct.pack(f'<{len(array)}H', *array)
    assert isinstance(array, list), f'unsupported Buffer array {array!r}'
    return struct.pack(f'<{len(array)}i', *array)


def store_bytes(array, data):
    """Replaces the elements of `array` with the little-endian `data`."""
    if isinstance(array, bytearray):
        array[:] = data
    elif isinstance(array, SingleArray):
        array[:] = struct.unpack(f'<{len(array)}f', data)
    elif isinstance(array, UInt16Array):
        array[:] = struct.unpack(f'<{len(array)}H', data)
    else:
        array[:] = struct.unpack(f'<{len(array)}i', data)


def block_copy(source, source_offset, destination, destination_offset,
               count):
    """System.Buffer.BlockCopy: `count` bytes, memmove semantics. It throws
    for a negative argument or a range outside either array."""
    source_bytes = array_bytes(source)
    target = bytearray(array_bytes(destination))
    if min(source_offset, destination_offset, count) < 0 or             source_offset + count > len(source_bytes) or             destination_offset + count > len(target):
        raise IndexError('Buffer.BlockCopy range is outside the arrays')
    target[destination_offset:destination_offset + count] =         source_bytes[source_offset:source_offset + count]
    store_bytes(destination, bytes(target))


def set_byte(array, index, value):
    """System.Buffer.SetByte: the byte `index` of the array, little-endian
    in an int[]. It throws for an index outside the array's bytes."""
    data = bytearray(array_bytes(array))
    if not 0 <= index < len(data):
        raise IndexError(f'Buffer.SetByte index {index} of {len(data)}')
    data[index] = checked_unsigned(value, 8)
    store_bytes(array, bytes(data))


def array_clear(array, index, length):
    """System.Array.Clear: `length` elements from `index` become zero, words
    of an int[], floats of a float[], 16-bit elements of a ushort[] and
    bytes of a byte[]. It throws for a negative argument or a range outside
    the array."""
    if min(index, length) < 0 or index + length > len(array):
        raise IndexError(f'Array.Clear({index}, {length}) of {len(array)}')
    array[index:index + length] = (
        bytearray(length) if isinstance(array, bytearray)
        else [0.0] * length if isinstance(array, SingleArray)
        else [0] * length)


def array_kind(array):
    if isinstance(array, bytearray):
        return 'SystemByte'
    if isinstance(array, SingleArray):
        return 'SystemSingle'
    if isinstance(array, UInt16Array):
        return 'SystemUInt16'
    assert isinstance(array, list), f'unsupported array {array!r}'
    return 'SystemInt32'


def array_copy(source, source_index, destination, destination_index,
               length):
    """The five-argument System.Array.Copy: `length` elements, which within
    one array behaves as memmove in both directions. It throws for a
    negative argument, a range outside either array, or arrays of different
    primitive element types."""
    if array_kind(source) != array_kind(destination):
        raise TypeError('Array.Copy between different element types')
    if min(source_index, destination_index, length) < 0 or             source_index + length > len(source) or             destination_index + length > len(destination):
        raise IndexError('Array.Copy range is outside the arrays')
    destination[destination_index:destination_index + length] =         source[source_index:source_index + length]


def byte_array(length):
    if length < 0:
        raise OverflowError(f'array length {length}')
    return bytearray(length)


def single_array(length):
    if length < 0:
        raise OverflowError(f'array length {length}')
    return SingleArray([0.0] * length)


def uint16_array(length):
    if length < 0:
        raise OverflowError(f'array length {length}')
    return UInt16Array([0] * length)


# The static externs by type and method name; each takes the argument values
# and returns the result.
STATIC_EXTERNS = {
    'SystemInt32': integer_operators(32),
    'SystemInt64': integer_operators(64),
    # Unsigned division, which the lowering of udiv i32 converts to.
    'SystemUInt32': {
        'op_Division': lambda a, b: a // b if b else divide(32)(a, b),
    },
    'SystemSingle': float_operators(single),
    'SystemDouble': float_operators(float),
    'SystemBoolean': {
        'op_LogicalAnd': lambda a, b: a and b,
        'op_LogicalOr': lambda a, b: a or b,
        'op_LogicalXor': lambda a, b: a != b,
        'op_UnaryNegation': lambda a: not a,
        'op_Equality': lambda a, b: a == b,
        'op_Inequality': lambda a, b: a != b,
    },
    # The constructor of an array the program creates itself, such as the
    # va stack.
    'SystemInt32Array': {
        'ctor': lambda length: [0] * length,
    },
    # The Host Byte heap.
    'SystemByteArray': {
        'ctor': byte_array,
    },
    # The Host Single heap.
    'SystemSingleArray': {
        'ctor': single_array,
    },
    # The Host UInt16 heap.
    'SystemUInt16Array': {
        'ctor': uint16_array,
    },
    'SystemBuffer': {
        'BlockCopy': block_copy,
        'SetByte': set_byte,
    },
    'SystemArray': {
        'Clear': array_clear,
        'Copy': array_copy,
    },
    'SystemBitConverter': {
        'Int32BitsToSingle': bits_to_single,
        'SingleToInt32Bits': single_to_bits,
        'Int64BitsToDouble': bits_to_double,
        'DoubleToInt64Bits': double_to_bits,
    },
}
# System.Convert overloads by argument and result type.
CONVERSIONS = {
    ('SystemInt64', 'SystemInt32'): lambda a: checked(a, 32),
    ('SystemInt32', 'SystemInt64'): lambda a: a,
    ('SystemInt32', 'SystemUInt32'): lambda a: checked_unsigned(a, 32),
    ('SystemInt64', 'SystemUInt32'): lambda a: checked_unsigned(a, 32),
    ('SystemUInt32', 'SystemInt64'): lambda a: a,
    ('SystemInt32', 'SystemSingle'): lambda a: single(float(a)),
    ('SystemUInt32', 'SystemSingle'): lambda a: single(float(a)),
    ('SystemSingle', 'SystemDouble'): float,
    ('SystemDouble', 'SystemSingle'): single,
    ('SystemByte', 'SystemInt32'): lambda a: a,
    ('SystemInt32', 'SystemByte'): lambda a: checked_unsigned(a, 8),
    ('SystemUInt16', 'SystemInt32'): lambda a: a,
    ('SystemInt32', 'SystemUInt16'): lambda a: checked_unsigned(a, 16),
}
# Instance externs; the instance is their first argument.
INSTANCE_EXTERNS = {
    ('SystemInt32Array', 'Get'): array_get,
    ('SystemInt32Array', 'Set'): array_set,
    ('SystemInt32Array', 'get_Length'): len,
    ('SystemByteArray', 'Get'): array_get,
    ('SystemByteArray', 'Set'): array_set,
    ('SystemSingleArray', 'Get'): array_get,
    ('SystemSingleArray', 'Set'): array_set,
    ('SystemUInt16Array', 'Get'): array_get,
    ('SystemUInt16Array', 'Set'): array_set,
}


# The array of a typed heap image by its element type.
TYPED_HEAP_ARRAYS = {
    'SystemByte': (1, byte_array),
    'SystemUInt16': (2, uint16_array),
    'SystemInt32': (4, lambda length: [0] * length),
    'SystemSingle': (4, single_array),
}


def typed_heap_images(artifact, manifest):
    """The (slot, element type, bytes) of every typed heap image of the
    manifest's program.typed_heap_initializers, as the binding sets them."""
    images = []
    for entry in manifest['program'].get('typed_heap_initializers', []):
        data = (artifact / entry['initializer']).read_bytes()
        size, _ = TYPED_HEAP_ARRAYS[entry['element_type']]
        assert len(data) == size * entry['length'], entry
        images.append((entry['slot'], entry['element_type'], data))
    return images


class Program:
    """The data and code sections of Udon assembly."""

    def __init__(self, text, raw_heap_slot=None, raw_heap=b'',
                 typed_heaps=()):
        """`raw_heap` initializes the SystemInt32Array `raw_heap_slot` (the
        manifest's raw heap initializer, raw-heap.bytes). Like the binding,
        the last word is padded with zero bytes. `typed_heaps` are the
        (slot, element type, bytes) of the typed heap images
        (typed_heap_images), each the little-endian elements of the whole
        array."""
        self.raw_heap_slot = raw_heap_slot
        raw_heap += bytes(-len(raw_heap) % 4)
        self.raw_heap = list(struct.unpack(f'<{len(raw_heap) // 4}i',
                                           raw_heap))
        self.typed_heaps = list(typed_heaps)
        self.data = {}
        self.code = []
        self.labels = {}
        section = None
        address = 0
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('.export'):
                continue
            if line in ('.data_start', '.code_start'):
                section = line
                continue
            if line in ('.data_end', '.code_end'):
                section = None
                continue
            if section == '.data_start':
                match = re.fullmatch(r'(\S+):\s*%(\S+),\s*(.+)', line)
                assert match, line
                self.data[match[1]] = parse_value(match[2], match[3].strip())
            elif section == '.code_start':
                if line.endswith(':'):
                    self.labels[line[:-1]] = address
                    continue
                opcode, _, operand = line.partition(',')
                opcode = opcode.strip()
                self.code.append((address, opcode, operand.strip()))
                address += SIZES[opcode]
        self.at = {address: index for index, (address, _, _) in
                   enumerate(self.code)}

    def initial_heap(self):
        """The heap variables with their initial values and a fresh raw
        heap."""
        heap = dict(self.data)
        if self.raw_heap_slot:
            heap[self.raw_heap_slot] = list(self.raw_heap)
        for slot, element_type, data in self.typed_heaps:
            size, create = TYPED_HEAP_ARRAYS[element_type]
            array = create(len(data) // size)
            store_bytes(array, data)
            heap[slot] = array
        return heap

    def run(self, event, heap, limit=100000):
        index = self.at[self.labels[event]]
        stack = []
        for _ in range(limit):
            _, opcode, operand = self.code[index]
            index += 1
            if opcode == 'PUSH':
                stack.append(operand)
            elif opcode == 'POP':
                stack.pop()
            elif opcode == 'NOP':
                pass
            elif opcode == 'COPY':
                target = stack.pop()
                heap[target] = heap[stack.pop()]
            elif opcode == 'JUMP':
                target = int(operand, 0)
                if target == RETURN:
                    return
                index = self.at[target]
            elif opcode == 'JUMP_INDIRECT':
                # The return of a function that is not inlined: a jump to
                # the address its caller stored in the return slot.
                target = heap[operand]
                if target == RETURN:
                    return
                index = self.at[target]
            elif opcode == 'JUMP_IF_FALSE':
                if not heap[stack.pop()]:
                    index = self.at[int(operand, 0)]
            elif opcode == 'EXTERN':
                self.extern(operand.strip('"'), stack, heap)
            else:
                raise AssertionError(f'unsupported instruction {opcode}')
        raise AssertionError(f'{event} did not return')

    @staticmethod
    def extern(signature, stack, heap):
        """Pops the argument variables (and the result variable, pushed
        last) of an extern and stores its result."""
        owner, _, rest = signature.partition('.')
        parts = rest[2:].split('__')
        assert rest.startswith('__') and len(parts) in (2, 3), signature
        method, result_type = parts[0], parts[-1]
        argument_types = parts[1].split('_') if len(parts) == 3 else []
        function = INSTANCE_EXTERNS.get((owner, method))
        instance = function is not None
        if not instance and owner == 'SystemConvert':
            function = CONVERSIONS.get((*argument_types, result_type))
        elif not instance:
            function = STATIC_EXTERNS.get(owner, {}).get(method)
        assert function, f'unsupported extern {signature}'
        result = stack.pop() if result_type != 'SystemVoid' else None
        count = len(argument_types) + instance
        names = [stack.pop() for _ in range(count)][::-1]
        value = function(*(heap[name] for name in names))
        if result is not None:
            heap[result] = value
