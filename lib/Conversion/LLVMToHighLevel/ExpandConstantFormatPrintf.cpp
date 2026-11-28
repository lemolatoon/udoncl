// A printf-family call whose format is a constant string is expanded at
// compile time into calls of the UdonLibC output primitives
// (libraries/udonlibc/src/stdio/print.h), one per literal text run or
// conversion, so the common case needs neither the vfprintf engine nor the
// va stack. The format is read the way Picolibc's vfprintf reads it, and a
// call with anything outside the covered conversions keeps the generic path.

#include "VRC/Conversion/LLVMToHighLevel/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSwitch.h"
#include <cstdint>
#include <optional>
#include <string>

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_EXPANDCONSTANTFORMATPRINTFPASS
#include "VRC/Conversion/LLVMToHighLevel/Passes.h.inc"

namespace {

// The flags of print.h (UDONLIBC_PRINT_*).
enum : int32_t {
  kLeft = 0x01,
  kPlus = 0x02,
  kSpace = 0x04,
  kAlt = 0x08,
  kZero = 0x10,
  kSigned = 0x20,
  kUpper = 0x40,
  kBaseShift = 8,
};

enum class Family { Printf, Fprintf, Sprintf, Snprintf };

/// The family member a callee name is: the default variant or the integer
/// variant of UdonLibC::printf_int (__i_<name>).
std::optional<Family> familyOf(StringRef name) {
  name.consume_front("__i_");
  return llvm::StringSwitch<std::optional<Family>>(name)
      .Case("printf", Family::Printf)
      .Case("fprintf", Family::Fprintf)
      .Case("sprintf", Family::Sprintf)
      .Case("snprintf", Family::Snprintf)
      .Default(std::nullopt);
}

/// A width or a precision: absent, a literal or a `*` argument.
struct Field {
  enum Kind { None, Literal, Star } kind = None;
  int32_t value = 0;
};

/// One piece of a format: a literal text run or one conversion.
struct Piece {
  enum Kind { Text, Char, String, Int32, Int64 } kind = Text;
  std::string text;
  int32_t flags = 0;
  Field width, precision;
  // hh and h: the int argument is narrowed to 8 or 16 bits first.
  unsigned narrow = 0;
  // %p: the argument is a pointer.
  bool pointer = false;
};

bool isDigit(char c) { return c >= '0' && c <= '9'; }

/// Reads the digits at `at`; fails past INT32_MAX.
bool readNumber(StringRef format, size_t &at, int32_t &value) {
  int64_t number = 0;
  while (at < format.size() && isDigit(format[at])) {
    number = 10 * number + (format[at++] - '0');
    if (number > INT32_MAX)
      return false;
  }
  value = static_cast<int32_t>(number);
  return true;
}

/// Splits a format into pieces, following Picolibc's vfprintf: flags
/// (0 + space - # and the ignored '), then a width (digits or `*`), a
/// precision (`.` and digits or `*`), a length modifier (hh h l ll j z t) and
/// the conversion. Anything else, which Picolibc reads in its own way or
/// which needs the engine, fails: float conversions, positional arguments,
/// %n, length modifiers of %c %s %p, L, %% with flags, unknown and cut-off
/// conversions, and widths or precisions that mix digits and `*`.
std::optional<SmallVector<Piece>> parseFormat(StringRef format) {
  SmallVector<Piece> pieces;
  std::string text;
  auto flushText = [&] {
    if (text.empty())
      return;
    Piece piece;
    piece.text = std::move(text);
    pieces.push_back(std::move(piece));
    text.clear();
  };
  size_t at = 0;
  while (at < format.size()) {
    char c = format[at++];
    if (c != '%') {
      text += c;
      continue;
    }
    if (at < format.size() && format[at] == '%') {
      text += '%';
      ++at;
      continue;
    }
    flushText();
    Piece piece;
    int32_t flags = 0;
    for (; at < format.size(); ++at) {
      char flag = format[at];
      if (flag == '0')
        flags |= kZero;
      else if (flag == '+')
        flags |= kPlus;
      else if (flag == ' ')
        flags |= kSpace;
      else if (flag == '-')
        flags |= kLeft;
      else if (flag == '#')
        flags |= kAlt;
      else if (flag != '\'')
        break;
    }
    if (at < format.size() && format[at] == '*') {
      piece.width.kind = Field::Star;
      ++at;
    } else if (at < format.size() && isDigit(format[at])) {
      piece.width.kind = Field::Literal;
      if (!readNumber(format, at, piece.width.value))
        return std::nullopt;
    }
    if (at < format.size() && format[at] == '.') {
      ++at;
      if (at < format.size() && format[at] == '*') {
        piece.precision.kind = Field::Star;
        ++at;
      } else {
        piece.precision.kind = Field::Literal;
        if (!readNumber(format, at, piece.precision.value))
          return std::nullopt;
      }
    }
    // The length modifiers, as sizes on the SPIR Host: long and intmax_t
    // are 64-bit, size_t and ptrdiff_t 32-bit like int.
    StringRef rest = format.substr(at);
    unsigned bits = 32;
    unsigned narrow = 0;
    bool length = true;
    if (rest.starts_with("hh"))
      narrow = 8, at += 2;
    else if (rest.starts_with("h"))
      narrow = 16, at += 1;
    else if (rest.starts_with("ll"))
      bits = 64, at += 2;
    else if (rest.starts_with("l") || rest.starts_with("j"))
      bits = 64, at += 1;
    else if (rest.starts_with("z") || rest.starts_with("t"))
      at += 1;
    else
      length = false;
    if (at >= format.size())
      return std::nullopt;
    char conversion = format[at++];
    int32_t base = 0;
    switch (conversion) {
    case 'd':
    case 'i':
      flags |= kSigned;
      base = 10;
      break;
    case 'u':
      base = 10;
      break;
    case 'o':
      base = 8;
      break;
    case 'x':
      base = 16;
      break;
    case 'X':
      flags |= kUpper;
      base = 16;
      break;
    case 'p':
      // The unsigned alternate form in base 16 of the 32-bit address.
      if (length)
        return std::nullopt;
      flags |= kAlt;
      base = 16;
      piece.pointer = true;
      break;
    case 'c':
    case 's':
      if (length)
        return std::nullopt;
      piece.kind = conversion == 'c' ? Piece::Char : Piece::String;
      break;
    default:
      return std::nullopt;
    }
    if (base) {
      piece.kind = bits == 64 ? Piece::Int64 : Piece::Int32;
      piece.narrow = narrow;
      flags |= base << kBaseShift;
    }
    piece.flags = flags;
    pieces.push_back(std::move(piece));
  }
  flushText();
  return pieces;
}

/// The bytes of a constant global of i8s: a string, or the dense i8
/// elements that an all-zero array (the empty string) is imported as.
std::optional<std::string> globalBytes(LLVM::GlobalOp global) {
  Attribute value = global.getValueOrNull();
  if (auto string = dyn_cast_or_null<StringAttr>(value))
    return string.getValue().str();
  auto elements = dyn_cast_or_null<DenseIntElementsAttr>(value);
  if (!elements || !elements.getElementType().isInteger(8))
    return std::nullopt;
  std::string bytes;
  for (const APInt &element : elements)
    bytes += static_cast<char>(element.getZExtValue());
  return bytes;
}

/// The NUL-terminated bytes `value` points to when it is the address of a
/// constant string global, or at a constant offset into one.
std::optional<std::string> constantString(Value value, ModuleOp module) {
  int64_t offset = 0;
  Operation *definition = value.getDefiningOp();
  if (auto gep = dyn_cast_or_null<LLVM::GEPOp>(definition)) {
    SmallVector<int64_t> indices;
    for (auto index : gep.getIndices()) {
      auto attribute = dyn_cast<IntegerAttr>(index);
      if (!attribute)
        return std::nullopt;
      indices.push_back(attribute.getInt());
    }
    Type element = gep.getElemType();
    auto array = dyn_cast<LLVM::LLVMArrayType>(element);
    if (element.isInteger(8) && indices.size() == 1)
      offset = indices[0];
    else if (array && array.getElementType().isInteger(8) &&
             indices.size() == 2 && indices[0] == 0)
      offset = indices[1];
    else
      return std::nullopt;
    definition = gep.getBase().getDefiningOp();
  }
  auto address = dyn_cast_or_null<LLVM::AddressOfOp>(definition);
  if (!address)
    return std::nullopt;
  auto global =
      module.lookupSymbol<LLVM::GlobalOp>(address.getGlobalNameAttr());
  if (!global || !global.getConstant())
    return std::nullopt;
  std::optional<std::string> bytes = globalBytes(global);
  if (!bytes || offset < 0 || offset >= static_cast<int64_t>(bytes->size()))
    return std::nullopt;
  size_t end = bytes->find('\0', offset);
  if (end == std::string::npos)
    return std::nullopt;
  return bytes->substr(offset, end - offset);
}

/// The fd of `stream` when it is the result of __udonlibc_stream(fd) with a
/// constant fd (<stdio.h> spells stdout and stderr so).
std::optional<int64_t> streamNumber(Value stream) {
  auto call = stream.getDefiningOp<LLVM::CallOp>();
  if (!call || call.getCallee() != StringRef("__udonlibc_stream") ||
      call.getNumOperands() != 1)
    return std::nullopt;
  auto constant = call.getOperand(0).getDefiningOp<LLVM::ConstantOp>();
  if (!constant)
    return std::nullopt;
  auto value = dyn_cast<IntegerAttr>(constant.getValue());
  if (!value)
    return std::nullopt;
  return value.getInt();
}

struct ExpandConstantFormatPrintfPass
    : impl::ExpandConstantFormatPrintfPassBase<ExpandConstantFormatPrintfPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<LLVM::CallOp> calls;
    module.walk([&](LLVM::CallOp call) {
      std::optional<StringRef> callee = call.getCallee();
      if (callee && familyOf(*callee))
        calls.push_back(call);
    });
    if (calls.empty())
      return;
    texts.clear();
    MLIRContext *context = &getContext();
    pointer = LLVM::LLVMPointerType::get(context);
    i32 = IntegerType::get(context, 32);
    i64 = IntegerType::get(context, 64);
    // The operations that computed the formats of expanded calls, and the
    // callees of those calls.
    llvm::SetVector<Operation *> formats;
    llvm::SetVector<StringRef> callees;
    for (LLVM::CallOp call : calls) {
      StringRef callee = *call.getCallee();
      Value format;
      if (!expand(module, call, format))
        continue;
      callees.insert(callee);
      if (auto gep = format.getDefiningOp<LLVM::GEPOp>()) {
        formats.insert(gep);
        format = gep.getBase();
      }
      if (auto address = format.getDefiningOp<LLVM::AddressOfOp>())
        formats.insert(address);
    }
    // The format strings and the declarations of the expanded functions are
    // erased when nothing else uses them, a GEP before its base.
    llvm::DenseSet<Operation *> erased;
    llvm::SetVector<StringRef> globals;
    for (bool changed = true; changed;) {
      changed = false;
      for (Operation *format : formats) {
        if (erased.contains(format) || !format->use_empty())
          continue;
        if (auto address = dyn_cast<LLVM::AddressOfOp>(format))
          globals.insert(address.getGlobalName());
        erased.insert(format);
        format->erase();
        changed = true;
      }
    }
    for (StringRef name : globals) {
      auto global = module.lookupSymbol<LLVM::GlobalOp>(name);
      if (global &&
          (global.getLinkage() == LLVM::Linkage::Private ||
           global.getLinkage() == LLVM::Linkage::Internal) &&
          SymbolTable::symbolKnownUseEmpty(global, module))
        global.erase();
    }
    for (StringRef name : callees) {
      auto function = module.lookupSymbol<LLVM::LLVMFuncOp>(name);
      if (function && function.isExternal() &&
          SymbolTable::symbolKnownUseEmpty(function, module))
        function.erase();
    }
  }

private:
  Type pointer, i32, i64;
  // The constants of the literal runs, by their bytes.
  llvm::StringMap<LLVM::GlobalOp> texts;

  /// The callee of an in-scope call: an external variadic declaration with
  /// the C signature of its family.
  static bool isLibraryDeclaration(LLVM::LLVMFuncOp function, Family family) {
    if (!function || !function.isExternal() || !function.isVarArg())
      return false;
    LLVM::LLVMFunctionType type = function.getFunctionType();
    if (!type.getReturnType().isInteger(32))
      return false;
    ArrayRef<Type> parameters = type.getParams();
    auto isPointer = [](Type type) {
      auto pointerType = dyn_cast<LLVM::LLVMPointerType>(type);
      return pointerType && pointerType.getAddressSpace() == 0;
    };
    switch (family) {
    case Family::Printf:
      return parameters.size() == 1 && isPointer(parameters[0]);
    case Family::Fprintf:
    case Family::Sprintf:
      return parameters.size() == 2 && isPointer(parameters[0]) &&
             isPointer(parameters[1]);
    case Family::Snprintf:
      return parameters.size() == 3 && isPointer(parameters[0]) &&
             parameters[1].isInteger(32) && isPointer(parameters[2]);
    }
    return false;
  }

  /// The names and types of the primitives of a sink: (stream) or (s, n).
  struct Primitive {
    std::string name;
    LLVM::LLVMFunctionType type;
  };

  Primitive primitive(bool string, StringRef suffix,
                      ArrayRef<Type> parameters) const {
    SmallVector<Type> types;
    if (string)
      types.append({pointer, i32});
    else
      types.push_back(pointer);
    types.push_back(i32);
    types.append(parameters.begin(), parameters.end());
    std::string name =
        (string ? "__udonlibc_string_print_" : "__udonlibc_print_");
    name += suffix;
    return {name, LLVM::LLVMFunctionType::get(i32, types)};
  }

  Primitive primitiveOf(bool string, const Piece &piece) const {
    switch (piece.kind) {
    case Piece::Text:
      if (piece.text.size() == 1)
        return primitive(string, "char", {i32, i32, i32});
      return primitive(string, "text", {pointer, i32});
    case Piece::Char:
      return primitive(string, "char", {i32, i32, i32});
    case Piece::String:
      return primitive(string, "string", {pointer, i32, i32, i32});
    case Piece::Int32:
      return primitive(string, "int32", {i32, i32, i32, i32});
    case Piece::Int64:
      return primitive(string, "int64", {i64, i32, i32, i32});
    }
    llvm_unreachable("piece kind");
  }

  /// True when `name` is free or already a function of `type`.
  static bool available(ModuleOp module, StringRef name,
                        LLVM::LLVMFunctionType type) {
    Operation *symbol = module.lookupSymbol(name);
    if (!symbol)
      return true;
    auto function = dyn_cast<LLVM::LLVMFuncOp>(symbol);
    return function && function.getFunctionType() == type;
  }

  static LLVM::LLVMFuncOp declare(ModuleOp module, OpBuilder &builder,
                                  Location loc, StringRef name,
                                  LLVM::LLVMFunctionType type) {
    if (auto function = module.lookupSymbol<LLVM::LLVMFuncOp>(name))
      return function;
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToEnd(module.getBody());
    return LLVM::LLVMFuncOp::create(builder, loc, name, type);
  }

  Value constant(OpBuilder &builder, Location loc, int32_t value) const {
    return LLVM::ConstantOp::create(builder, loc, i32,
                                    builder.getI32IntegerAttr(value));
  }

  /// The private constant that holds a literal run.
  LLVM::GlobalOp textGlobal(ModuleOp module, OpBuilder &builder, Location loc,
                            StringRef text) {
    auto found = texts.find(text);
    if (found != texts.end())
      return found->second;
    std::string name = "__udonlibc_printf_text";
    for (unsigned suffix = 1; module.lookupSymbol(name); ++suffix)
      name = "__udonlibc_printf_text_" + std::to_string(suffix);
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(module.getBody());
    auto type = LLVM::LLVMArrayType::get(
        IntegerType::get(module.getContext(), 8), text.size());
    auto global = LLVM::GlobalOp::create(
        builder, loc, type, /*isConstant=*/true, LLVM::Linkage::Private, name,
        builder.getStringAttr(text), /*alignment=*/1);
    global.setUnnamedAddr(LLVM::UnnamedAddr::Global);
    texts[text] = global;
    return global;
  }

  /// Expands `call` when it is in the scope; `format` is set to the format
  /// operand of an expanded call.
  bool expand(ModuleOp module, LLVM::CallOp call, Value &format) {
    StringRef name = *call.getCallee();
    Family family = *familyOf(name);
    auto function = module.lookupSymbol<LLVM::LLVMFuncOp>(name);
    if (!isLibraryDeclaration(function, family) || !call.getVarCalleeType() ||
        call.getNumResults() != 1)
      return false;
    unsigned fixed = function.getFunctionType().getNumParams();
    if (call.getNumOperands() < fixed)
      return false;
    unsigned formatIndex = fixed - 1;
    format = call.getOperand(formatIndex);
    std::optional<std::string> bytes = constantString(format, module);
    if (!bytes)
      return false;
    std::optional<SmallVector<Piece>> pieces = parseFormat(*bytes);
    if (!pieces)
      return false;
    bool string = family == Family::Sprintf || family == Family::Snprintf;
    if (family == Family::Fprintf) {
      std::optional<int64_t> fd = streamNumber(call.getOperand(0));
      if (!fd || (*fd != 1 && *fd != 2))
        return false;
    }

    // Each conversion takes its `*` width, its `*` precision and its value
    // from the variadic arguments, in that order, with the type of the
    // promoted C argument.
    ValueRange arguments = call.getOperands().drop_front(fixed);
    size_t next = 0;
    auto take = [&](Type type) -> Value {
      if (next >= arguments.size() || arguments[next].getType() != type)
        return {};
      return arguments[next++];
    };
    struct Bound {
      Value width, precision, value;
    };
    SmallVector<Bound> bound;
    for (const Piece &piece : *pieces) {
      Bound values;
      if (piece.kind != Piece::Text) {
        if (piece.width.kind == Field::Star && !(values.width = take(i32)))
          return false;
        if (piece.precision.kind == Field::Star &&
            !(values.precision = take(i32)))
          return false;
        Type type = piece.kind == Piece::String || piece.pointer ? pointer
                    : piece.kind == Piece::Int64                 ? i64
                                                                 : i32;
        if (!(values.value = take(type)))
          return false;
      }
      bound.push_back(values);
    }

    // Every function the expansion calls is declared with its type, unless
    // the name is taken by another symbol.
    SmallVector<Primitive> needed;
    for (const Piece &piece : *pieces)
      needed.push_back(primitiveOf(string, piece));
    auto streamType = LLVM::LLVMFunctionType::get(pointer, {i32});
    auto endType = LLVM::LLVMFunctionType::get(i32, {pointer, i32, i32});
    if (family == Family::Printf &&
        !available(module, "__udonlibc_stream", streamType))
      return false;
    if (string && !available(module, "__udonlibc_string_print_end", endType))
      return false;
    for (const Primitive &primitive : needed)
      if (!available(module, primitive.name, primitive.type))
        return false;

    OpBuilder builder(call);
    Location loc = call.getLoc();
    SmallVector<Value> sink;
    switch (family) {
    case Family::Printf: {
      LLVM::LLVMFuncOp stream =
          declare(module, builder, loc, "__udonlibc_stream", streamType);
      Value one = constant(builder, loc, 1);
      sink.push_back(
          LLVM::CallOp::create(builder, loc, stream, one).getResult());
      break;
    }
    case Family::Fprintf:
      sink.push_back(call.getOperand(0));
      break;
    case Family::Sprintf:
      sink.push_back(call.getOperand(0));
      // SIZE_MAX, as vsprintf passes it.
      sink.push_back(constant(builder, loc, -1));
      break;
    case Family::Snprintf:
      sink.push_back(call.getOperand(0));
      sink.push_back(call.getOperand(1));
      break;
    }
    Value count = constant(builder, loc, 0);
    for (auto [piece, values, primitive] :
         llvm::zip_equal(*pieces, bound, needed)) {
      SmallVector<Value> operands(sink.begin(), sink.end());
      operands.push_back(count);
      auto field = [&](const Field &f, Value star, int32_t absent) {
        if (f.kind == Field::Star)
          return star;
        return constant(builder, loc,
                        f.kind == Field::Literal ? f.value : absent);
      };
      switch (piece.kind) {
      case Piece::Text:
        if (piece.text.size() == 1) {
          operands.push_back(constant(
              builder, loc, static_cast<unsigned char>(piece.text[0])));
          operands.push_back(constant(builder, loc, 0));
          operands.push_back(constant(builder, loc, 0));
        } else {
          LLVM::GlobalOp global = textGlobal(module, builder, loc, piece.text);
          operands.push_back(LLVM::AddressOfOp::create(builder, loc, global));
          operands.push_back(
              constant(builder, loc, static_cast<int32_t>(piece.text.size())));
        }
        break;
      case Piece::Char:
        operands.push_back(values.value);
        operands.push_back(field(piece.width, values.width, 0));
        operands.push_back(constant(builder, loc, piece.flags));
        break;
      case Piece::String:
      case Piece::Int32:
      case Piece::Int64: {
        Value value = values.value;
        if (piece.pointer) {
          value = LLVM::PtrToIntOp::create(builder, loc, i32, value);
        } else if (piece.narrow) {
          Type narrow = builder.getIntegerType(piece.narrow);
          value = LLVM::TruncOp::create(builder, loc, narrow, value);
          if (piece.flags & kSigned)
            value = LLVM::SExtOp::create(builder, loc, i32, value);
          else
            value = LLVM::ZExtOp::create(builder, loc, i32, value);
        }
        operands.push_back(value);
        operands.push_back(field(piece.width, values.width, 0));
        operands.push_back(field(piece.precision, values.precision, -1));
        operands.push_back(constant(builder, loc, piece.flags));
        break;
      }
      }
      LLVM::LLVMFuncOp callee =
          declare(module, builder, loc, primitive.name, primitive.type);
      count = LLVM::CallOp::create(builder, loc, callee, operands).getResult();
    }
    if (string) {
      LLVM::LLVMFuncOp end =
          declare(module, builder, loc, "__udonlibc_string_print_end", endType);
      count = LLVM::CallOp::create(builder, loc, end,
                                   ValueRange{sink[0], sink[1], count})
                  .getResult();
    }
    call.getResult().replaceAllUsesWith(count);
    call.erase();
    return true;
  }
};

} // namespace
} // namespace vrc
