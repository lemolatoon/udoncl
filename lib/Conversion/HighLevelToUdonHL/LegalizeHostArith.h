#ifndef VRC_CONVERSION_HIGHLEVELTOUDONHL_LEGALIZEHOSTARITH_H
#define VRC_CONVERSION_HIGHLEVELTOUDONHL_LEGALIZEHOSTARITH_H

namespace mlir {
class ModuleOp;
} // namespace mlir

namespace vrc {
/// Rewrites the arith operations of recovered Host code that the Udon scalar
/// lowering has no extern sequence for into equivalent operations it lowers.
/// The rewrites only create operations the Udon scalar lowering supports, so
/// one walk suffices; they must run after the last canonicalization, which
/// would fold some of them back.
void legalizeHostArith(mlir::ModuleOp module);
} // namespace vrc

#endif // VRC_CONVERSION_HIGHLEVELTOUDONHL_LEGALIZEHOSTARITH_H
