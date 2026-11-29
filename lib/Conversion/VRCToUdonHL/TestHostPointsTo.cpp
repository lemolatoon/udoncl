// Print the points-to analysis of Host memory, for lit tests of
// VRC/Analysis/HostPointsTo.h.
#include "VRC/Analysis/HostPointsTo.h"
#include "VRC/Conversion/Passes.h"
#include "VRC/Dialect/UdonHL/UdonHLDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <string>

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_TESTHOSTPOINTSTOPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
namespace host = ::vrc::udonhl;

struct TestHostPointsToPass
    : impl::TestHostPointsToPassBase<TestHostPointsToPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    HostPointsTo analysis(module);
    analysis.run();

    // A global is named by its symbol, an alloca by its function and its
    // position among the function's allocas.
    llvm::DenseMap<Operation *, std::string> names;
    for (func::FuncOp function : module.getOps<func::FuncOp>()) {
      unsigned allocas = 0;
      function.walk([&](host::AllocaOp alloca) {
        names[alloca] =
            ("@" + function.getSymName() + ".alloca#" + llvm::Twine(allocas++))
                .str();
      });
    }
    auto nameOf = [&](const HostMemoryObject &object) -> std::string {
      if (host::GlobalOp global = object.global)
        return ("@" + global.getSymName()).str();
      auto found = names.find(object.definition);
      return found == names.end() ? "<object>" : found->second;
    };

    llvm::raw_ostream &os = llvm::outs();
    auto printSet = [&](const HostPointsToSet &set) {
      if (set.unknown) {
        os << "unknown";
        return;
      }
      llvm::interleaveComma(set.targets, os, [&](const auto &target) {
        os << "(" << (target.first ? nameOf(*target.first) : "int") << ", ";
        target.second.print(os);
        os << ")";
      });
    };

    for (func::FuncOp function : module.getOps<func::FuncOp>()) {
      if (function.isExternal())
        continue;
      os << "host-points-to function @" << function.getSymName() << "\n";
      unsigned ordinal = 0;
      function.walk([&](Operation *operation) {
        Value pointer;
        Type type;
        StringRef kind;
        if (auto load = dyn_cast<host::LoadOp>(operation)) {
          kind = "load";
          pointer = load.getPointer();
          type = load.getResult().getType();
        } else if (auto store = dyn_cast<host::StoreOp>(operation)) {
          kind = "store";
          pointer = store.getPointer();
          type = store.getValue().getType();
        } else if (auto fill = dyn_cast<host::MemsetOp>(operation)) {
          kind = "memset";
          pointer = fill.getDestination();
        } else if (isa<host::MemcpyOp>(operation)) {
          kind = "memcpy";
          pointer = operation->getOperand(0);
        } else if (isa<host::MemmoveOp>(operation)) {
          kind = "memmove";
          pointer = operation->getOperand(0);
        } else {
          return;
        }
        os << "  " << kind << "#" << ordinal++;
        if (type)
          os << " " << type;
        os << ": ";
        printSet(analysis.pointsTo(pointer));
        if (isa<host::MemcpyOp, host::MemmoveOp>(operation)) {
          os << " from ";
          printSet(analysis.pointsTo(operation->getOperand(1)));
        }
        os << "\n";
      });
    }

    os << "host-points-to objects\n";
    for (const auto &object : analysis.objects()) {
      os << "  " << nameOf(*object);
      if (object->bytes)
        os << " bytes=" << *object->bytes;
      if (object->exposed)
        os << " exposed";
      if (object->clobbered)
        os << " clobbered";
      os << " stores=[";
      llvm::interleaveComma(object->stores, os,
                            [&](const HostStoreRecord &store) {
                              os << "(";
                              store.offset.print(os);
                              os << ", " << store.width << ")";
                            });
      os << "] accesses=[";
      llvm::interleaveComma(
          object->accesses, os, [&](const HostAccessRecord &access) {
            StringRef copy =
                isa<host::MemmoveOp>(access.operation) ? "memmove" : "memcpy";
            os << "(";
            switch (access.kind) {
            case HostAccessKind::Load:
              os << "load " << access.type;
              break;
            case HostAccessKind::Store:
              os << "store " << access.type;
              break;
            case HostAccessKind::Fill:
              os << "memset";
              break;
            case HostAccessKind::CopyTo:
              os << copy << "-to";
              break;
            case HostAccessKind::CopyFrom:
              os << copy << "-from";
              break;
            }
            os << ", ";
            access.offset.print(os);
            os << ", ";
            if (access.width)
              os << access.width;
            else
              os << "?";
            os << ")";
          });
      os << "] uses=[";
      llvm::interleaveComma(object->otherUses, os,
                            [&](const HostAddressUse &use) {
                              os << stringifyHostAddressUseReason(use.reason);
                            });
      os << "]\n";
    }

    auto printObjects = [&](bool (*selected)(const HostMemoryObject &)) {
      os << "[";
      bool first = true;
      for (const auto &object : analysis.objects())
        if (selected(*object)) {
          os << (first ? "" : ", ") << nameOf(*object);
          first = false;
        }
      os << "]";
    };
    os << "host-points-to unknown-store="
       << (analysis.hasUnknownStore() ? "true" : "false") << " exposed=";
    printObjects([](const HostMemoryObject &object) { return object.exposed; });
    os << " clobbered=";
    printObjects(
        [](const HostMemoryObject &object) { return object.clobbered; });
    os << "\n";
    markAllAnalysesPreserved();
  }
};

} // namespace
} // namespace vrc
