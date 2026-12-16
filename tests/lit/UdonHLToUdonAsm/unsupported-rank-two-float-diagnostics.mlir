// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-diagnostics %s

module {
      // expected-error@+1 {{unsupported scalar Udon argument type}}
      func.func @bad(%array: memref<2x2xf32>) attributes {vrc.export_id = 99 : i32} {
        return
      }
    }
