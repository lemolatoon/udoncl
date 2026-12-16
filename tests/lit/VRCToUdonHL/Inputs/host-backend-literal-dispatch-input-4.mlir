module {
  func.func @untouched() attributes {vrc.async_spill_slots = "sentinel"} {
    return
  }
}
