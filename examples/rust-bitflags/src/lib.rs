#![no_std]

use bitflags::bitflags;

bitflags! {
    struct Mode: u32 {
        const READ = 1;
        const WRITE = 2;
        const EXECUTE = 4;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn toggle_mode(mode: i32) -> i32 {
    let mut flags = Mode::from_bits_truncate(mode as u32);
    flags.toggle(Mode::WRITE);
    flags.bits() as i32
}
