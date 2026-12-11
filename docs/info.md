## How it works

`tt_um_vector_sfu` is an 8-opcode programmable vector Special Function Unit (SFU) and 24-bit Ozaki limb recombiner for GF180MCU (`1x1` tile) at 25 MHz:

- `000` (`RELU`), `001` (`LEAKY_RELU`), `010` (`SILU`, 8-cycle iterative PWL sigmoid × `op_a`), `011` (`MAXPOOL/ARGMAX`), `100` (`AVGPOOL`), `101` (`EW_ADD`), `110` (`EW_MUL`, 16-cycle iterative shift-add), `111` (`OZAKI_ACC`, 24-bit signed accumulator with `<<0`, `<<4`, `<<8`, or clear).

## How to test

1. Drive 10–25 MHz on `clk` and reset with `rst_n`.
2. Write `op_a[15:0]` (2 bytes LE) and optional `op_b[15:0]` (2 bytes LE) on `uio[7:0]` with `bus_dir = 0` and `bus_strobe` pulses.
3. Pulse `sfu_start` (`ui_in[7]`), wait for `sfu_valid` (`uo_out[5]`), and read `y_int8` (1 byte) or `acc24[23:0]` (3 bytes LE) with `bus_dir = 1`.

## External hardware

None — controlled directly by the stock Tiny Tapeout demo board RP2040/RP2350 over USB.
