import importlib.util
import random
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles

from golden import clamp_int8, ew_mul_golden, rsh_val, s16, silu_golden

QUANT_GOLDEN = Path(__file__).resolve().parents[2] / "tinytapeout_MXFP4_Quantizer" / "test" / "golden.py"
TC_GOLDEN = Path(__file__).resolve().parents[2] / "tinytapeout_4x4_systolic_array" / "test" / "golden.py"


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OP_RELU = 0
OP_LEAKY_RELU = 1
OP_SILU = 2
OP_MAXPOOL = 3
OP_AVGPOOL = 4
OP_EW_ADD = 5
OP_EW_MUL = 6
OP_OZAKI_ACC = 7


def set_ui(dut, sfu_op=0, shift_cfg=0, bus_dir=0, bus_strobe=0, sfu_start=0):
    dut.ui_in.value = (
        (sfu_op & 0x7)
        | ((shift_cfg & 0x3) << 3)
        | ((bus_dir & 1) << 5)
        | ((bus_strobe & 1) << 6)
        | ((sfu_start & 1) << 7)
    )


async def reset_dut(dut):
    dut.ena.value = 1
    dut.uio_in.value = 0
    set_ui(dut)
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 5)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 2)


async def write_ops(dut, op_a, op_b=None, sfu_op=0, shift_cfg=0):
    vals = [op_a & 0xFF, (op_a >> 8) & 0xFF]
    if op_b is not None:
        vals.extend([op_b & 0xFF, (op_b >> 8) & 0xFF])
    for b in vals:
        dut.uio_in.value = b
        set_ui(dut, sfu_op=sfu_op, shift_cfg=shift_cfg, bus_dir=0, bus_strobe=0)
        await ClockCycles(dut.clk, 1)
        set_ui(dut, sfu_op=sfu_op, shift_cfg=shift_cfg, bus_dir=0, bus_strobe=1)
        await ClockCycles(dut.clk, 1)


async def pulse_start(dut, sfu_op=0, shift_cfg=0, wait_cycles=2):
    set_ui(dut, sfu_op=sfu_op, shift_cfg=shift_cfg, sfu_start=1)
    await ClockCycles(dut.clk, 1)
    set_ui(dut, sfu_op=sfu_op, shift_cfg=shift_cfg, sfu_start=0)
    await ClockCycles(dut.clk, wait_cycles)


async def read_int8(dut, sfu_op=0, shift_cfg=0):
    set_ui(dut, sfu_op=sfu_op, shift_cfg=shift_cfg, bus_dir=1, bus_strobe=0)
    await ClockCycles(dut.clk, 1)
    v = int(dut.uio_out.value)
    set_ui(dut, sfu_op=sfu_op, shift_cfg=shift_cfg, bus_dir=0, bus_strobe=0)
    await ClockCycles(dut.clk, 1)
    return v - 256 if v >= 128 else v


async def read_acc24(dut):
    raw = []
    for _ in range(3):
        set_ui(dut, sfu_op=OP_OZAKI_ACC, bus_dir=1, bus_strobe=0)
        await ClockCycles(dut.clk, 1)
        raw.append(int(dut.uio_out.value))
        set_ui(dut, sfu_op=OP_OZAKI_ACC, bus_dir=1, bus_strobe=1)
        await ClockCycles(dut.clk, 2)
    set_ui(dut, sfu_op=OP_OZAKI_ACC, bus_dir=0, bus_strobe=0)
    await ClockCycles(dut.clk, 1)
    u24 = raw[0] | (raw[1] << 8) | (raw[2] << 16)
    return u24 - (1 << 24) if u24 >= (1 << 23) else u24


@cocotb.test()
async def test_sfu_all_ai_ops(dut):
    cocotb.start_soon(Clock(dut.clk, 40, unit="ns").start())
    await reset_dut(dut)

    await write_ops(dut, -320, sfu_op=OP_RELU, shift_cfg=0)
    await pulse_start(dut, sfu_op=OP_RELU, shift_cfg=0)
    assert await read_int8(dut, OP_RELU, 0) == 0

    await write_ops(dut, 1600, sfu_op=OP_RELU, shift_cfg=0)
    await pulse_start(dut, sfu_op=OP_RELU, shift_cfg=0)
    assert await read_int8(dut, OP_RELU, 0) == 100

    await write_ops(dut, -1280, sfu_op=OP_LEAKY_RELU, shift_cfg=0)
    await pulse_start(dut, sfu_op=OP_LEAKY_RELU, shift_cfg=0)
    assert await read_int8(dut, OP_LEAKY_RELU, 0) == -10

    await write_ops(dut, 1024, sfu_op=OP_SILU, shift_cfg=0)
    await pulse_start(dut, sfu_op=OP_SILU, shift_cfg=0, wait_cycles=12)
    assert ((int(dut.uo_out.value) >> 5) & 1) == 1
    assert await read_int8(dut, OP_SILU, 0) == silu_golden(1024, 0)[0]

    await write_ops(dut, 300, 500, sfu_op=OP_EW_ADD, shift_cfg=0)
    await pulse_start(dut, sfu_op=OP_EW_ADD, shift_cfg=0)
    assert await read_int8(dut, OP_EW_ADD, 0) == clamp_int8((300 + 500) >> rsh_val(0))[0]

    await write_ops(dut, -40, 60, sfu_op=OP_EW_MUL, shift_cfg=0)
    await pulse_start(dut, sfu_op=OP_EW_MUL, shift_cfg=0, wait_cycles=20)
    assert await read_int8(dut, OP_EW_MUL, 0) == ew_mul_golden(-40, 60, 0)[0]

    await pulse_start(dut, sfu_op=OP_OZAKI_ACC, shift_cfg=3)
    for idx, val in enumerate([160, 480, 320, 400]):
        await write_ops(dut, val, sfu_op=OP_MAXPOOL, shift_cfg=0)
        await pulse_start(dut, sfu_op=OP_MAXPOOL, shift_cfg=0)
    assert (int(dut.uo_out.value) & 0xF) == 1
    assert await read_int8(dut, OP_MAXPOOL, 0) == (480 >> 4)

    await pulse_start(dut, sfu_op=OP_OZAKI_ACC, shift_cfg=3)
    for val in [100, 200, 300, 400]:
        await write_ops(dut, val, sfu_op=OP_AVGPOOL, shift_cfg=0)
        await pulse_start(dut, sfu_op=OP_AVGPOOL, shift_cfg=0)
    assert await read_int8(dut, OP_AVGPOOL, 0) == (1000 >> 4)


@cocotb.test()
async def test_sfu_ozaki_exact_e2e(dut):
    cocotb.start_soon(Clock(dut.clk, 40, unit="ns").start())
    await reset_dut(dut)

    if QUANT_GOLDEN.exists() and TC_GOLDEN.exists():
        q_mod = load_mod("q_gold", QUANT_GOLDEN)
        tc_mod = load_mod("tc_gold", TC_GOLDEN)

        rng = random.Random(2026)
        a_int8 = [[rng.randint(-128, 127) for _ in range(4)] for _ in range(4)]
        w_int8 = [rng.randint(-128, 127) for _ in range(16)]

        a_hi = [q_mod.quantize_block(v, cfg_fmt=0, cfg_ozaki=1)[5] for v in a_int8]
        a_lo = [q_mod.quantize_block(v, cfg_fmt=1, cfg_ozaki=1)[5] for v in a_int8]
        w_hi = q_mod.quantize_block(w_int8, cfg_fmt=0, cfg_ozaki=1)[5]
        w_lo = q_mod.quantize_block(w_int8, cfg_fmt=1, cfg_ozaki=1)[5]

        p_hh, _ = tc_mod.gemm_4x4(w_hi, a_hi, 0, fmt_mode=1, scale_en=0)
        p_hl, _ = tc_mod.gemm_4x4(w_hi, a_lo, 0, fmt_mode=3, scale_en=0)
        p_lh, _ = tc_mod.gemm_4x4(w_lo, a_hi, 0, fmt_mode=4, scale_en=0)
        p_ll, _ = tc_mod.gemm_4x4(w_lo, a_lo, 0, fmt_mode=2, scale_en=0)

        for r in range(4):
            await pulse_start(dut, sfu_op=OP_OZAKI_ACC, shift_cfg=3)
            for val, sh_cfg in ((p_hh[r], 2), (p_hl[r], 1), (p_lh[r], 1), (p_ll[r], 0)):
                await write_ops(dut, val, sfu_op=OP_OZAKI_ACC, shift_cfg=sh_cfg)
                await pulse_start(dut, sfu_op=OP_OZAKI_ACC, shift_cfg=sh_cfg)
            got = await read_acc24(dut)
            exact = sum(w_int8[r * 4 + c] * a_int8[v][c] for v in range(4) for c in range(4))
            assert got == exact
