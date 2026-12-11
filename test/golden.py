def s16(x: int) -> int:
    x &= 0xFFFF
    return x - 65536 if x >= 32768 else x


def clamp_int8(x: int) -> tuple[int, int]:
    if x > 127:
        return 127, 1
    if x < -128:
        return -128, 1
    return x, 0


def rsh_val(shift_cfg: int) -> int:
    return (4, 6, 8, 10)[shift_cfg & 0x3]


def silu_golden(op_a: int, shift_cfg: int) -> tuple[int, int]:
    a = s16(op_a)
    sig = max(0, min(255, 128 + (a >> 3)))
    prod = a * sig
    return clamp_int8(prod >> (8 + rsh_val(shift_cfg)))


def ew_mul_golden(op_a: int, op_b: int, shift_cfg: int) -> tuple[int, int]:
    prod = s16(op_a) * s16(op_b)
    return clamp_int8(prod >> rsh_val(shift_cfg))
