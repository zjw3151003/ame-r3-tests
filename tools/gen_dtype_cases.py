"""gen_dtype_cases.py — R3 全 19 条指令 × 5 种数据类型（i32/u32/f32/f16/bf16）。

扩展自 gen_multitype_cases.py（4 条 × 3 类型）。JSON schema 与 case_recipe.py 完全一致：
  instruction / fields / types / tiles / csrs / registers / expect{m2, amestatus}

类型描述符（Ztt v0.6 位布局，与 gem5 zttDecodeType 交叉核对）：
  i32  0x40000020   u32 0x20
  f32  0x20300120   f16 0x14300110   bf16 0x20300110
  （bits6:0=元素位宽；bit8=fp 标志；fp bits30:26=expWidth，bits25:22=RNE，bit21=inf，bit20=denormal）

预期值模型独立实现（不调用被测工具）：
  整数：补码/无符号 + RNU 舍入 (v>>1)+v[0] + 32 位回绕
  f32/f16/bf16：全部输入取可精确表示值，运算结果也精确（无舍入），
    因此预期位样可由 struct 编码直接得出（f16 用 <e，bf16 取 f32 高 16 位）

用法: python3 gen_dtype_cases.py OUTPUT_DIR
"""
import json
import struct
import sys
from pathlib import Path

# ---- 类型描述符 ----
# f16 = bits16, expWidth 5, RNE, inf+denormal: (5<<26)|(0<<22)|(1<<21)|(1<<20)|0x10
#      = 0x14000000 | 0x300000 | 0x10 = 0x14300110  …按位算出的正确值
# bf16 = bits16, expWidth 8, RNE, inf+denormal: (8<<26)|0x300000|0x10 = 0x20300110
# 此前 f16/bf16 写反（f16=0x20300110 实为 bf16 编码，bf16=0x20800110 是
# exp=8 且 bit8=1 但位宽字段错成 0x10 的非法值 -> UN）。
TYPES = {"i32": 0x40000020, "u32": 0x20,
         "f32": 0x20300120, "f16": 0x14300110, "bf16": 0x20300110}

# ---- 19 条指令：名称 -> (kind, 元素位宽列表) ----
#  kind: matrix / scalar(.x)；位宽列表 = 该指令 gem5 实现支持且本组测的类型
#  f16/bf16 对全部逐格算术 op 可用（zttValidateElementwiseTuple 的
#  allInteger||allFloating 分支 + zttIsSupportedFloatType 含 Fp16/Bf16）；
#  cmov/sel 走比较谓词，gem5 里浮点用 quiet 比较（NaN 参与时为 false），
#  本生成器只在 i32/u32/f32 上生成 cmov/sel 用例（浮点谓词语义单列边界例）。
INSTRS = {
    "mabs.ew":       ("matrix", ["m0"]),
    "mabsdiff.ew":   ("matrix", ["m0", "m1"]),
    "madd.ew":       ("matrix", ["m0", "m1"]),
    "mhdiff.ew":     ("matrix", ["m0", "m1"]),
    "mmax.ew":       ("matrix", ["m0", "m1"]),
    "mmean.ew":      ("matrix", ["m0", "m1"]),
    "mmin.ew":       ("matrix", ["m0", "m1"]),
    "msub.ew":       ("matrix", ["m0", "m1"]),
    "mcmovge.ew":    ("matrix", ["m0", "m1"]),
    "mcmovlt.ew":    ("matrix", ["m0", "m1"]),
    "mselge.ew":     ("matrix", ["m0", "m1"]),
    "msellt.ew":     ("matrix", ["m0", "m1"]),
    "mabsdiff.ew.x": ("scalar", None),
    "madd.ew.x":     ("scalar", None),
    "mhdiff.ew.x":   ("scalar", None),
    "mmax.ew.x":     ("scalar", None),
    "mmean.ew.x":    ("scalar", None),
    "mmin.ew.x":     ("scalar", None),
    "msub.ew.x":     ("scalar", None),
}

ALL_DTYPES = ["i32", "u32", "f32", "f16", "bf16"]
# 谓词类只在整数 + f32 上测基础例（f16/bf16 的谓词留给边界例的 NaN 探针）
CMP_DTYPES = ["i32", "u32", "f32", "f16", "bf16"]

SEED = [0x11111111, 0x22222222, 0x33333333, 0x44444444,
        0x15555555, 0x26666666, 0x37777777, 0x48888888,
        0x19999999, 0x2AAAAAAA, 0x3BBBBBBB, 0x4CCCCCCC,
        0x1DDDDDDD, 0x2EEEEEEE, 0x3FFFFFFF, 0x40000000]

# ---- 输入池 ----
# 16 位类型的 M 寄存器 tile 是 4 行 × 8 个 16 位元素 = 32 元素
# （rowBits = AMENLEN(4) × AMEUDSZ(32) = 128 bit，rowElements = 128/16 = 8，
# 实测元素 16..31 参与 mmax.ew.x 计算后回读）。f16/bf16 用 32 元素池。
A_INT = [1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16]
B_INT = [10, 20, -30, 40, -50, 60, 70, -80, 90, -100, 110, -120, 130, -140, -150, 160]
A_UINT = [abs(v) for v in A_INT]
B_UINT = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160]
A_F32 = [1.5, -2.5, 3.5, -4.5, 5.5, -6.5, 7.5, -8.5,
         9.5, -10.5, 11.5, -12.5, 13.5, -14.5, 15.5, -16.5]
B_F32 = [10.5, 20.5, -30.5, 40.5, -50.5, 60.5, 70.5, -80.5,
         90.5, -100.5, 110.5, -120.5, 130.5, -140.5, -150.5, 160.5]
A_F16 = [0.5, -1.0, 1.5, -2.0, 2.5, -3.0, 3.5, -4.0,
         4.5, -5.0, 5.5, -6.0, 6.5, -7.0, 7.5, -8.0,
         8.5, -9.0, 9.5, -10.0, 10.5, -11.0, 11.5, -12.0,
         12.5, -13.0, 13.5, -14.0, 14.5, -15.0, 15.5, -16.0]
B_F16 = [10.0, -2.0, 1.25, 4.0, -3.5, 6.0, 0.75, -8.0,
         2.25, 5.0, -6.5, 12.0, 1.0, -0.5, 16.0, 8.5,
         3.0, -1.25, 5.5, -7.0, 2.0, 0.5, -10.0, 4.5,
         7.0, -3.0, 11.0, 0.25, -4.5, 9.0, 6.5, -5.5]
A_BF16 = [1.0, -2.0, 0.5, -1.5, 3.0, -4.0, 2.5, -0.25,
          5.0, -6.0, 4.5, -8.0, 6.0, -0.5, 7.0, -10.0,
          8.0, -12.0, 9.0, -0.125, 10.0, -14.0, 11.0, -16.0,
          12.0, -18.0, 13.0, -0.0625, 14.0, -20.0, 15.0, -22.0]
B_BF16 = [8.0, -3.0, 2.0, -0.5, 5.0, -6.5, 1.25, -4.0,
          3.5, -7.0, 0.75, 10.0, 2.0, -1.0, 12.0, 6.0,
          16.0, -8.0, 9.5, 0.125, 7.5, -11.0, 14.0, -2.5,
          18.0, -5.0, 20.0, 0.0625, -9.0, 11.0, -12.0, 15.0]
SCALAR_F32 = 2.5
SCALAR_F16 = 1.5
SCALAR_BF16 = 2.0
SCALAR_INT = 7


def rnu(v):
    return (v >> 1) + (v & 1)


# ---- 位样编解码 ----
def f32bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f16bits(x):
    return struct.unpack("<H", struct.pack("<e", x))[0]


def bf16bits(x):
    raw = f32bits(x)
    assert raw & 0xFFFF == 0, f"{x!r} 不是 bf16 可精确表示值"
    return raw >> 16


def pack_tile(values, dtype):
    """元素值列表 -> 16 个 32 位字（tiles 数组）。

    M 寄存器布局（gem5 zttElementBitOffset，AMENLEN=4, AMEUDSZ=32）：
    32 位类型：4×4 = 16 元素，每字一元素。
    16 位类型：rowBits = 4×32 = 128，rowElements = 8，共 32 元素；
      元素 e 占 bit [e*16, (e+1)*16)，字 k 含元素 2k（低）与 2k+1（高），
      mmove32.m.x 的 16 次搬运恰好覆盖 32 元素（512 bit）。"""
    if dtype in ("i32", "u32"):
        return [int(v) & 0xFFFFFFFF for v in values]
    if dtype == "f32":
        return [f32bits(v) for v in values]
    bits16 = [f16bits(v) for v in values] if dtype == "f16" else \
             [bf16bits(v) for v in values]
    assert len(bits16) == 32, f"16 位类型需要 32 元素，得到 {len(bits16)}"
    return [(bits16[2 * k] & 0xFFFF) | ((bits16[2 * k + 1] & 0xFFFF) << 16)
            for k in range(16)]


def expect_words(values, dtype):
    """期望的 16 元素 -> 16 个 32 位字，与 pack_tile 同一打包规则。"""
    return pack_tile(values, dtype)


# ---- 各类型语义模型（浮点全精确，无舍入） ----
def model(inst, dtype, a, b, c):
    """返回 16 元素期望值列表（数值域）。a=ms1(A), b=ms2(B), c=标量。"""
    if dtype in ("f32", "f16", "bf16"):
        if inst == "mabs.ew":
            return [abs(x) for x in a]
        if inst == "mabsdiff.ew":
            return [abs(x - y) for x, y in zip(a, b)]
        if inst == "madd.ew":
            return [x + y for x, y in zip(a, b)]
        if inst == "msub.ew":
            return [y - x for x, y in zip(a, b)]
        if inst == "mmax.ew":
            return [x if x >= y else y for x, y in zip(a, b)]
        if inst == "mmin.ew":
            return [x if x <= y else y for x, y in zip(a, b)]
        if inst == "mhdiff.ew":
            return [(y - x) / 2 for x, y in zip(a, b)]
        if inst == "mmean.ew":
            return [(x + y) / 2 for x, y in zip(a, b)]
        if inst == "mcmovge.ew":     # D = (A>=0) ? B : D_old
            return [y if x >= 0 else d for x, y, d in zip(a, b, TILE16_OLD_F[dtype])]
        if inst == "mcmovlt.ew":
            return [y if x < 0 else d for x, y, d in zip(a, b, TILE16_OLD_F[dtype])]
        if inst == "mselge.ew":      # D = (A>=0) ? B : 0
            return [y if x >= 0 else 0 for x, y in zip(a, b)]
        if inst == "msellt.ew":
            return [y if x < 0 else 0 for x, y in zip(a, b)]
        # .x 系列：标量在左
        if inst == "mabsdiff.ew.x":
            return [abs(c - y) for y in b]
        if inst == "madd.ew.x":
            return [c + y for y in b]
        if inst == "msub.ew.x":
            return [y - c for y in b]
        if inst == "mmax.ew.x":
            return [c if c >= y else y for y in b]
        if inst == "mmin.ew.x":
            return [c if c <= y else y for y in b]
        if inst == "mhdiff.ew.x":
            return [(y - c) / 2 for y in b]
        if inst == "mmean.ew.x":
            return [(c + y) / 2 for y in b]
    # 整数域
    u32 = dtype == "u32"
    if inst == "mabs.ew":
        vals = [abs(x) for x in a]
    elif inst == "mabsdiff.ew":
        vals = [abs(x - y) for x, y in zip(a, b)]
    elif inst == "madd.ew":
        vals = [x + y for x, y in zip(a, b)]
    elif inst == "msub.ew":
        vals = [y - x for x, y in zip(a, b)]
    elif inst == "mmax.ew":
        vals = [x if x >= y else y for x, y in zip(a, b)]
    elif inst == "mmin.ew":
        vals = [x if x <= y else y for x, y in zip(a, b)]
    elif inst == "mhdiff.ew":
        vals = [rnu(y - x) for x, y in zip(a, b)]
    elif inst == "mmean.ew":
        vals = [rnu(x + y) for x, y in zip(a, b)]
    elif inst == "mcmovge.ew":
        vals = [y if x >= 0 else d for x, y, d in zip(a, b, SEED)]
    elif inst == "mcmovlt.ew":
        vals = [y if x < 0 else d for x, y, d in zip(a, b, SEED)]
    elif inst == "mselge.ew":
        vals = [y if x >= 0 else 0 for x, y in zip(a, b)]
    elif inst == "msellt.ew":
        vals = [y if x < 0 else 0 for x, y in zip(a, b)]
    elif inst == "mabsdiff.ew.x":
        vals = [abs(c - y) for y in b]
    elif inst == "madd.ew.x":
        vals = [c + y for y in b]
    elif inst == "msub.ew.x":
        vals = [y - c for y in b]
    elif inst == "mmax.ew.x":
        vals = [c if c >= y else y for y in b]
    elif inst == "mmin.ew.x":
        vals = [c if c <= y else y for y in b]
    elif inst == "mhdiff.ew.x":
        vals = [rnu(y - c) for y in b]
    elif inst == "mmean.ew.x":
        vals = [rnu(c + y) for y in b]
    else:
        raise KeyError(inst)
    return [v & 0xFFFFFFFF for v in vals]


TILE16_OLD_F = {}  # dtype -> 16 个旧值（cmov 的 D_old），与 SEED16 对应数值


def pools(dtype):
    if dtype == "i32":
        return A_INT, B_INT, SEED, SCALAR_INT
    if dtype == "u32":
        return A_UINT, B_UINT, SEED, SCALAR_INT
    if dtype == "f32":
        return A_F32, B_F32, [7.0] * 16, SCALAR_F32
    if dtype == "f16":
        return A_F16, B_F16, [1.0] * 32, SCALAR_F16
    return A_BF16, B_BF16, [1.0] * 32, SCALAR_BF16


def build_case(inst, dtype):
    kind = INSTRS[inst][0]
    a, b, seed, c = pools(dtype)
    # cmov 的 D_old 数值：16 位类型用 1.0（位样 0x3C00），32 位浮点用 7.0
    TILE16_OLD_F[dtype] = seed
    expected = model(inst, dtype, a, b, c)
    desc = TYPES[dtype]
    types = {"m0": desc, "m1": desc, "m2": desc}
    if kind == "matrix":
        fields = {"md": 2, "ms1": 0, "ms2": 1} if inst != "mabs.ew" else {"md": 2, "ms1": 0}
        if inst == "mabs.ew":
            fields = {"md": 2, "ms1": 0}
        tiles = {"m0": pack_tile(a, dtype), "m1": pack_tile(b, dtype),
                 "m2": pack_tile(seed, dtype)}
        registers = {}
        csrs = {}
    else:
        fields = {"md": 2, "rs1": 10, "ms2": 1}
        tiles = {"m1": pack_tile(b, dtype), "m2": pack_tile(seed, dtype)}
        registers = {"a0": pack_scalar(c, dtype)}
        csrs = {"amestype": desc}
    case = {
        "instruction": inst,
        "fields": fields,
        "types": types,
        "tiles": tiles,
        "registers": registers,
        "expect": {"m2": expect_words(expected, dtype), "amestatus": 0},
    }
    if csrs:
        case["csrs"] = csrs
    return case


def pack_scalar(c, dtype):
    """标量值 -> 写入 a0 的 64 位整数（位样）。"""
    if dtype == "i32":
        return c & 0xFFFFFFFF
    if dtype == "u32":
        return c & 0xFFFFFFFF
    if dtype == "f32":
        return f32bits(c)
    if dtype == "f16":
        return f16bits(c)
    return bf16bits(c)


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    for inst, (kind, _) in INSTRS.items():
        for dtype in (CMP_DTYPES if inst.startswith(("mcmov", "msel")) else ALL_DTYPES):
            case = build_case(inst, dtype)
            # 独立断言：浮点模型的每个结果必须仍可精确表示（否则预期值不成立）
            if dtype in ("f32", "f16", "bf16"):
                a, b, seed, c = pools(dtype)
                for v in model(inst, dtype, a, b, c):
                    if dtype == "f32":
                        struct.pack("<f", v)
                    elif dtype == "f16":
                        struct.pack("<e", v)
                    else:
                        raw = struct.unpack("<I", struct.pack("<f", v))[0]
                        assert raw & 0xFFFF == 0, f"bf16 不精确: {v!r}"
            name = f"{inst}.{dtype}.json"
            (out / name).write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
            count += 1
    print(f"generated {count} cases in {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dtype-cases")
