"""多类型对比用例生成器：4 条代表性指令 × i32/u32/f32 三种类型。

预期值模型独立于任何被测工具：
  i32: 补码有符号，RNU 舍入 (v>>1)+v[0]，非饱和回绕
  u32: 无符号，RNU 舍入同公式（输入保证 < 2^31 以避免歧义）
  f32: IEEE754 单精度，RNE 舍入（mhdiff/mmean 的 /2 是精确的指数减一，无舍入发生）
用法: python3 gen_multitype_cases.py OUTPUT_DIR
"""
import json
import struct
import sys
from pathlib import Path

# 4 条代表性指令：加法 / 减法（符号敏感）/ 最大（比较语义）/ 半差（舍入路径）
INSTRS = ["madd.ew", "msub.ew", "mmax.ew", "mhdiff.ew"]

# 输入矩阵：正负混合、奇偶混合（RNU 路径）、大小分明（比较路径）
A = [1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16]
B = [10, 20, -30, 40, -50, 60, 70, -80, 90, -100, 110, -120, 130, -140, -150, 160]
SEED = [7] * 16  # 旧目的值：非零且与所有预期不同

# f32 输入用可精确表示的小数值（尾数不损失）
A_F = [1.5, -2.5, 3.5, -4.5, 5.5, -6.5, 7.5, -8.5, 9.5, -10.5, 11.5, -12.5, 13.5, -14.5, 15.5, -16.5]
B_F = [10.5, 20.5, -30.5, 40.5, -50.5, 60.5, 70.5, -80.5, 90.5, -100.5, 110.5, -120.5, 130.5, -140.5, -150.5, 160.5]


def rnu(v):
    return (v >> 1) + (v & 1)


def f32bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32from(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def model(inst, a, b, dtype):
    if dtype == "f32":
        if inst == "madd.ew":
            return [x + y for x, y in zip(a, b)]
        if inst == "msub.ew":
            return [y - x for x, y in zip(a, b)]
        if inst == "mmax.ew":
            return [x if x >= y else y for x, y in zip(a, b)]
        if inst == "mhdiff.ew":
            return [(y - x) / 2 for x, y in zip(a, b)]
    if dtype in ("i32", "u32"):
        if inst == "madd.ew":
            vals = [x + y for x, y in zip(a, b)]
        elif inst == "msub.ew":
            vals = [y - x for x, y in zip(a, b)]
        elif inst == "mmax.ew":
            vals = [x if x >= y else y for x, y in zip(a, b)]  # i32 有符号比较
        elif inst == "mhdiff.ew":
            vals = [rnu(y - x) for x, y in zip(a, b)]
        if dtype == "i32":
            return [v & 0xFFFFFFFF for v in vals]
        return [(v & 0xFFFFFFFF) for v in vals]  # u32 输入皆 >=0 且结果范围内
    raise ValueError(dtype)


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    for inst in INSTRS:
        for dtype in ("i32", "u32", "f32"):
            if dtype == "f32":
                a, b, seed = A_F, B_F, [7.0] * 16
                types = {"m0": "f32", "m1": "f32", "m2": "f32"}
                tiles = {"m0": [f32bits(v) for v in a],
                         "m1": [f32bits(v) for v in b],
                         "m2": [f32bits(v) for v in seed]}
                expected = model(inst, a, b, "f32")
                expect_m2 = [f32bits(v) for v in expected]
            else:
                a, b, seed = A, B, SEED
                if dtype == "u32":
                    a, b = [abs(v) for v in A], [abs(v) for v in B]
                types = {"m0": dtype, "m1": dtype, "m2": dtype}
                tiles = {"m0": a, "m1": b, "m2": seed}
                expect_m2 = model(inst, a, b, dtype)
            name = f"{inst}.{dtype}.json"
            case = {
                "instruction": inst,
                "fields": {"md": 2, "ms1": 0, "ms2": 1},
                "types": types,
                "tiles": tiles,
                "expect": {"m2": expect_m2, "amestatus": 0},
            }
            (out / name).write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
            cases.append(name)
    for n in cases:
        print(n)


if __name__ == "__main__":
    main(sys.argv[1])
