"""R3 用例生成器：18 条指令 × 基础例 + 变化例，外加规范边界例。

预期值全部由本文件的整数模型独立算出（依据 Ztt v0.6 §6.1.4 / §6.2.2 / §6.2.4 / §3.2.7），
不调用任何被测工具。输出为 isa/run.sh case 模式可用的 JSON 文件。

用法: python3 gen_r3_cases.py OUTPUT_DIR
"""

import json
import sys
from pathlib import Path

MASK32 = (1 << 32) - 1
I32 = "i32"
U32 = "u32"

# 列表按 4x4 行优先；每行每列数字都不同，便于定位错位。
A = [1, -2, 3, -4,
     5, -6, 7, -8,
     9, -10, 11, -12,
     13, -14, 15, -16]          # ms1：正负交替，幅度 1..16
B = [10, 20, -30, 40,
     -50, 60, 70, -80,
     90, -100, 110, -120,
     130, -140, -150, 160]      # ms2：正负混合，幅度 10..160
SEED = [0x11111111, 0x22222222, 0x33333333, 0x44444444,
        0x15555555, 0x26666666, 0x37777777, 0x48888888,
        0x19999999, 0x2AAAAAAA, 0x3BBBBBBB, 0x4CCCCCCC,
        0x1DDDDDDD, 0x2EEEEEEE, 0x3FFFFFFF, 0x40000000]   # 旧目的值：与任何预期都不同


def s32(v):
    """按 i32 解释 32 位字。"""
    v &= MASK32
    return v - (1 << 32) if v >> 31 else v


def enc(v):
    """整数结果转 i32 目的类型：非饱和，保留低 32 位。"""
    return v & MASK32


def words(values):
    return [enc(v) for v in values]


# ---- 整数舍入（§6.1.4，i32 描述符 0x40000020 的 Rounding mode 字段 = 00 = RNU） ----
def rnu_half(v):
    """(v >> 1) + v[0]，v 为二进制补码精确值，>> 为算术右移。"""
    return (v >> 1) + (v & 1)


# ---- 各指令的独立模型。madd.ew.x 的 c 按 amestype 解释 ----
def op_matrix(name, a, b):
    if name == "mabs.ew":
        return [abs(x) for x in a]
    if name == "mabsdiff.ew":
        return [abs(x - y) for x, y in zip(a, b)]
    if name == "madd.ew":
        return [x + y for x, y in zip(a, b)]
    if name == "msub.ew":
        return [y - x for x, y in zip(a, b)]          # D = B - A
    if name == "mmax.ew":
        return [x if x >= y else y for x, y in zip(a, b)]
    if name == "mmin.ew":
        return [x if x <= y else y for x, y in zip(a, b)]
    if name == "mhdiff.ew":
        return [rnu_half(y - x) for x, y in zip(a, b)]  # (B - A) / 2
    if name == "mmean.ew":
        return [rnu_half(x + y) for x, y in zip(a, b)]  # (A + B) / 2
    if name == "mcmovge.ew":                            # D = (A >= 0) ? B : D
        return [y if x >= 0 else d for x, y, d in zip(a, b, SEED)]
    if name == "mcmovlt.ew":                            # D = (A < 0) ? B : D
        return [y if x < 0 else d for x, y, d in zip(a, b, SEED)]
    if name == "mselge.ew":                             # D = (A >= 0) ? B : 0
        return [y if x >= 0 else 0 for x, y in zip(a, b)]
    if name == "msellt.ew":                             # D = (A < 0) ? B : 0
        return [y if x < 0 else 0 for x, y in zip(a, b)]
    raise KeyError(name)


def op_scalar(name, c, b):
    if name == "mabsdiff.ew.x":
        return [abs(c - y) for y in b]                # |c - B|
    if name == "madd.ew.x":
        return [c + y for y in b]                     # c + B
    if name == "msub.ew.x":
        return [y - c for y in b]                     # B - c
    if name == "mmax.ew.x":
        return [c if c >= y else y for y in b]
    if name == "mmin.ew.x":
        return [c if c <= y else y for y in b]
    if name == "mhdiff.ew.x":
        return [rnu_half(y - c) for y in b]           # (B - c) / 2
    if name == "mmean.ew.x":
        return [rnu_half(c + y) for y in b]           # (c + B) / 2
    raise KeyError(name)


# madd.ew（§6.12）已单独完成，不在这批里；op_matrix 保留其模型供对照。
MATRIX_OPS = ["mabs.ew", "mabsdiff.ew", "msub.ew", "mmax.ew", "mmin.ew",
              "mhdiff.ew", "mmean.ew", "mcmovge.ew", "mcmovlt.ew", "mselge.ew", "msellt.ew"]
SCALAR_OPS = ["mabsdiff.ew.x", "madd.ew.x", "msub.ew.x", "mmax.ew.x", "mmin.ew.x",
              "mhdiff.ew.x", "mmean.ew.x"]
SECTION = {
    "mabs.ew": "6.9", "mabsdiff.ew": "6.10", "mabsdiff.ew.x": "6.11",
    "madd.ew.x": "6.13", "mcmovge.ew": "6.18", "mcmovlt.ew": "6.19",
    "mhdiff.ew": "6.39", "mhdiff.ew.x": "6.40", "mmax.ew": "6.53", "mmax.ew.x": "6.54",
    "mmean.ew": "6.55", "mmean.ew.x": "6.56", "mmin.ew": "6.57", "mmin.ew.x": "6.58",
    "mselge.ew": "6.117", "msellt.ew": "6.118", "msub.ew": "6.133", "msub.ew.x": "6.134",
}

# 每条指令的变化例：只改一项，并说明哪些格应变、哪些应保持。
#   swap   : 交换两个源（ms1 <-> ms2）
#   sign   : 只翻转 ms1 的符号
#   elem   : 只改 ms2 的一个元素
#   cflip  : (.x) 只改标量的符号/大小
VARIATION = {
    "mabs.ew": ("sign", "只翻转 ms1 每个元素的符号；|A| 逐格应保持不变"),
    "mabsdiff.ew": ("swap", "交换 ms1/ms2；|A-B| = |B-A|，逐格应保持不变"),
    "mabsdiff.ew.x": ("cflip", "标量由 7 改为 -7；|c-B| 逐格应改变"),
    "madd.ew.x": ("cflip", "标量由 7 改为 -7；结果逐格减少 14"),
    "mcmovge.ew": ("sign", "只翻转 ms1 的符号；每个谓词取反，每格都应改为另一分支的值"),
    "mcmovlt.ew": ("sign", "只翻转 ms1 的符号；每个谓词取反，每格都应改为另一分支的值"),
    "mhdiff.ew": ("swap", "交换 ms1/ms2；(B-A)/2 变为 (A-B)/2，逐格符号翻转"),
    "mhdiff.ew.x": ("cflip", "标量由 7 改为 -7；(B-c)/2 逐格增加 7"),
    "mmax.ew": ("swap", "交换 ms1/ms2；max(A,B) = max(B,A)，逐格应保持不变"),
    "mmax.ew.x": ("cflip", "标量由 7 改为 -7；所有正元素应保持，负元素变为 -7"),
    "mmean.ew": ("swap", "交换 ms1/ms2；(A+B)/2 = (B+A)/2，逐格应保持不变"),
    "mmean.ew.x": ("cflip", "标量由 7 改为 -7；结果逐格减少 7"),
    "mmin.ew": ("swap", "交换 ms1/ms2；min(A,B) = min(B,A)，逐格应保持不变"),
    "mmin.ew.x": ("cflip", "标量由 7 改为 -7；所有负元素应保持，正元素变为 -7"),
    "mselge.ew": ("sign", "只翻转 ms1 的符号；每个谓词取反，每格都应改变"),
    "msellt.ew": ("sign", "只翻转 ms1 的符号；每个谓词取反，每格都应改变"),
    "msub.ew": ("swap", "交换 ms1/ms2；B-A 变为 A-B，逐格符号翻转"),
    "msub.ew.x": ("cflip", "标量由 7 改为 -7；B-c 逐格增加 14"),
}


def matrix_case(name, a, b, cval=None, scalar_type=I32):
    """构造一个用例。cval 非空时为 .x 形式，rs1=a0(10)，ms2=m1，md=m2，旧 m2=SEED。"""
    if name.endswith(".x"):
        model = op_scalar(name, cval, b)
        fields = {"md": 2, "rs1": 10, "ms2": 1}
        types = {"m1": scalar_type, "m2": scalar_type}
        tiles = {"m1": b, "m2": SEED}
        registers = {"a0": cval}
    else:
        model = op_matrix(name, a, b)
        fields = {"md": 2, "ms1": 0, "ms2": 1} if name != "mabs.ew" else {"md": 2, "ms1": 0}
        types = {"m0": I32, "m1": I32, "m2": I32}
        tiles = {"m0": a, "m1": b, "m2": SEED}
        registers = {}
    case = {
        "instruction": name,
        "fields": fields,
        "types": types,
        "tiles": tiles,
        "registers": registers,
        "expect": {"m2": words(model), "amestatus": 0},
    }
    if name.endswith(".x"):
        # §3.2.2: amestype 复位为 0 = 未初始化，必须先设置标量类型（§6.2.4）
        case["csrs"] = {"amestype": 0x40000020 if scalar_type == I32 else 0x20}
    return case, model


def apply_variation(name, kind):
    """返回变化后的 (a, b, c)。"""
    a, b, c = list(A), list(B), 7
    if kind == "swap":
        a, b = b, a
    elif kind == "sign":
        a = [-x for x in a]
    elif kind == "cflip":
        c = -7
    else:
        raise KeyError(kind)
    return a, b, c


def build(out_dir):
    cases = []   # (文件名, 用例, 说明)
    for name in MATRIX_OPS + SCALAR_OPS:
        a, b, c = A, B, 7
        base, _ = matrix_case(name, a, b, c)
        cases.append((f"{name}.base.json", base, f"§{SECTION[name]} 基础例"))
        kind, note = VARIATION[name]
        a2, b2, c2 = apply_variation(name, kind)
        var, _ = matrix_case(name, a2, b2, c2)
        cases.append((f"{name}.var1.json", var, f"§{SECTION[name]} 变化例（{kind}）：{note}"))

    # ---- 规范边界例 ----
    # 1) .x 指令不设 amestype：§3.2.2 复位值 0 = 未初始化 -> 不支持元组 ->
    #    amestatus.UN(bit0)=1，目的寄存器逐位保持（§6.1）。用 madd.ew.x 代表 7 条 .x。
    c0, _ = matrix_case("madd.ew.x", A, B, 7)
    del c0["csrs"]
    c0["expect"] = {"m2": list(SEED), "amestatus": 1}
    cases.append(("boundary.x-no-amestype.json", c0,
                  "边界例：madd.ew.x 不设置 amestype（保持复位值 0），预期 UN=1 且目的保持"))

    # 2) 负奇数的 ÷2 舍入（RNU）：单元素逐格检查，避免其他格掩盖。
    #    (B-A)= -3 -> -1 ；-5 -> -2 ；-1 -> 0 ；3 -> 2（§6.1.4）
    a_r = [0] * 16
    b_r = [0] * 16
    diffs = [-3, -5, -1, 3, 1, -7, 7, -9] + [9, 2, -2, 4, -4, 6, -6, 0]
    for i, d in enumerate(diffs):
        b_r[i] = d                      # B - A = d，A 全 0
    c2, _ = matrix_case("mhdiff.ew", a_r, b_r, None)
    cases.append(("boundary.mhdiff.rounding.json", c2,
                  "边界例：mhdiff.ew 的 RNU 舍入，B-A = -3,-5,-1,3,1,-7,7,-9,9,2,-2,4,-4,6,-6,0"))

    # 3) 溢出回绕（非饱和 i32，§6.2.2）：0x7FFFFFFF + 1 = 0x80000000。
    c3, _ = matrix_case("madd.ew", [0x7FFFFFFF] + [0] * 15, [1] + [0] * 15, None)
    cases.append(("boundary.madd.wrap.json", c3,
                  "边界例：madd.ew i32 回绕，0x7FFFFFFF + 1 = 0x80000000，amestatus=0"))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for filename, case, note in cases:
        (out / filename).write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
        index.append((filename, case["instruction"], note))
    return index


if __name__ == "__main__":
    rows = build(sys.argv[1])
    for filename, inst, note in rows:
        print(f"{filename:34s} {inst:16s} {note}")
    print(f"共 {len(rows)} 个用例")
