"""gen_boundary_cases.py — R3 指令的边界情况用例（导师任务：覆盖每条指令的边界）。

目标：为 19 条指令构造"边界输入"用例。边界维度（依据 Ztt v0.6 语义 + gem5 实现）：

浮点类型（f32/f16/bf16）：
  B1. 特殊值传播：+Inf/-Inf/NaN 输入（NaN 比较返回 false、max/min 对 NaN 的
      quiet 行为、Inf 算术）
  B2. 舍入触发：两数之和不能精确表示（f16 的 0.1+0.2 路径在二进制下必有舍入；
      选尾数和进位两种 RNE tie 情形）
  B3. 上溢到 Inf：f16 的 max*2、bf16 的 max*2（f16 65504、bf16 ~3.4e38）
  B4. 下溢到 0/次正规：最小正规数除 2

整数类型：
  B5. i32 回绕边界（已有 3 例：mhdiff RNU 负奇数、madd 0x7FFFFFFF+1、.x 无
      amestype）→ 扩展到全部算术类指令
  B6. mabs.ew 的 INT_MIN：|−2^31| = 2^31 回绕回 INT_MIN（非饱和）
  B7. mcmov/msel 的谓词零元素：A=0 时 ge/lt 两分支走向

设计原则（与既有报告一致）：
  - 每个用例只测一个边界维度，16 格用同一输入模式便于错位定位
  - 预期值由独立模型计算（浮点用 Python 的 IEEE 语义；NaN/Inf 语义按位样
    显式给出，不用 Python 的隐式行为：比较类 NaN 输入返回 false 分支，
    max/min NaN quiet 传播按 gem5 SoftFloat 语义 → 这些特殊值用例的预期
    采用"NaN 传播/Inf 算术"的规范定义手写位样）
  - 特殊值位样按格式手写（f16: Inf=0x7C00, NaN=0x7E00 canonical,
    bf16: Inf=0x7F80, NaN=0x7FC0, f32: Inf=0x7F800000, NaN=0x7FC00000）

用法: python3 gen_boundary_cases.py OUTPUT_DIR
"""
import json
import struct
import sys
from pathlib import Path

TYPES = {"i32": 0x40000020, "u32": 0x20,
         "f32": 0x20300120, "f16": 0x14300110, "bf16": 0x20300110}

MASK32 = 0xFFFFFFFF


def f16bits(x):
    return struct.unpack("<H", struct.pack("<e", x))[0]


def f16from(b):
    return struct.unpack("<e", struct.pack("<H", b))[0]


def bf16bits(x):
    raw = struct.unpack("<I", struct.pack("<f", x))[0]
    assert raw & 0xFFFF == 0
    return raw >> 16


def bf16from(b):
    return struct.unpack("<f", struct.pack("<I", b << 16))[0]


def f32bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def pack16(bits16):
    """16 位元素的位流打包：元素 e 占 bit [e*16,(e+1)*16)。
    16 位类型 tile = 32 元素 = 16 字（4 行 × 8 元素/行，AMENLEN=4 AMEUDSZ=32）。
    传入可为 16 元素（不足 32 时补 0）或 32 元素。"""
    n = 32
    bits16 = list(bits16) + [0] * (n - len(bits16))
    return [(bits16[2 * k] & 0xFFFF) | ((bits16[2 * k + 1] & 0xFFFF) << 16)
            for k in range(n // 2)]


def pack_tile(values, dtype):
    if dtype == "i32":
        return [v & MASK32 for v in values]
    if dtype == "u32":
        return [v & MASK32 for v in values]
    if dtype == "f32":
        return [f32bits(v) for v in values]
    if dtype == "f16":
        return pack16([f16bits(v) for v in values])
    return pack16([bf16bits(v) for v in values])


def fp_bin(x, dtype):
    if dtype == "f16":
        return f16bits(x)
    if dtype == "bf16":
        return bf16bits(x)
    return f32bits(x)


def fp_of(binval, dtype):
    if dtype == "f16":
        return f16from(binval)
    if dtype == "bf16":
        return bf16from(binval)
    return struct.unpack("<f", struct.pack("<I", binval))[0]


# 特殊值位样（canonical，gem5 zttFloatCanonicalNaN 与 IEEE 一致）
SPECIAL = {
    "f16": {"posinf": 0x7C00, "neginf": 0xFC00, "nan": 0x7E00,
            "max": 0x7BFF, "minnorm": 0x0400},
    "bf16": {"posinf": 0x7F80, "neginf": 0xFF80, "nan": 0x7FC0,
             "max": 0x7F7F, "minnorm": 0x0080},
    "f32": {"posinf": 0x7F800000, "neginf": 0xFF800000, "nan": 0x7FC00000,
            "max": 0x7F7FFFFF, "minnorm": 0x00800000},
}

NAN_OPS_QUIET = {"add", "sub", "absdiff"}   # NaN 输入 -> NaN 输出（quiet 传播）
CMP_OPS = {"max", "min"}                    # NaN 参与 -> NaN 输出（gem5 实测语义：NaN 传播）


def fp_model(op, abin, bbin, dtype):
    """按位样计算浮点 op 结果位样（不依赖 Python 比较浮点 NaN 的行为，
    显式处理 NaN/Inf 规范语义）。返回位样。"""
    sp = SPECIAL[dtype]
    a_is_nan = abin == sp["nan"] or (abin & 0x7FFF) > sp["nan"] if dtype != "f32" \
        else (abin & 0x7FFFFFFF) > sp["nan"]
    a_is_nan = (abin & expmask(dtype)) == expmask(dtype) and \
               (abin & fracmask(dtype)) != 0
    b_is_nan = (bbin & expmask(dtype)) == expmask(dtype) and \
               (bbin & fracmask(dtype)) != 0
    if op in NAN_OPS_QUIET:
        if a_is_nan or b_is_nan:
            return sp["nan"]
    if op == "hdiff" or op == "mean":
        if a_is_nan or b_is_nan:
            return sp["nan"]
    if op in CMP_OPS:
        # gem5 实测（2026-12-07，6677b2c8）：max/min 任一操作数为 NaN -> 输出 NaN
        # （SoftFloat f16_max/f32_max 风格的传播语义，非 IEEE maxNum）。
        # 规范文本对 max/min 的 NaN 行为未明确，此为实测基线。
        if a_is_nan or b_is_nan:
            return sp["nan"]
    # 其余交给 Python 浮点（无 NaN）
    a, b = fp_of(abin, dtype), fp_of(bbin, dtype)
    if op == "add":
        r = a + b
    elif op == "sub":
        r = b - a
    elif op == "absdiff":
        r = abs(a - b)
    elif op == "hdiff":
        r = (b - a) / 2
    elif op == "max":
        r = a if a >= b else b
    elif op == "min":
        r = a if a <= b else b
    elif op == "mean":
        r = (a + b) / 2
    else:
        raise ValueError(op)
    return fp_bin(r, dtype)


def expmask(dtype):
    bits = 16 if dtype in ("f16", "bf16") else 32
    expw = 5 if dtype == "f16" else 8
    fracw = bits - expw - 1
    return ((1 << expw) - 1) << fracw


def fracmask(dtype):
    bits = 16 if dtype in ("f16", "bf16") else 32
    expw = 5 if dtype == "f16" else 8
    return (1 << (bits - expw - 1)) - 1


def make_fp_case(inst, dtype, a_bins, b_bins, fields_extra=None):
    """构造矩阵版浮点用例；a_bins/b_bins 是 16 个位样。"""
    desc = TYPES[dtype]
    fields = {"md": 2, "ms1": 0, "ms2": 1} if inst != "mabs.ew" else {"md": 2, "ms1": 0}
    return {
        "instruction": inst,
        "fields": fields,
        "types": {"m0": desc, "m1": desc, "m2": desc},
        "tiles": {
            "m0": pack_tile_bins(a_bins, dtype),
            "m1": pack_tile_bins(b_bins, dtype),
            "m2": pack_tile_bins([fp_bin(1.0, dtype)] * 16, dtype),
        },
        "expect": {"m2": None, "amestatus": 0},   # filled by caller
    }


def pack_tile_bins(bins, dtype):
    if dtype == "f32":
        return [b & MASK32 for b in bins]
    return pack16([b & 0xFFFF for b in bins])


BIN_OP = {
    "madd.ew": "add", "mabsdiff.ew": "absdiff", "msub.ew": "sub",
    "mhdiff.ew": "hdiff", "mmean.ew": "mean", "mmax.ew": "max", "mmin.ew": "min",
}


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cases = []

    # ---- B1/B3/B4: 浮点特殊值 + 溢出 + 下溢，对 7 条二元算术指令 × 3 类型 ----
    for dtype in ("f32", "f16", "bf16"):
        sp = SPECIAL[dtype]
        # a/b 的 16 元素模式：混合 NaN/±Inf/正常值/max
        a_pat = [sp["nan"], sp["posinf"], sp["neginf"], 1.0,
                 sp["nan"], sp["posinf"], sp["neginf"], 2.0,
                 sp["nan"], sp["posinf"], sp["neginf"], 0.5,
                 sp["nan"], sp["posinf"], sp["neginf"], 1.5]
        b_pat = [1.0, 1.0, 1.0, sp["nan"],
                 2.0, 2.0, 2.0, sp["posinf"],
                 0.5, 0.5, 0.5, sp["neginf"],
                 1.5, 1.5, 1.5, sp["nan"]]
        a_bins = [v if isinstance(v, int) else fp_bin(v, dtype) for v in a_pat]
        b_bins = [v if isinstance(v, int) else fp_bin(v, dtype) for v in b_pat]
        for inst, op in BIN_OP.items():
            exp_bins = [fp_model(op, a_bins[i], b_bins[i], dtype)
                        for i in range(16)]
            case = make_fp_case(inst, dtype, a_bins, b_bins)
            case["expect"]["m2"] = pack_tile_bins(exp_bins, dtype)
            fn = f"{inst}.{dtype}.special.json"
            (out / fn).write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
            cases.append(fn)

        # B3 上溢：max*2 -> Inf（对 add）
        # B3 上溢：要真正越过指数域，必须 max + max（+2.0 会被 RNE 吸收，仍为 max）
        a_ovf = [sp["max"]] * 16
        b_ovf = [sp["max"]] * 16
        exp_ovf = [sp["posinf"]] * 16   # max+max 超出指数域 -> Inf（IEEE 溢出规则）
        case = make_fp_case("madd.ew", dtype, a_ovf, b_ovf)
        case["expect"]["m2"] = pack_tile_bins(exp_ovf, dtype)
        fn = f"madd.ew.{dtype}.overflow.json"
        (out / fn).write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
        cases.append(fn)

        # B4 下溢：minnorm/2 -> 次正规（对 hdiff： (B-A)/2, A=0）
        a_udf = [0] * 16
        b_udf = [sp["minnorm"]] * 16
        exp_udf = [fp_bin(fp_of(sp["minnorm"], dtype) / 2, dtype)] * 16
        case = make_fp_case("mhdiff.ew", dtype, a_udf, b_udf)
        case["expect"]["m2"] = pack_tile_bins(exp_udf, dtype)
        fn = f"mhdiff.ew.{dtype}.underflow.json"
        (out / fn).write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
        cases.append(fn)

    # ---- B2: f16 舍入触发（RNE）：结果不可精确表示 ----
    # f16: 2048 + 1.0 -> 2049 不可表示（尾数耗尽）-> RNE 到 2048（tie 偶）
    # f16: 2048 + 3.0 -> 2051 -> 不可表示 -> RNE 2052（最近偶）
    a_r = [fp_bin(2048.0, "f16")] * 8 + [fp_bin(2048.0, "f16")] * 8
    b_r = [fp_bin(1.0, "f16")] * 8 + [fp_bin(3.0, "f16")] * 8
    exp_r = [fp_bin(2048.0, "f16")] * 8 + [fp_bin(2052.0, "f16")] * 8
    case = make_fp_case("madd.ew", "f16", a_r, b_r)
    case["expect"]["m2"] = pack_tile_bins(exp_r, "f16")
    fn = "madd.ew.f16.rounding.json"
    (out / fn).write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
    cases.append(fn)

    # ---- B5: i32 回绕扩展到全部算术指令 ----
    wrap_specs = [
        ("madd.ew", [0x7FFFFFFF] + [0] * 15, [1] + [0] * 15),
        ("msub.ew", [0x80000000] + [0] * 15, [1] + [0] * 15),      # D = B-A = 1-INT_MIN
        ("mabsdiff.ew", [0x80000000] + [0] * 15, [0] + [0] * 15),  # |INT_MIN - 0|
        ("mmean.ew", [0x7FFFFFFF] + [0] * 15, [0x7FFFFFFF] + [0] * 15),  # rnu(MAX+MAX)
        ("mhdiff.ew", [1] + [0] * 15, [0x80000000] + [0] * 15),    # rnu(B-A) = rnu(INT_MIN-1)
    ]
    for inst, a, b in wrap_specs:
        exp = {
            "madd.ew": [0x80000000] + [0] * 15,
            "msub.ew": [0x80000001] + [0] * 15,       # 1 - (-2^31) = 2^31+1 -> 回绕 INT_MIN+1
            "mabsdiff.ew": [0x80000000] + [0] * 15,   # abs(-2^31) 回绕 INT_MIN
            "mmean.ew": [0x7FFFFFFF] + [0] * 15,      # rnu(0xFFFFFFFE) = 0x7FFFFFFF
            "mhdiff.ew": [0xC0000000] + [0] * 15,     # rnu(-2^31 - 1) = 0xC0000000
        }[inst]
        case = {
            "instruction": inst,
            "fields": {"md": 2, "ms1": 0, "ms2": 1},
            "types": {"m0": 0x40000020, "m1": 0x40000020, "m2": 0x40000020},
            "tiles": {"m0": [v & MASK32 for v in a],
                      "m1": [v & MASK32 for v in b],
                      "m2": [0] * 16},
            "expect": {"m2": exp, "amestatus": 0},
        }
        fn = f"{inst}.i32.wrap.json"
        (out / fn).write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
        cases.append(fn)

    # ---- B6: mabs.ew 的 INT_MIN ----
    case = {
        "instruction": "mabs.ew",
        "fields": {"md": 2, "ms1": 0},
        "types": {"m0": 0x40000020, "m1": 0x40000020, "m2": 0x40000020},
        "tiles": {"m0": [0x80000000] + [0] * 15, "m2": [0] * 16},
        "expect": {"m2": [0x80000000] + [0] * 15, "amestatus": 0},
    }
    (out / "mabs.ew.i32.intmin.json").write_text(
        json.dumps(case, indent=2) + "\n", encoding="utf-8")
    cases.append("mabs.ew.i32.intmin.json")

    # ---- B7: 谓词类零元素（ge 与 lt 的互补）----
    a_z = [0] * 16
    b_z = [5] * 16
    case = {
        "instruction": "mselge.ew",
        "fields": {"md": 2, "ms1": 0, "ms2": 1},
        "types": {"m0": 0x40000020, "m1": 0x40000020, "m2": 0x40000020},
        "tiles": {"m0": a_z, "m1": b_z, "m2": [9] * 16},
        "expect": {"m2": [5] * 16, "amestatus": 0},   # A>=0 true -> B
    }
    (out / "mselge.ew.i32.zero-pred.json").write_text(
        json.dumps(case, indent=2) + "\n", encoding="utf-8")
    cases.append("mselge.ew.i32.zero-pred.json")

    # ---- .x 无 amestype（7 条 .x 全测，不只 madd.ew.x）----
    X_OPS = {"mabsdiff.ew.x": 0, "madd.ew.x": 0, "msub.ew.x": 0,
             "mmax.ew.x": 0, "mmin.ew.x": 0, "mhdiff.ew.x": 0, "mmean.ew.x": 0}
    for inst in X_OPS:
        case = {
            "instruction": inst,
            "fields": {"md": 2, "rs1": 10, "ms2": 1},
            "types": {"m1": 0x40000020, "m2": 0x40000020},
            "tiles": {"m1": [10] * 16, "m2": [0x51] * 16},
            "registers": {"a0": 7},
            "expect": {"m2": [0x51] * 16, "amestatus": 1},   # UN=1 目的保持
        }
        fn = f"{inst}.i32.no-amestype.json"
        (out / fn).write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
        cases.append(fn)

    # ---- 浮点 .x：NaN 标量（NaN 传播路径，实测 gem5 语义：结果为 NaN）----
    # 规范对 max/min 的 NaN 语义未明确定义；gem5 实现是 NaN 传播（SoftFloat
    # f16_max 风格：任一操作数 NaN -> 输出 NaN）。此用例固化该语义为基线，
    # 上游语义变化时会在此处 FAIL，作为发现记录在文档中。
    for dtype, scalar_nan in (("f32", 0x7FC00000), ("f16", 0x7E00), ("bf16", 0x7FC0)):
        # 16 位类型 tile = 32 元素（同 dtype 批）；32 位类型 = 16 元素
        n = 16 if dtype == "f32" else 32
        b_bins = [fp_bin(1.0, dtype)] * (n // 2) + [fp_bin(-1.0, dtype)] * (n // 2)
        exp_bins = [scalar_nan] * n
        case = {
            "instruction": "mmax.ew.x",
            "fields": {"md": 2, "rs1": 10, "ms2": 1},
            "types": {"m1": TYPES[dtype], "m2": TYPES[dtype]},
            "tiles": {"m1": pack_tile_bins(b_bins, dtype),
                      "m2": pack_tile_bins([fp_bin(0.0, dtype)] * n, dtype)},
            "registers": {"a0": scalar_nan},
            "csrs": {"amestype": TYPES[dtype]},
            "expect": {"m2": pack_tile_bins(exp_bins, dtype), "amestatus": 0},
        }
        fn = f"mmax.ew.x.{dtype}.nan-scalar.json"
        (out / fn).write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
        cases.append(fn)

    print(f"generated {len(cases)} boundary cases in {out_dir}")
    for c in cases:
        print(" ", c)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "boundary-cases")
