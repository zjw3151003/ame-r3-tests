"""gen_mutation_cases.py — MutaKernel_v2 方法的指令级迁移：变异测试生成器。

方法论来源（MutaKernel_v2 docs/Block1_MutOperators.md，16 算子 4 类）。
GPU kernel 源码级算子 → Ztt 逐格指令用例的迁移映射：

  | MutaKernel 算子 | 本指令级迁移 | 实现 |
  |---|---|---|
  | A1 ArithReplace (+↔-) | 目标指令换成同族的减/加指令 | madd.ew↔msub.ew 等 |
  | A2 RelOpReplace (<↔<=) | 谓词边界：把输入推到比较相等点，使两种谓词分歧 | A=B 的格（ge 与 lt 的分歧点）|
  | A3 ConstPerturb (±1) | 预期值单格扰动 ±1 | expect.m2[i] ^ 1 |
  | C2 AccDowngrade (FP32→FP16) | 描述符降位宽（f32 案例配 f16 预期）→检预期能否发现类型配错 | types 改 f16 但数据不变 |
  | C3 EpsilonModify | 标量 c ± 1 | .x 用例标量扰动 |
  | C7 InitModify (identity) | 旧目的值 D_old 扰动（cmov 不覆盖路径必须能检出） | m2 旧值换新样 |
  | （对照）B/D 类不适用：本层无线程索引/无同步屏障/无形状广播语义 |

判杀口径（MutaKernel V2 的"严格 Oracle"思想）：每个变异体必须被判 FAIL。
若变异体存活（PASS），说明测试对被测语义变化的判别力有盲区。

用法: python3 gen_mutation_cases.py OUTPUT_DIR
（输入取自 gen_dtype_cases.py 的 i32/f32 基础池，变异只改一处。）
"""
import json
import struct
import sys
from pathlib import Path

MASK32 = 0xFFFFFFFF
I32 = 0x40000020
F32 = 0x20300120
F16 = 0x20300110

A_INT = [1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16]
B_INT = [10, 20, -30, 40, -50, 60, 70, -80, 90, -100, 110, -120, 130, -140, -150, 160]


def f32bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def rnu(v):
    return (v >> 1) + (v & 1)


def base_i32_case(inst):
    """gen_r3_cases 同款基础例（i32）。"""
    if inst.endswith(".x"):
        fields = {"md": 2, "rs1": 10, "ms2": 1}
        types = {"m1": I32, "m2": I32}
        tiles = {"m1": [v & MASK32 for v in B_INT], "m2": [0x33] * 16}
        return {
            "instruction": inst, "fields": fields, "types": types,
            "tiles": tiles, "registers": {"a0": 7},
            "csrs": {"amestype": I32},
            "expect": {"m2": None, "amestatus": 0},
        }
    fields = {"md": 2, "ms1": 0, "ms2": 1}
    if inst == "mabs.ew":
        fields = {"md": 2, "ms1": 0}
    types = {"m0": I32, "m1": I32, "m2": I32}
    tiles = {"m0": [v & MASK32 for v in A_INT],
             "m1": [v & MASK32 for v in B_INT],
             "m2": [0x33] * 16}
    return {
        "instruction": inst, "fields": fields, "types": types,
        "tiles": tiles, "expect": {"m2": None, "amestatus": 0},
    }


def model_i32(inst, a, b, c=7):
    if inst == "mabs.ew":
        return [abs(x) for x in a]
    if inst == "mabsdiff.ew":
        return [(abs(x - y) & MASK32) for x, y in zip(a, b)]
    if inst == "madd.ew":
        return [(x + y) & MASK32 for x, y in zip(a, b)]
    if inst == "msub.ew":
        return [(y - x) & MASK32 for x, y in zip(a, b)]
    if inst == "mmax.ew":
        return [(x if x >= y else y) & MASK32 for x, y in zip(a, b)]
    if inst == "mmin.ew":
        return [(x if x <= y else y) & MASK32 for x, y in zip(a, b)]
    if inst == "mhdiff.ew":
        return [rnu(y - x) & MASK32 for x, y in zip(a, b)]
    if inst == "mmean.ew":
        return [rnu(x + y) & MASK32 for x, y in zip(a, b)]
    if inst == "mcmovge.ew":
        return [(y if x >= 0 else 0x33) & MASK32 for x, y in zip(a, b)]
    if inst == "mcmovlt.ew":
        return [(y if x < 0 else 0x33) & MASK32 for x, y in zip(a, b)]
    if inst == "mselge.ew":
        return [(y if x >= 0 else 0) & MASK32 for x, y in zip(a, b)]
    if inst == "msellt.ew":
        return [(y if x < 0 else 0) & MASK32 for x, y in zip(a, b)]
    # .x
    if inst == "mabsdiff.ew.x":
        return [(abs(c - y) & MASK32) for y in b]
    if inst == "madd.ew.x":
        return [(c + y) & MASK32 for y in b]
    if inst == "msub.ew.x":
        return [(y - c) & MASK32 for y in b]
    if inst == "mmax.ew.x":
        return [(c if c >= y else y) & MASK32 for y in b]
    if inst == "mmin.ew.x":
        return [(c if c <= y else y) & MASK32 for y in b]
    if inst == "mhdiff.ew.x":
        return [rnu(y - c) & MASK32 for y in b]
    if inst == "mmean.ew.x":
        return [rnu(c + y) & MASK32 for y in b]
    raise KeyError(inst)


SWAP = {  # A1 ArithReplace：加↔减 / max↔min / cmovge↔cmovlt / selge↔sellt
    "madd.ew": "msub.ew", "msub.ew": "madd.ew",
    "mmax.ew": "mmin.ew", "mmin.ew": "mmax.ew",
    "mcmovge.ew": "mcmovlt.ew", "mcmovlt.ew": "mcmovge.ew",
    "mselge.ew": "msellt.ew", "msellt.ew": "mselge.ew",
    "madd.ew.x": "msub.ew.x", "msub.ew.x": "madd.ew.x",
    "mmax.ew.x": "mmin.ew.x", "mmin.ew.x": "mmax.ew.x",
    "mabs.ew": None, "mabsdiff.ew": None, "mabsdiff.ew.x": None,
    "mhdiff.ew": None, "mhdiff.ew.x": None, "mmean.ew": None, "mmean.ew.x": None,
}


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cases = []

    # 基础例期望（用于构造"必须 FAIL"的变异体）
    def expect_of(inst):
        m = model_i32(inst, A_INT, B_INT, 7)
        return [v & MASK32 for v in m]

    MATRIX = ["mabs.ew", "mabsdiff.ew", "madd.ew", "msub.ew", "mmax.ew",
              "mmin.ew", "mhdiff.ew", "mmean.ew", "mcmovge.ew", "mcmovlt.ew",
              "mselge.ew", "msellt.ew"]
    XOPS = ["mabsdiff.ew.x", "madd.ew.x", "msub.ew.x", "mmax.ew.x",
            "mmin.ew.x", "mhdiff.ew.x", "mmean.ew.x"]

    # ---- M1 (A1 ArithReplace)：目标指令换同族指令，期望保持原指令 ----
    for inst in MATRIX + XOPS:
        repl = SWAP[inst]
        if repl is None:
            continue
        case = base_i32_case(inst)
        case["instruction"] = repl        # 变异：执行的是 repl
        case["expect"]["m2"] = expect_of(inst)  # 期望仍是原指令的
        case["_mutant"] = {"operator": "A1-instruction-swap",
                          "original": inst, "replaced": repl}
        fn = f"mut.A1.{inst}.json"
        (out / fn).write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
        cases.append(fn)

    # ---- M2 (A3 ConstPerturb)：期望值单格 +1 ----
    for inst in MATRIX + XOPS:
        case = base_i32_case(inst)
        exp = expect_of(inst)
        exp[0] = (exp[0] + 1) & MASK32
        case["expect"]["m2"] = exp
        case["_mutant"] = {"operator": "A3-const-perturb", "index": 0}
        fn = f"mut.A3.{inst}.json"
        (out / fn).write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
        cases.append(fn)

    # ---- M3 (A2 RelOpReplace)：输入推到比较相等点 ----
    # mmax.ew 在 A==B 的格：max(A,A)=A。变异思想：若实现用 <（不含等），
    # 结果不变；用 != 谓词（cmov 类）时 A=B 且 B>=0 的格分歧。
    # 构造：A=B 全等值，期望 B —— 若实现误用 lt 谓词（取另一个源）也输出
    # 相同值，检出力为 0；因此该维度改用 mselge/msellt 的 A=B 且 B<0：
    # sge(A)=true(B<0 但 A>=0 为谓词)… 谓词只看 A 的符号，A=B<0 时
    # selge->0, sellt->B，两指令分歧，检 A1 swap 已覆盖。这里构造
    # A=B 的"全等"例测对称性盲区：cmov 变异为 cmovlt 后（A 全 >=0）
    # 每格走 D_old 分支 —— 用 0x33 旧值可检出。
    a_eq = [3] * 16   # A=B=3：谓词 A>=0 true
    case = base_i32_case("mcmovge.ew")
    case["tiles"]["m0"] = [3] * 16
    case["tiles"]["m1"] = [3] * 16
    exp = [(y if x >= 0 else 0x33) & MASK32 for x, y in zip(a_eq, a_eq)]
    case["expect"]["m2"] = exp
    case["_mutant"] = {"operator": "A2-relop-boundary", "note": "A=B 相等点"}
    fn = "mut.A2.mcmovge.ew.json"
    (out / fn).write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
    cases.append(fn)

    # ---- M4 (C2 AccDowngrade)：f32 基础例被降为 f16 描述符 ----
    # 数据位样是 f32 精确值，类型描述符写成 f16：元素位宽读错，预期保持
    # f32 语义的正确值 —— 若检查器对类型错误有判别力则 FAIL。
    A_F32 = [1.5, -2.5, 3.5, -4.5, 5.5, -6.5, 7.5, -8.5,
             9.5, -10.5, 11.5, -12.5, 13.5, -14.5, 15.5, -16.5]
    B_F32 = [10.5, 20.5, -30.5, 40.5, -50.5, 60.5, 70.5, -80.5,
             90.5, -100.5, 110.5, -120.5, 130.5, -140.5, -150.5, 160.5]
    case = {
        "instruction": "madd.ew",
        "fields": {"md": 2, "ms1": 0, "ms2": 1},
        "types": {"m0": F16, "m1": F16, "m2": F16},   # 变异：f32 数据配 f16 类型
        "tiles": {"m0": [f32bits(v) for v in A_F32],
                  "m1": [f32bits(v) for v in B_F32],
                  "m2": [f32bits(7.0)] * 16},
        "expect": {"m2": [f32bits(x + y) for x, y in zip(A_F32, B_F32)],
                   "amestatus": 0},
        "_mutant": {"operator": "C2-dtype-downgrade", "note": "f32 data typed as f16"},
    }
    fn = "mut.C2.madd.ew.f32tof16.json"
    (out / fn).write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
    cases.append(fn)

    # ---- M5 (C3 EpsilonModify)：.x 标量 c=7 变 8 ----
    for inst in XOPS:
        case = base_i32_case(inst)
        case["registers"]["a0"] = 8          # 变异：标量 +1
        case["expect"]["m2"] = expect_of(inst)  # 期望仍是 c=7 的
        case["_mutant"] = {"operator": "C3-scalar-perturb", "from": 7, "to": 8}
        fn = f"mut.C3.{inst}.json"
        (out / fn).write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
        cases.append(fn)

    # ---- M6 (C7 InitModify)：cmov 旧目的值 D_old 全部换样 ----
    # cmov 不覆盖路径必须读出新的 D_old —— 若实现误清零/写 B，检出。
    case = base_i32_case("mcmovge.ew")
    case["tiles"]["m2"] = [0x77] * 16
    a = A_INT
    b = B_INT
    exp = [(y if x >= 0 else 0x77) & MASK32 for x, y in zip(a, b)]
    case["expect"]["m2"] = exp
    case["_mutant"] = {"operator": "C7-dest-init", "note": "D_old 0x33->0x77"}
    fn = "mut.C7.mcmovge.ew.json"
    (out / fn).write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
    cases.append(fn)

    print(f"generated {len(cases)} mutation cases in {out_dir}")
    for c in cases:
        print(" ", c)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "mutation-v2")
