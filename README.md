# Ztt v0.6 R3 指令正确性测试（gem5）

R3 组（19 条逐格整数/浮点算术指令）的指令级正确性测试仓库。
被测对象：OpenXiangShan/AME_gem5 `6677b2c8`（ztt-v0.6-dev HEAD，25.1.1.1-dev）。

## 仓库结构

```
cases/
  dtype/      95 个用例：19 条指令 × 5 种数据类型（i32/u32/f32/f16/bf16）
  boundary/   45 个边界用例：NaN/Inf/上溢/下溢/RNE 舍入/整数回绕/INT_MIN/
              谓词零/.x 无 amestype/NaN 标量
  mutation/   41 个变异体（MutaKernel_v2 方法迁移，全部必须被判 FAIL）
tools/        用例生成器（预期值模型独立实现，不依赖被测工具）
docs/         留档文档（测试方案、结果汇总）
```

## 用例 JSON schema

与 AME_gem5 指南 `guide/isa/case_recipe.py` 完全一致：

```json
{
  "instruction": "madd.ew",
  "fields":   {"md": 2, "ms1": 0, "ms2": 1},
  "types":    {"m0": 2143289888, "m1": 2143289888, "m2": 2143289888},
  "tiles":    {"m0": [16 words], "m1": [...], "m2": [16 words]},
  "expect":   {"m2": [16 words], "amestatus": 0}
}
```

类型描述符（Ztt v0.6 位布局）：i32=0x40000020，u32=0x20，f32=0x20300120，
f16=0x14300110，bf16=0x20300110。

## 运行

```bash
docker exec -it -u zjw ame-env bash
export AME_GEM5=/work/src/AME_gem5
export ZTT_RESULTS=/work/r3-cases/dtype-results   # 换目录测其它批次
cd /work/guide/isa
bash run.sh case /path/to/case.json
```

## 生成器

| 文件 | 用途 |
|---|---|
| `tools/gen_dtype_cases.py` | 19 指令 × 5 类型，预期值按各类型语义独立实现 |
| `tools/gen_boundary_cases.py` | 边界用例（浮点特殊值按 IEEE 规范手写位样） |
| `tools/gen_mutation_cases.py` | MutaKernel_v2 算子的指令级迁移（A1 指令替换 / A3 常量扰动 / C2 类型降级 / C3 标量扰动 / C7 目的初值） |
| `tools/gen_r3_cases.py` | 首测 39 用例（i32 基础+变化+3 边界） |
| `tools/gen_multitype_cases.py` | 多类型对比 12 用例（i32/u32/f32） |

## 变异测试方法（MutaKernel_v2 迁移）

MutaKernel_v2（GPU kernel 源码变异，16 算子 4 类）→ 本仓库指令级映射：

| MutaKernel 算子 | 指令级迁移 | 检验点 |
|---|---|---|
| A1 ArithReplace (+↔-) | madd↔msub、mmax↔mmin、cmovge↔cmovlt、selge↔sellt | 指令译码/语义绑定 |
| A2 RelOpReplace (<↔<=) | A=B 相等点输入 | 比较谓词边界 |
| A3 ConstPerturb (±1) | 预期值单格 +1 | 检查器逐格比对 |
| C2 AccDowngrade (FP32→FP16) | f32 数据配 f16 描述符 | 类型元组校验 |
| C3 EpsilonModify | .x 标量 c±1 | 标量传播路径 |
| C7 InitModify (identity) | cmov 旧目的值换样 | 不覆盖路径保持 |

判杀口径：变异体执行必须 FAIL（存活 = 检查器盲区）。

## 结果

见 `docs/`（随测试完成更新）。
