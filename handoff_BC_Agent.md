# BC Agent 项目 Handoff 文档

> 编写日期：2026-07-17
> 编写者：Claude Code
> 项目目录：`D:\pycharm\L2Comsol`
> 用户：谢淯琪（XYyydsQ），清华深研院丘陵课题组

---

## 一、概述

BC Agent 是一个面向 COMSOL 有限元仿真的智能辅助系统。它让用户通过自然语言描述物理模型，系统主动挖掘缺失信息、检索专家判断链、推理生成完整可执行的边界条件（BC）配置方案，并能通过 livelink 直接在 COMSOL 中建好模型。

核心定位：**将 COMSOL 案例库中的专家判断依据结构化、可检索、可复用，帮助用户从模糊想法走向可执行的仿真方案**。

---

## 二、预计实现功能

### 完整版本路线（v1.0 ~ v4.0）

| 版本 | 核心问题 | 输入 | 输出 | 关键能力 |
|------|---------|------|------|---------|
| **v1.0** | 设什么？为什么？ | 自然语言描述 | BC 方案 + 引用链 + 假设清单 | 因子判断链 RAG + 对话式缺口发现 |
| **v2.0** | 在哪里设？怎么设？ | v1.0 的 BC 设计 | 操作步骤清单 / Java 脚本 | Modeling Instructions 结构化 + COMSOL 映射 |
| **v3.0** | 能不能自动执行？ | v2.0 的操作步骤 | COMSOL 自动建模、设参数、求解 | MCP 工具调用编排 |
| **v4.0** | 能不能自己优化？ | v3.0 的仿真结果 | 修正后的 BC → 重跑 → 直到收敛 | 结果对比校验 + 自动参数调整 |

### v1.0 目标范围

| 维度 | 范围 |
|------|------|
| 物理场景 | **电子器件仿真**：传热/力学/流体/电磁多物理场 → 见案例库 |
| 输入 | 用户自然语言描述（几何/材料/环境/关注点） |
| 输出 | BC Schema JSON（结构化）+ 引用链 + 假设清单 + 来源标注 |
| 当前状态 | 设计阶段完成 |

### v1.0 明确不做

- 不训练/微调任何模型
- 不直接调用 COMSOL API 执行仿真（v3.0 做）
- 不构建仿真结果校验闭环（v4.0 做）
- 不接入文献自动检索
- 不涉及建模指令 → COMSOL 菜单路径的映射（v2.0 做）

---

## 三、产品设计架构

### 总体架构（A+B 闭环）

```
用户自然语言描述物理模型
        │
        ▼
┌───────────────────────────────────────┐
│         Agent A（对话引擎）            │
│                                       │
│    ┌──────────┐  ┌────────────────┐   │
│    │ Session  │  │  ReAct Engine  │   │
│    │ State    │◄─┤  (Brain +      │   │
│    │ Manager  │  │   Scaffold)    │   │
│    └──────────┘  └───────┬────────┘   │
│                          │            │
│    ┌─────────────────────┴──────────┐ │
│    │  Tools                         │ │
│    │  ① retrieve_factor_judgments   │ │
│    │  ② retrieve_negation_knowledge │ │
│    │  ③ validate_magnitude          │ │
│    │  ④ check_physical_formula      │ │
│    └────────────────────────────────┘ │
└──────────────────┬────────────────────┘
                   │ 输出
                   ▼
┌───────────────────────────────────────┐
│         BC Schema 实例                │
│  (结构化 JSON + 来源标注 + 假设清单)    │
└──────────────────┬────────────────────┘
                   │ 输入
                   ▼
┌───────────────────────────────────────┐
│       Command Engine B（翻译器）       │
│                                       │
│  规则查找表 → 映射 BC → 代码模板填充   │
│  校验必填参数 → 缺失则退回 Agent A     │
│                                       │
│  输出：livelink Python 脚本           │
└──────────────────┬────────────────────┘
                   │ 执行
                   ▼
┌───────────────────────────────────────┐
│        livelink for Python            │
│  (mph.start → 建模 → 求解 → 保存)     │
│               ↓                       │
│        .mph 文件（GUI 可打开）         │
└───────────────────────────────────────┘
```

### 分层详解

#### 1. 知识库三层结构

```
┌──────────────────────────────┐
│  案例判断层（经验）           │
│  knowledge_base/structured/  │
│  来源: COMSOL 案例库 PDF     │
│  内容: 因子-判断-条件-反例    │ ← 专家推理链
│  最小单元: "判断" 非 "案例"   │
├──────────────────────────────┤
│  否定知识层（错误预防）       │
│  knowledge_base/negation/    │
│  来源: 判断链中的反例聚合      │
│  内容: "什么条件下会翻车"     │
├──────────────────────────────┤
│  物理公式层（第一性原理兜底）  │
│  knowledge_base/formulas/    │
│  来源: COMSOL PDE 手册       │
│  内容: 接口 PDE + 无量纲数   │
└──────────────────────────────┘
```

#### 2. BC Schema（核心数据契约）

位于 `schemas/bc_schema.json`，是 Agent A（LLM 推理）和 Command Engine B（确定性翻译）之间的接口标准。

**已覆盖的物理接口：**

| 接口 | 域 | BC 类型数 |
|------|-----|----------|
| HeatTransfer / BioHeat | 传热 / 生物传热 | 8（BioHeat 复用 + 生物热源） |
| SolidMechanics | 固体力学 | 7 |
| LaminarFlow / CreepingFlow / TurbulentFlow | 流体 | 8（湍流变体复用 + 湍流参数） |
| Electrostatics | 静电 | 4 |
| ConductiveMedia | 导电介质 | 6 |
| ElectromagneticWaves | 电磁波/RF | 6 |

**设计的核心原则：**

1. **Agent 做判断，不是做调查** — 参数值由 Agent 自主推断，不追问用户具体数值
2. **透明区分** — 每个参数标注 `source: user_specified / agent_inferred / default`，`agent_inferred` 必填 `evidence` + `confidence`
3. **完整可执行** — `expression` 字段直接存 COMSOL 表达式字符串如 `"37[degC]"`，Command Engine B 可直接调用 `set()`

**参数值的三层标注：**

```json
{
  "T0": {
    "expression": "37[degC]",
    "source": "agent_inferred",
    "evidence": "案例 tumor_ablation_001：组织外壁距热源>2.5倍影响区时固定体温成立",
    "confidence": "high"
  }
}
```

#### 3. Agent A 对话引擎

基于 SessionState 状态机 + 分层引导循环。

> **架构定位（2026-08 更新）**：本项目**不是 LLM 自主决策的 ReAct Agent**，而是
> **"确定性核心 + LLM 交互层"** 混合架构。
> - **决策全在代码**：知识库匹配、状态机、查表、校验、推进
> - **LLM 只做交互**：① 入口缝隙理解 ② 出口翻译展示 ③ 追问时解释
> - 原因：模拟建模决策是**条件/参数匹配的硬性过程**，用代码更可靠、可审计、
>   可测试、不编造；LLM 不可靠（重复展示、追问失控），只适合做语言交互。

**分层引导（6 层 + 整体，顺序 = COMSOL 设置顺序）：**
整体理解 → 几何 → 物理场 → 材料 → 边界条件 → 求解

**每层流程（代码确定性编排）：**
1. 代码检索案例 → 生成建议方案数据（proposal_data，字段值+来源+解释）
2. 代码展示精简建议方案（不靠 LLM 转述）
3. 用户确认/改Y/你帮我定/追问
4. 代码处理：确认→推进，改Y→改字段，追问→调出解释
5. LLM 只在用户追问时解释、或入口缝隙理解时介入

**四个工具：**
| 工具 | 最强场景 | 知识来源 |
|------|---------|---------|
| `retrieve_factor_judgments` | 场景与案例库相似 | 案例判断层 |
| `retrieve_negation_knowledge` | 用户可能在做常见错误 | 否定知识层 |
| `validate_magnitude` | 用户给出了具体数值 | 物理规则库 |
| `check_physical_formula` | 需从第一性原理判断 | 物理公式层 |

#### 4. Command Engine B（待实现）

规则驱动的翻译器。核心逻辑：

```
输入: BC Schema JSON
  ↓
① 读取 physics_interfaces → 确定物理接口
  ↓
② 逐条读 boundary_conditions → 匹配 feature_name
  ↓
③ 查必填参数表 → 校验参数完整性
   ├─ 缺参数 → 报错退回 Agent A
   └─ 完整 → 查找代码模板
  ↓
④ 模板填充 → 生成 Python 脚本
  ↓
⑤ 可选: 直接通过 livelink 执行
```

---

## 四、我已经做过的事情

### 4.1 产品定义与设计文档

| 文件 | 内容 | 状态 |
|------|------|------|
| `PRD.md` | 产品需求文档 | ✅ 最终版 |
| `v1.0-agent-design.md` | v1.0 完整设计方案（含 SessionState、工具、流程示例） | ✅ 最终版 |
| `展示.md` | 项目展示文档（用户视角的使用场景） | ✅ 最终版 |
| `1.0版本.md` | 早期设计思考 | ✅ 历史参考 |
| `过程要点记录.md` | 开发过程中的思考笔记 | ✅ 历史参考 |

### 4.2 BC Schema 正式版

| 文件 | 内容 | 状态 |
|------|------|------|
| `schemas/bc_schema.json` | JSON Schema 定义文件，含完整字段定义、枚举条件验证、2 个完整示例，所有枚举已添加中文标签 | ✅ **已定稿** |

### 4.3 案例库选取

| 文件 | 内容 | 状态 |
|------|------|------|
| `knowledge_base/case_candidates.md` | 20 个案例候选清单，含物理域、耦合类型、PDF 链接 | ✅ 待分训练/测试集 |

**案例总览：** 传热 5 + 力学 5 + 流体 5 + 电磁 5，**16 个多物理场耦合案例**，方向偏向电子器件（PCB/芯片/MEMS/功率模块）

**方向演进：** 初始从医疗传热（3 个已有案例：肿瘤消融/微波治疗/介电探针）转向**电子器件仿真**，利用用户已有的仿真经验。

### 4.4 COMSOL 环境配置与验证

| 文件 | 内容 | 状态 |
|------|------|------|
| `COMSOL_PYTHON_HANDOFF.md` | COMSOL 6.3 + Python 3.9 + mph 完整配置手册 | ✅ 已验证 |
| `mph/*.mph` | 已验证的模型输出（含 `live_demo.mph`） | ✅ 可打开 |

**已确认的 COMSOL 模块（全模块授权）：**

```
HeatTransfer, BioHeat, SolidMechanics, Shell, Truss,
MultibodyDynamics, LaminarFlow, TurbulentFlowkeps, 
TurbulentFlowSST, CreepingFlow, Electrostatics, 
ConductiveMedia, ElectricCurrentsShell, InductionCurrents,
MagneticFieldFormulation, MagneticFieldsCurrentsOnly,
RotatingMachineryMagnetic, ElectromagneticWaves, 
ElectromagneticWavesFrequencyDomain, ElectromagneticWavesTransient,
ElectromagneticWavesBeamEnvelopes, MovingMesh (ALE),
PressureAcoustics, Plasma, ReactionEng, DilutedSpecies,
SurfaceToSurfaceRadiation, ...
```

### 4.5 模型树枚举

| 文件 | 内容 | 状态 |
|------|------|------|
| `scripts/enumerate_model_tree.py` | v1 枚举脚本（覆盖 4 个接口） | 已跑通 |
| `scripts/enumerate_model_tree_v2.py` | v2 用正确的 `param()` 方法读参数 | 已跑通 |
| `scripts/diagnose_comsol_api.py` | API 方法诊断 | 已跑通 |
| `scripts/check_modules.py` | 模块检查 | 已跑通 |
| `scripts/enumerate_rf_features.py` | RF 模块 BC 枚举 | 已跑通 |
| `scripts/enumerate_new_interfaces.py` | BioHeat/ConductiveMedia/TurbulentFlowkeps/ElectromagneticWaves 枚举 | 已跑通 |
| `knowledge_base/comsol_model_tree.json` | 枚举结果（含各 BC 的参数列表） | ✅ 已保存 |

### 4.6 现有代码资产

| 文件 | 作用 | 状态 |
|------|------|------|
| `src/agent/brain.py` | LLM 调用封装 | ✅ 可用 |
| `src/agent/scaffold.py` | ReAct 循环驱动 | ✅ 可用 |
| `src/agent/tool_base.py` | 工具基类 | ✅ 可用 |
| `src/agent/config.py` | API 配置 | ✅ 可用 |
| `src/agent/main.py` | 入口 | ✅ 可用（需改造接入 SessionState） |
| `src/agent/tools/kb_search.py` | 知识库检索 | ❌ 缺失 |
| `src/agent/tools/web_search.py` | 网络搜索 | ✅ 可用 |
| `carrier.py` | 搬运工 pipeline | ✅ 可用 |
| `src/carrier_agent/` | 搬运工模块（extract_text, kb, deep_read） | ✅ 可用 |

### 4.7 已有知识库数据

| 文件 | 内容 | 状态 |
|------|------|------|
| `knowledge_base/structured/02_tumor_ablation.json` | 肝肿瘤射频消融（12 条判断链） | ✅ 高质量 |
| `knowledge_base/structured/03_microwave_therapy.json` | 微波治疗（9 条判断链） | ✅ 可用 |
| `knowledge_base/structured/04_dielectric_probe.json` | 介电探针皮肤诊断（10 条判断链） | ✅ 可用 |
| `knowledge_base/raw_text/` | PDF 原始文本 | ✅ 有 4 个文件 |
| `knowledge_base/deep_reading/dielectric_probe_augmentation.md` | 深度阅读补充 | ✅ 有 |

---

## 五、待办事项

### 优先级 P0（定稿与启动）

- [x] BC Schema 加中文标签（`label_cn`）后定稿
- [x] 20 个案例分训练集/测试集
- [x] 选定第一个案例（chip_cooling）进行搬运工处理（按新 Schema 格式）
- [x] 补充新接口（BioHeat、ConductiveMedia、TurbulentFlow、ElectromagneticWaves）的 BC 枚举到 Schema

### 优先级 P1（搬运工）

- [x] 对新接口补充枚举脚本 → 扩展 `comsol_model_tree.json`
- [x] 搬运工处理第 1 个训练集案例（chip_cooling → 结构化 JSON）
- [x] 搬运工处理剩余 13 个训练集案例（全部 14 例训练集完成结构化）
- [ ] 将旧 3 个案例的 `bc_template` 映射到新 Schema 格式

### 优先级 P2（Agent A 核心）

- [ ] 实现 `SessionState`（对话状态管理器）
- [ ] 实现 `kb_search.py`（知识库检索工具）
- [ ] 构建否定知识索引（从已有案例的 `not_applicable_when` 聚合）
- [ ] 实现 `retrieve_factor_judgments` 工具
- [ ] 实现 `retrieve_negation_knowledge` 工具
- [ ] 搭建 Scaffold + SessionState 集成（多轮追问循环）

### 优先级 P3（验证与演示）

- [ ] 实现 `validate_magnitude`（物理量级校验规则）
- [ ] 实现 BC JSON 格式器（输出 + 假设清单 + 引用链）
- [ ] 实现 Command Engine B 基本版（查表+模板填充）
- [ ] 端到端验证：Agent A → Schema → B → livelink → .mph
- [ ] 写一份 Demo 脚本

### 优先级 P4（扩展）

- [ ] 实现 `check_physical_formula`（物理公式层检索）
- [ ] Command Engine B 的必填参数校验与退回机制
- [ ] 物理公式层建库（COMSOL PDE 公式结构化入库）
- [ ] 用户纠错闭环（用户反馈 → 修正知识库）

---

## 六、关键技术决策记录

| 决策 | 结论 | 原因 |
|------|------|------|
| 架构形态 | **确定性核心 + LLM 交互层**（非 ReAct Agent） | 模拟决策是硬性匹配，代码更可靠可审计；LLM 只做语言交互 |
| LLM 定位 | ① 入口缝隙理解 ② 出口翻译展示 ③ 追问解释 | LLM 决策不可靠（重复展示/追问失控），只做语言不可替代处 |
| 决策归属 | 全在代码（匹配/状态机/查表/校验/推进） | 可测试、可审计、不编造；知识库给锚点 |
| 入口触发 | 规则优先，规则解析失败才 LLM 兜底 | 80% 规则可解，LLM 只兜语义缝隙，省 token + 可控 |
| 分层引导 | 6 层 + 整体（COMSOL 设置顺序） | 引导产出 = 建模手册信息，逐层确认无遗漏 |
| 知识库单元粒度 | 按"判断"非"案例" | 按因子匹配，在新场景中组合多个判断形成建议 |
| value 表达方式 | COMSOL 表达式字符串如 `"37[degC]"` | 直接对应 Java API `set()` 方法，无需转换 |
| condition_type 枚举 | 先按物理域缩窄再枚举各域 BC 类型 | 避免穷举全部几百种 BC，每域 ~5-10 种 |
| 方向 | 电子器件仿真（非医疗/生物） | 用户经验 + 本地模块支持度 |
| version 边界压缩 | A+B 闭环（对话 → Schema → 命令翻译 → 执行）| 不再严格按 v1.0/v2.0/v3.0 分界，一个闭环内完成 |

---

## 七、文件地图

```
D:\pycharm\L2Comsol\
├── PRD.md                              # 产品需求文档
├── v1.0-agent-design.md                # v1.0 完整设计方案
├── 展示.md                              # 项目展示文档
├── 1.0版本.md                           # 早期设计
├── 过程要点记录.md                       # 思考记录
├── COMSOL_PYTHON_HANDOFF.md            # COMSOL + livelink 配置手册
├── handoff_BC_Agent.md                 # 【本次】Handoff 文档
│
├── schemas/
│   └── bc_schema.json                  # BC Schema 正式版（待定稿）
│
├── knowledge_base/
│   ├── structured/                     # 已有案例 JSON
│   │   ├── 02_tumor_ablation.json
│   │   ├── 03_microwave_therapy.json
│   │   └── 04_dielectric_probe.json
│   ├── raw_text/                       # PDF 原始文本
│   ├── deep_reading/                   # 深度阅读补充
│   ├── comsol_model_tree.json          # 模型树枚举结果
│   └── case_candidates.md              # 20 案例候选清单
│
├── scripts/                            # 枚举脚本
│   ├── enumerate_model_tree.py
│   ├── enumerate_model_tree_v2.py
│   ├── enumerate_rf_features.py
│   ├── diagnose_comsol_api.py
│   ├── diagnose_comsol_api_v2.py
│   ├── check_modules.py
│   └── verify_names_final.py
│
├── src/
│   ├── agent/                          # Agent 核心代码
│   │   ├── main.py                     # 入口
│   │   ├── brain.py                    # LLM 封装
│   │   ├── scaffold.py                 # ReAct 循环
│   │   ├── tool_base.py                # 工具基类
│   │   ├── config.py                   # 配置
│   │   ├── demo_no_api.py              # 无 API 演示
│   │   └── tools/
│   │       ├── kb_search.py            # 缺失
│   │       └── web_search.py           # 可用
│   └── carrier_agent/                  # 搬运工模块
│       ├── extract_text.py             # PDF 文本提取
│       ├── kb.py                       # 知识库构建
│       └── deep_read.py               # 深度阅读
│
└── mph/                                # 模型输出目录
    └── live_demo.mph                   # 已验证的模型
```
