# MVP Agent（单轮产出 + 轻量修改）— 参赛版

> 分支：`agent-mvp`（main 保持旧架构稳定版）
> 定位：自然语言模型描述 → 一份能建模的 BC 建议 + 可交 Command Engine B 的 BC Schema

## 为什么做（对比旧架构的缺陷）

真实对话暴露旧架构三个核心缺陷（[dialog_analysis_round3.md](docs/dialog_analysis_round3.md)）：

1. **问句没被回答**：意图 4 类硬判定（answer/confirm/modify/unsure）没有"询问"类
2. **场景理解是模板**：prompt 里写死"散热器"示例 + 缺对话上下文 → 输出预设归因
3. **案例匹配不贴切**：纯 token 打分分不清物理机制，用户叠层模型被套"圆柱翅片散热器"

**诊断**：代码该理解人的地方（意图/物理）写死了，LLM 该思考的地方（物理理解/整合）没发挥。

## 架构：确定性核心 + LLM 两处缝隙

```
用户输入
  → [LLM] Step 1 理解：以 COMSOL 专家身份理解物理 → 结构化意图 + 检索方向词
  → [代码] Step 2 检索：方向词 → 知识库 top-k 案例（复用 score_case）
  → [代码] Step 3 骨架：detect_focus + 6 层字段建议（复用 extract_fields_for_layer）
  → [LLM] Step 4 整合：读 top-k 案例 bc_schema_mapping → 按 6 层组织建模建议
                        （每字段标注 source_case / agent_inferred / user_specified）
  → [代码] Step 5 校验：枚举 + 量级（validate_magnitude）+ jsonschema + B 引擎完整度
  → [代码] Step 6 输出：精简建议 + BC Schema + livelink 脚本
                         修改循环：确认 / X改成Y / 为什么 / 重新描述
```

**分工**：LLM 负责"理解人"（入口物理理解 + 案例整合）；代码负责"物理决策"（知识库是事实锚点、层级结构是输出框架、校验链拦截幻觉）。

## 幻觉防护（硬约束）

- Step 4 prompt 要求每个字段 `source_case` 必须来自检索 top-k 案例
- 代码 `_normalize_leaves` 递归校验：`source_case` 不在 top-k → 降级 `agent_inferred`，confidence 上限 medium
- 无案例依据（如石墨烯各向异性）→ `agent_inferred + evidence`，用户在建议里可看到"推理：…"来源标注
- 坏 JSON → 回退代码侧字段骨架（不崩溃）

## 文件结构

```
src/agent/mvp/
  __init__.py          # 空
  prompts.py           # 6层骨架序列化 + 案例索引 + 理解/整合两段 prompt
  understand.py        # Step 1：ModelingIntent + JSON 容错 + 枚举归一化 + detect_focus 双保险
  integrate.py         # Step 4：LayeredSuggestion + 来源标注硬约束 + 回退
  pipeline.py          # 主流程：检索/骨架/校验/BC Schema 构建/修改循环
src/agent/mvp_main.py  # CLI 入口
src/agent/test_mvp.py  # 17 个单测
```

复用不改：`guidance.py`（纯函数）、`schema_formatter.py`、`command_engine_b.py`、`tools/*`。

## 使用

```
python -m src.agent.mvp_main [--dry-run] [--script <dir>]
python -m src.agent.mvp_main "模型描述" --script mvp_output
```

修改循环指令：
- `确认` → 输出最终 BC Schema +（--script 时）livelink 脚本
- `X改成Y`（如"热源功率改成3W"）→ 更新建议 + 消费缺失项 + 重建 BC Schema
- `为什么` → 解释每字段依据与来源
- `重新描述` → 重新理解

## 实测验证（真实 LLM，石墨烯叠层场景）

| 验证点 | 结果 |
|--------|------|
| Step 1 理解 | sub_domain=**anisotropic_conduction**、study_type=**time_dependent**、geometry=**layered_stack**（旧架构全错）|
| Step 2 检索 | top 案例含 thermal_contact / chip_cooling |
| Step 4 整合 | 6 层全部生成；physics 识别各向异性 kxx/kyy/kzz；material 给出石墨烯面内 ~2000-5000、垂直 ~10-100 W/(m·K) |
| 来源标注 | 案例有依据→kb+case_id；无→agent_inferred+evidence+medium；用户给→user_specified |
| Step 5 校验 | B 引擎完整度通过；必填参数自动补全 |
| 修改循环 | "热源功率改成3W" → 消费缺失项 + BC Schema 重建 |
| B 引擎脚本 | `study().create("time","Time")` 瞬态 study，range(0,15,600) |

## 已知边界

- **BC Schema 可执行层 = top-1 案例 base**：知识库无用户方向时（如石墨烯），脚本结构来自最接近案例，
  用户可见 LLM 建议中 `agent_inferred` 标注的推理值并自行修改。这是"知识库覆盖 + 案例质量"问题，
  不是代码问题；补案例方向后自动改善。
- **jsonschema 严格校验降级为 warning**：知识库 feature_name（HeatSource/HeatFlux/ThermalContact）
  与 schema 枚举（BoundaryHeatSource/HeatFluxBoundary…）命名脱节，B 引擎两者都认（能跑）。
  后续可统一知识库命名到 schema 枚举。
- solver_sequence_hints 来自案例 base，study_type 已正确覆盖（脚本按 study_type 生成）。
