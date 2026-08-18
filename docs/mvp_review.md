# MVP Agent 真实使用复盘（模拟用户 + 真实 API）

> 日期：2026-08-17
> 方法：模拟用户完整使用 MVP Agent（描述 → 建议 → 修改 → 为什么 → 确认），4 个场景，真实 DeepSeek API。
> 场景：芯片散热（知识库覆盖）/ 石墨烯叠层（无覆盖）/ 微波治疗（频域）/ 模糊描述。
> 日志：`scripts/mvp_user_sim.log` + `scripts/mvp_user_sim.stdout.log`

## 结论先行

MVP 架构方向正确（LLM 理解物理 + 代码检索校验 + LLM 整合），核心闭环（理解→检索→建议→BC Schema→B 引擎脚本）全场景跑通、B 引擎 4/4 可交付。但暴露 **1 个阻断问题 + 4 个体验问题**，集中在"LLM 整合的输出稳定性"和"回退路径的可用性"。

## 不足点清单（按优先级）

### P0-1 【阻断】LLM 整合输出超长被截断 → 知识库覆盖好的场景反而整合失败

**现象**：芯片散热场景（知识库 chip_cooling 覆盖最好，本该最佳体验）显示"LLM 整合失败，已回退为知识库字段骨架"，建议是丑陋的裸值列表。模糊描述场景同样失败。

**根因（已实测确认）**：
- 整合 prompt 传**全量** `bc_schema_mapping`（3 接口 ht/spf/rad + 全部 BC 参数），场景1 prompt 达 30913 字符（~8K token）
- LLM 要求输出**完整 6 层建议**（复述所有参数）→ 返回 14375 字符但**被 max_tokens=4096 截断**（不以 `}` 结尾，JSON 解析失败）
- 石墨烯/微波场景为何成功：多数值是 agent_inferred + "待用户提供"，输出短

**本质矛盾**：让 LLM 输出"完整复述所有参数"是 token 浪费且不稳定。LLM 的价值在**整合决策**（选哪个案例方向、哪些参数贴合用户模型、用户特有建议），不在复述知识库已有的值。

### P0-2 【体验】回退路径（字段骨架）不可用：展示丑 + 修改落位失败

**现象**：
- 回退骨架展示：`heat_transfer  [案例 chip_cooling_001 [high]]`——裸值无标签，无法阅读
- 修改循环落位失败：`[修改] 风速 = 0.8m/s（已记录，未落位）`、`环境温度 = 30度` 同样——用户改风速/温度匹配不到字段

**根因**：
- 字段骨架的 GuidanceField 有 `label`（中文标签）但 suggestion 值对象没带 → 展示丢标签
- 修改匹配只查"键名/label 含 target"，而骨架键是 `boundary.ht.Inlet.0.Uav`（英文 key），"风速"匹配不到 → 落位失败
- 对比：整合成功场景（石墨烯）修改正常（`✓ 已消费待确认项`），因为 layers 键是 LLM 起的友好名

### P1-1 【体验】"为什么"解释前缀重复

**现象**：`[为什么] boundary.boundary.ht.HeatSource.0.feature`——层名 `boundary` 重复。
**根因**：回退骨架的字段 key 已带 layer 前缀（`boundary.ht...`），`explain_fields` 又拼 `layer_key.` 前缀。

### P1-2 【体验】意图理解偏差：芯片散热被理解成 layered_stack

**现象**：场景1 用户说"芯片贴在铝散热器上"，`geometry_type = layered_stack`（叠层）——与散热器+翅片几何不符。
**根因**：LLM 无几何信息时的默认猜测，且 missing_info 没提示几何形状。

### P1-3 【B 引擎】微波场景 CoaxialPort 缺 mode → 交付失败

**现象**：`physics_interfaces[0] (tag='emw') boundary_conditions[1] (feature='CoaxialPort'): 缺 mode 选择`。B 引擎 errors=1。
**根因**：案例的 CoaxialPort BC 没带 mode，B 引擎 `MODE_REQUIRED_FEATURES` 含 CoaxialPort 要求 mode。

### P2 【测试脚本】模拟脚本 log/print 混用

**现象**：修改循环的 `print` 进 stdout.log，没进 mvp_user_sim.log（我的观测脚本问题，不影响产品）。

## 修复优化计划

### P0-1 整合稳定性（核心改造）

1. **提高 max_tokens**：Brain config 4096 → 16384（整合输出留足空间）
2. **整合 prompt 压缩**：`case_bc_schemas` 从"全量 json.dumps"改为"每案例精简要点"：
   - 接口列表：`tag | comsol_interface | equation_form | domain`
   - 每接口 BC：`feature_name | type | selections | 关键参数名（前 3 个）+ 值`
   - 大幅减小 prompt → 输出也小 → 不易截断
3. **截断检测兜底**：integrate 解析失败时，检测 content 是否不以 `}` 结尾（截断特征）→ 明确打印"整合输出超长被截断"，而非静默回退（帮助后续诊断）

### P0-2 回退路径可用性

1. **骨架展示带 label**：`suggestion_from_fields` 的值对象加 `label` 字段（GuidanceField.label）→ 展示 `标签 = 值 [来源]`
2. **修改落位用物理量关键词**：`_update_layer_value` 匹配时，target 与字段 key/label 做 `_share_keyword` 共享物理量匹配（复用已有逻辑）→ "风速"能命中 `Uav`（流速）字段；中文 label 存疑时给字段 label 中文别名映射

### P1-3 CoaxialPort mode 补全

- 在 `_ensure_b_required_params` 前，补 mode：对 `MODE_REQUIRED_FEATURES` 特征缺 mode 时，用 guidance `_infer_mode` 逻辑补默认（或案例值），保证脚本可生成

### P1-1 explain 前缀去重

- `explain_fields`：若 key 已以 layer_key 开头则不重复加前缀

### P1-2 几何理解偏差

- Step 1 prompt 强化：geometry_type 无法从描述判断时 → 提示 missing_info 加入"几何形状"，不强行猜测叠层

## 验收

- P0-1：芯片散热场景整合成功（无"回退"警告），建议按 6 层组织、有 label、来源标注完整
- P0-2：芯片散热场景修改"风速改成0.8m/s"落位成功（建议里有 Uav=0.8m/s）
- P1-3：微波场景 B 引擎 errors=0，脚本可生成
- 全部场景重跑 simulate_mvp_user.py，B 引擎 4/4 无 errors，无"整合失败"警告
- 单测：新增截断检测、修改落位（物理量关键词）、label 展示测试

---

# 改造记录（2026-08-17 执行）

## 改造内容（已实现）

按用户确认的方向重构整合层：**LLM 只输出决策框架，知识库标准值由代码填充**。

| 改动 | 文件 | 效果 |
|------|------|------|
| 整合 prompt 从"全量 bc_schema_mapping"→"案例要点"（接口/BC/关键参数名） | prompts.py | prompt 从 ~8K token 降到 ~2K，不浪费 |
| Step 1 加"仿真要素自查清单"软约束（6 维度，缺项进 missing_info，不猜） | prompts.py | LLM 主动提示几何/材料/热源缺项，不再猜"叠层" |
| LLM 只输出决策框架：selected_case + decision + refinements + missing_info | integrate.py | 输出小（不截断），复用代码骨架填充 |
| 代码填充标准值 → layers（骨架带 label + LLM 决策要点段落 + refinements 覆盖） | pipeline.py | 展示有标签、有结构、有来源 |
| 修改落位用物理量关键词匹配（"风速"→Uav） | pipeline.py | 用户改值能落位到建议 |
| `_infer_mode` 补 B 引擎 mode（CoaxialPort→TEM 等） | pipeline.py | 微波场景 B 引擎 errors=0 |
| max_tokens 4096→16384 | config.py | 大型方案输出不截断 |

## 改造后实测（重跑 simulate_mvp_user.py，真实 API）

| 指标 | 改造前 | 改造后 |
|------|--------|--------|
| "整合失败/回退"警告 | 2 场景 | **0** |
| B 引擎 errors | 1 场景(微波) | **4/4 全 0** |
| 微波 study_type | time_dependent(错) | **frequency_transient(对)** |
| 芯片散热 missing_info | 0 项(猜几何) | **3 项(自查清单)** |
| "风速改成0.8m/s" | 未落位 | **✓ 落位** |
| 建议展示 | 裸值无标签 | **有标签+决策要点+来源** |

## 改进后的架构（最终形态）

```
用户描述
  → [LLM] Step 1 理解物理（+仿真要素自查，缺项进 missing_info）
  → [代码] Step 2 检索 top-k 案例
  → [代码] Step 3 字段骨架（标准参数值，带 label）
  → [LLM] Step 4 决策框架（selected_case + decision + refinements + missing_info）★只输出决策
  → [代码] Step 4.5 填充标准值（骨架 + LLM refinements 覆盖 + decision 要点段落）
  → [代码] Step 5 校验（枚举 + 量级 + mode/必填补全 + jsonschema + B 引擎完整度）
  → [代码] Step 6 修改循环（确认 / X改成Y / 为什么 / 重新描述）
```

**LLM 位置最终确认**：只做三件事——入口物理理解、案例取舍决策、个性化调整判断。
标准参数值、校验、落位、补全全由代码处理。这正符合"确定性核心 + LLM 接口（理解与决策缝隙）"的定位。
