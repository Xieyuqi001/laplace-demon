# 分层引导模块改造设计文档 (Layered Guidance Design)

> 目标：把现有扁平 eliciting（一次检索 → 批量清单 → 关键词匹配收因子）升级为**分层引导循环**，
> 引导产出 = 一份完整到"最后一个节点（接口 / 特征 / 参数 / 参数值）"的建模方案，用户全程确认、信息无遗漏，
> 供 `schema_formatter` + `command_engine_b` 直接建模。

- 状态：设计稿 v1.0
- 涉及代码：`src/agent/guidance.py`（新增）、`src/agent/state.py`（扩展）、`src/agent/scaffold.py`（改动 eliciting 接入）
- 复用不改动：`schema_formatter.py`、`command_engine_b.py`、`challenge.py`、`tools/*.py`
- 数据依赖：`knowledge_base/structured/*.json`（17 案例的 `bc_schema_mapping` + `scene_tags`）、`knowledge_base/comsol_model_tree.json`

---

## 0. 现状诊断：为什么扁平 eliciting 不够

现有 eliciting 的流程（`scaffold._init_eliciting`）：

1. 以初始描述一次调用 `retrieve_factor_judgments` → 取扁平 `factor` 集合
2. 与用户已提信息对比 → `missing_factors` → 注入 `[ELICIT-MISSING]` 批量清单
3. 用户回答 → 用 `factor_covered_by`（关键词）逐个判定是否覆盖 → 全覆盖后进 verifying

四个结构性缺口：

| # | 缺口 | 后果 |
|---|------|------|
| 1 | **因子即知识，不是模型** | 检索对象是 `expert_judgments[].factor`（物理判断），不是 COMSOL 模型树。产出到不了"接口 / 特征 / 参数 / 参数值"粒度 |
| 2 | **一次性批量清单** | 用户被迫一次性答 N 个因子，无法"边聊边检索"、无法按 COMSOL 建模顺序逐步收敛 |
| 3 | **无分层骨架** | 几何、材料、求解这些维度不在因子集里，B 引擎输出的几何是占位块、材料是注释（见 `command_engine_b._gen_geometry` / `_gen_materials`） |
| 4 | **无关注点锚定** | study_type 靠 LLM 临场猜，没有用案例 `scene_tags.study_type` 做确定性锚定 |

改造方向：**固定分层骨架（6 层 + 整体，顺序 = COMSOL 设置顺序）+ 每层字段清单动态（来自匹配案例的 bc_schema_mapping，到参数级）+ 每层确认循环**。

---

## 1. 分层骨架（代码定义，固定顺序）

骨架顺序固定写在 `guidance.py`，字段清单每层从知识库动态生成。

```python
# src/agent/guidance.py — 骨架常量
LAYERS: tuple[LayerSpec, ...] = (
    LayerSpec(key="overall",   index=0, title="整体模型理解",
              goal="物理域、器件类型、关注点、求解类型"),
    LayerSpec(key="geometry",  index=1, title="几何",
              goal="形状、尺寸、装配关系"),
    LayerSpec(key="physics",   index=2, title="物理场",
              goal="选哪些接口、方程形式、是否需要耦合"),
    LayerSpec(key="material",  index=3, title="材料",
              goal="哪些域什么材料、导入还是自填、参数值"),
    LayerSpec(key="boundary",  index=4, title="边界条件",
              goal="选什么 BC、作用在哪条边界、参数值"),
    LayerSpec(key="solver",    index=5, title="求解",
              goal="稳态/瞬态/频域、关注什么结果、精度"),
)
```

### 1.1 每层对应知识库来源（字段清单的投影规则）

层是"视图"，字段清单从匹配案例的这些位置投影生成：

| 层 | 案例中的来源字段 | 投影到 BC Schema 的落位 |
|----|-----------------|------------------------|
| overall (0) | `scene_tags.{physics_domain, sub_domain, coupling, dimension, study_type, application/medical_application}`、`cross_references.applicable_to_scenarios` | `metadata.tags`、`metadata.description` |
| geometry (1) | `scene_tags.geometry_type`、`scene_tags.dimension`、`bc_template.geometry_bounds`（若存在）、`key_parameters.geometry`（若存在） | `metadata.tags.geometry_type/dimension`（新增可选 `metadata.geometry`） |
| physics (2) | `bc_schema_mapping.physics_interfaces[].{tag, comsol_interface, domain, sub_domain, equation_form}`、`couplings[]` | `physics_interfaces[].{tag, comsol_interface, domain, equation_form}`、`couplings[]` |
| material (3) | `bc_schema_mapping.physics_interfaces[].material_assignments[]`（name / source / parameters） | `physics_interfaces[].material_assignments[]` |
| boundary (4) | `bc_schema_mapping.physics_interfaces[].boundary_conditions[]`（feature_name / mode / parameters / selections）+ `initial_conditions[]` + `domain_conditions[]` | `physics_interfaces[].{boundary_conditions, initial_conditions}` |
| solver (5) | `bc_schema_mapping.global_solver_settings`（study_type / time_settings / frequency_settings / parametric_sweep / solver_sequence_hints / relative_tolerance） | `global_solver_settings` |

**到参数级**：boundary 层的每条 BC，其 `parameters` 字典的每个键（如 `U_avg`、`T0`、`pressure`）就是一条字段清单项；material 层每个物性参数（`k` / `rho` / `Cp` / `epsilonr` / `sigma`）也是一条清单项。

---

## 2. 核心数据结构（`guidance.py`）

```python
# ── 字段清单项（模板中的最小原子）───────────────────────────
@dataclass
class GuidanceField:
    key: str                    # 字段标识，如 "U_avg"、"boundary.inlet.BoundaryCondition"
    label: str                  # 人类可读标签，如 "入口平均流速"
    layer: str                  # 所属层 key
    kind: FieldKind             # mode | value | selection | material_param | free_text
    path: str                   # BC Schema 落位路径，如 "physics_interfaces[0].boundary_conditions[0].parameters.U_avg"
    source_case: str            # 来源案例 case_id（来源标注用）
    example: str                # 示例值
    suggested_value: str        # 保底建议值（来自案例，用户不确定时用它）
    confidence: str             # high / medium / low
    required: bool              # 是否为该特征必填
    unit: str = ""              # 单位（可解析时）
    status: FieldStatus = "pending"   # pending | confirmed | user_value | kb_suggested | skipped

# ── 匹配案例 ───────────────────────────────────────────────
@dataclass
class CaseMatch:
    case_id: str
    score: float
    scene_tags: dict
    bc_schema_mapping: dict      # 完整映射（模板抽取源）

# ── 关注点画像（study_type 锚定的产物）──────────────────────
@dataclass
class FocusProfile:
    study_type: str              # stationary / time_dependent / frequency_transient / parametric
    concern: str                 # 用户关注点原文归类，如 "最终温度" / "温度循环寿命" / "升温过程"
    driver: str                  # 决定 study_type 的触发依据（关键词 / 案例锚定）
    equation_hints: list[str]    # 各接口方程形式提示，如 ["ht: TimeDependent", "em: FrequencyDomain"]
    solver_hint: dict            # 从锚定案例 global_solver_settings 抽取的求解骨架提示

# ── 建模手册骨架（全层一次检索产物，边聊边检索可更新）─────────
@dataclass
class ModelingManual:
    matched_cases: list[CaseMatch]        # 按分排序
    focus: FocusProfile
    fields_by_layer: dict[str, list[GuidanceField]]   # 每层字段清单（模板）
    source_map: dict[str, str]            # field.key -> case_id（来源标注）
    built_at_round: int                   # 构建时的轮次

# ── 单层上下文（状态机每层一个）──────────────────────────────
@dataclass
class LayerContext:
    key: str
    index: int
    fields: list[GuidanceField]           # 本层字段清单
    status: LayerStatus                   # entering | gathering | confirming | done
    pending: list[str]                    # 未确认 field.key（有序队列）
    values: dict[str, str]                # field.key -> 已确认值
    ask_queue: list[str]                  # 本轮待问 field.key（边聊边检索动态更新）
```

`FieldKind` / `FieldStatus` / `LayerStatus` 为枚举（str 子类）。

---

## 3. `guidance.py` 函数签名（模块 API）

```python
# ── 加载与检索 ─────────────────────────────────────────────
def load_cases() -> list[dict]:
    """缓存加载 knowledge_base/structured/*.json（全局缓存，只读一次）。"""

def score_case(case: dict, accumulated: dict) -> float:
    """案例匹配打分。

    accumulated 是累积字段值（field.key -> value），叠加以下信号：
      - scene_tags 各键（physics_domain / sub_domain / study_type / geometry_type / dimension）
        与累积字段的精确/近义词命中（权重最高）
      - 用户原始描述（_initial_input）的 token 命中
      - 边界/接口名（comsol_interface / feature_name）与累积值的命中
    返回 0~100 分。"""

def retrieve_cases(accumulated: dict, top_k: int = 3) -> list[CaseMatch]:
    """按累积信息检索匹配案例（每层进入时 / 每轮对话后调用，边聊边检索）。"""

def extract_fields_for_layer(cases: list[CaseMatch], layer_key: str) -> list[GuidanceField]:
    """从匹配案例的 bc_schema_mapping 抽取该层字段清单（到参数级）。

    规则：按案例得分降序遍历，字段按 key 去重（高分会覆盖低分），
    生成 GuidanceField（含 path / source_case / suggested_value / confidence）。
    这是"模板动态生成"的落地。"""

# ── 关注点识别 ─────────────────────────────────────────────
def detect_focus(user_input: str, cases: list[CaseMatch]) -> FocusProfile:
    """用案例 study_type 锚定求解类型（见 §6 落地表）。"""

# ── 状态机编排 ─────────────────────────────────────────────
def begin_session(state) -> ModelingManual:
    """进入引导会话：detect_focus → 全层一次检索 → build manual → 写入 state.manual。"""

def begin_layer(manual: ModelingManual, layer_key: str) -> LayerContext:
    """进入某层：extract_fields_for_layer → 初始化 LayerContext，pending=全部字段。"""

def next_question(ctx: LayerContext, accumulated: dict) -> str | None:
    """边聊边检索：返回本轮该问的 field.key（None=本层无可问字段）。

    实现：
      - 若累积信息使 retrieve_cases 产生新高分案例 → 更新 fields/pending/ask_queue
      - 取 pending 中第一个字段；若该字段已由累积信息覆盖 → 跳过取下一个
      - 按 COMSOL 依赖顺序（mode 先于其参数、selection 先于值）排列队列"""

def parse_answer(ctx: LayerContext, user_text: str) -> list[FieldFill]:
    """结构化抽取：把用户白话填到字段。

    FieldFill = (field_key, value, unit, source='user_specified')。
    策略：
      - 确定性优先：正则抓"数值+单位"（如 r'([\d.]+)\s*\[?([A-Za-z/\^°]+)\]?'）、
        mode 关键词表（"自然对流"→ConvectiveHeatFlux / ExternalNaturalConvection）、
        边界语义词（"底面"→boundary_selection）
      - 模糊兜底：命中多个候选时按待问字段 label 排序，命中单个直接填
      - 无法抽取 → 返回空，交给大脑组织追问"""

def confirm_layer(ctx: LayerContext, manual: ModelingManual) -> LayerReport:
    """层确认：陈列本层已确认值（含来源标注），用户确认后 status=done。

    LayerReport = {layer, confirmed: [...], kb_suggested: [...], skipped: [...], warnings: [...]}"""

def fallback_suggestion(field: GuidanceField) -> dict:
    """保底：用户说"不知道/你定" → 返回 {value: suggested_value, source: 'agent_inferred',
    evidence: source_case, confidence}。不留空洞。"""

def accumulate_layer(ctx: LayerContext, state) -> None:
    """每层信息写入 SessionState（更新 field_values / field_source / mentioned_factors）。"""

# ── 汇总 ───────────────────────────────────────────────────
def assemble_plan(state) -> dict:
    """全层完成后汇总为到参数级的建模方案（即 BC Schema 实例雏形）。

    逐层把 field_values 按 path 回填到 manual 的结构上，产出：
      - metadata（tags / description / matched_cases / reasoning_summary）
      - physics_interfaces（含真实 material_assignments、initial_conditions）
      - couplings
      - global_solver_settings
      - 新增可选 metadata.geometry（L1 产出的几何参数，B 引擎可读，替换占位块）
    返回给 schema_formatter 校验/补全。"""

def build_guidance_prompt(layer_ctx: LayerContext, state) -> str:
    """生成注入 LLM 的 [LAYER-ELICIT] 系统提示（含当前层目标 + 待问字段 + 来源）。"""
```

---

## 4. `state.py` 需新增的状态字段

在 `SessionState.__init__` 追加（**全部有默认值，向后兼容**，不启用引导时行为不变）：

```python
# ── 分层引导状态 ───────────────────────────────────────────
self.guidance_mode: bool = False              # 分层引导是否启用（未启用则走旧 flat eliciting）
self.guidance_round: int = 0                  # 对话轮次（边聊边检索的节拍器）
self.manual: dict | None = None               # ModelingManual（全层一次检索骨架）
self.focus_profile: dict | None = None        # FocusProfile（关注点识别）
self.current_layer: str | None = None         # 当前层 key（overall/geometry/physics/material/boundary/solver）
self.layer_done: list[str] = []               # 已完成层（先进先出，顺序审计）
self.layer_contexts: dict[str, LayerContext] = {}   # 各层上下文（key -> LayerContext）
self.field_values: dict[str, str] = {}        # field.key -> 已确认值（全局累积，供边聊边检索）
self.field_source: dict[str, dict] = {}       # field.key -> {source_case, confidence, evidence}
self.retrieved_cases: list[dict] = []         # 匹配案例缓存（避免重复 IO）
self.plan_draft: dict | None = None           # assemble_plan 产出的方案雏形
self.layer_confirm_asked: bool = False        # 当前层确认是否已陈列
```

新增方法：

```python
def advance_layer(self) -> bool:
    """当前层 done 后推进到下一层；全部 6 层 done → 返回 True（可进入 verifying）。"""

def current_layer_ctx(self) -> LayerContext | None: ...

def all_layers_done(self) -> bool:
    """layer_done 覆盖全部 LAYERS key（overall+geometry+physics+material+boundary+solver）。"""
```

与旧字段的复用关系：
- `mentioned_factors` 继续用于 `_initial_input` 与 KB 工具检索上下文。
- `retrieved_judgments / retrieved_warnings / magnitude_results` 不变，verifying 阶段继续用。
- `user_choices` 由 `confirm_layer` 每次记录一条决策（`factor=layer.field`，含 challenged/confirmed）。
- 旧 `missing_factors / covered_factors / skipped_factors / elicit_initialized` 在 `guidance_mode=True` 时**不再被 flat eliciting 使用**，但保留字段避免破坏其它引用。

---

## 5. `scaffold.py` 接入改动点

改动集中在 `_run_enhanced` 的 eliciting 分支与 `_init_eliciting`，verifying / converging / output 阶段**保持不动**。

### 5.1 阶段注入分叉

```python
# _run_enhanced，eliciting 分支改为：
if state.stage == "eliciting":
    if state.guidance_mode:
        messages = self._run_guidance(messages, verbose)   # 新增：分层引导状态机
    else:
        if not state.elicit_initialized:
            messages = self._init_eliciting(messages, verbose)  # 旧路径保留（兜底/灰度）
```

### 5.2 新增 `_run_guidance`（引导循环驱动，确定性编排）

```python
def _run_guidance(self, messages, verbose):
    """分层引导每步编排（在调大脑之前执行）：

    1) begin_session（首轮）：detect_focus → retrieve_cases(全层一次) → build_manual → 注入 [LAYER-0] 提示
    2) 当前层 status 机：
       - gathering  → build_guidance_prompt 注入 [LAYER-ELICIT]（本轮待问字段清单 + 来源）
       - confirming → 若 layer_confirm_asked 未发，注入 [LAYER-CONFIRM] 提示（陈列本层确认值）
    3) 返回更新后的 messages（大脑据此组织自然语言提问 / 陈列）"""
```

### 5.3 用户回答处理（eliciting 文字输出后）

在现有"用户输入 → `state.update_mentioned` → 覆盖判定"位置插入：

```python
if state.guidance_mode:
    # 结构化抽取：白话 → 字段值
    ctx = state.current_layer_ctx()
    fills = guidance.parse_answer(ctx, user_input)
    for f in fills:
        state.field_values[f.key] = f.value
        state.field_source[f.key] = {"source_case": ctx.fields[f.key].source_case,
                                     "confidence": ctx.fields[f.key].confidence}
        guidance.mark_field_confirmed(ctx, f.key)
    # 保底：用户"不知道/你定" → KB 建议 + 来源标注
    if Scaffold._is_skip_answer(user_input):
        for key in guidance.pending_fields(ctx):
            sug = guidance.fallback_suggestion(ctx.fields[key])
            state.field_values[key] = sug["value"]
            state.field_source[key] = {"source_case": sug["evidence"], "confidence": sug["confidence"]}
            guidance.mark_field_kb_suggested(ctx, key)
    # 边聊边检索：累积信息更新检索，刷新待问队列
    state.guidance_round += 1
    guidance.refresh_with_retrieval(state, verbose)      # 可能重排 ask_queue / 更新 manual
    # 本层字段全部处理 → 进入 confirming
    if guidance.layer_pending_empty(ctx):
        ctx.status = "confirming"
        state.layer_confirm_asked = False
else:
    # ── 旧 flat eliciting 逻辑（不变）──
    for factor in list(state.missing_factors): ...
```

### 5.4 层确认（文字输出后，confirming 子状态）

仿照现有 converging 的确认交互（`_is_confirmation` / `_is_supplement`）：

```python
if state.guidance_mode and ctx.status == "confirming":
    if Scaffold._is_confirmation(user_input):
        report = guidance.confirm_layer(ctx, state.manual)
        state.layer_done.append(ctx.key)
        state.add_choice(factor=ctx.key, choice="确认", challenged=False, confirmed=True)
        if state.all_layers_done():
            # 全层完成 → 汇总方案 → 进入 verifying（自动验证 + 挑战门控）
            state.plan_draft = guidance.assemble_plan(state)
            state.reset_guidance_to_verifying()          # stage=verifying
            continue
        else:
            guidance.begin_layer(state, next_layer)      # 进入下一层
            continue
    else:
        # 用户补充/修改 → 回到 gathering，把补充值重新解析进本层
        guidance.reopen_layer(ctx)
        continue
```

### 5.5 与 verifying / converging / output 的衔接

- 全层确认后 `assemble_plan` 产出 `state.plan_draft`，**不直接输出**，先走 verifying。
- verifying 阶段沿用 `_run_verification`（反例检索 + 量级验证 + 挑战门控），检索 query 用 `state.plan_draft` 的字段值拼接（比只用 `_initial_input` 覆盖更全），`compute_challenge_level` 不变。
- converging 阶段沿用现有流程：大脑整合方案文本 → `_is_confirmation` 后 `build_bc_schema(plan_text, state)`。此时 `plan_text` 由 `assemble_plan` 的结构 + 大脑文字补叙述；`schema_formatter.build_base_from_state` 已能读到新的 `retrieved_cases` / `field_values`，`matched_cases` 与 `reasoning_summary` 自动带上分层路径。
- **向后兼容**：`guidance_mode=False` 时，整个 scaffold 行为与现状完全一致（旧测试不受影响）。

---

## 6. 关注点识别落地（案例 study_type 锚定）

`detect_focus` 两段式：**关键词初判 → 案例复核锚定**。

```python
# src/agent/guidance.py
_STUDY_TRIGGERS: list[tuple[str, tuple[str, ...]]] = [
    # (study_type, 触发关键词集)
    ("time_dependent",     ("寿命", "循环", "疲劳", "温度循环", "反复", "长期运行",
                            "升温过程", "热响应", "瞬态", "随时间", "多久到", "烧到多少")),
    ("frequency_transient",("微波", "射频", "GHz", "谐振", "频带", "2.45")),
    ("frequency_stationary",("S参数", "回波损耗", "传输系数", "谐振频率")),
    ("stationary",         ("最终温度", "稳态", "平衡温度", "达到稳定", "工作温度",
                            "峰值温度", "热点", "会不会超过", "结温", "最大温度")),
    ("parametric",         ("参数扫描", "扫掠", "对比", "不同", "敏感性", "优化")),
]

def detect_focus(user_input, cases) -> FocusProfile:
    q = user_input.lower()
    # 1) 关键词初判（关注点 → 候选 study_type）
    hits = [st for st, kws in _STUDY_TRIGGERS if any(k in q for k in kws)]
    candidate = hits[0] if hits else "stationary"   # 无命中默认稳态（多数案例如此）
    # 2) 案例复核锚定：取候选 study_type 命中的最高分案例，采纳其完整求解骨架
    anchor = max((c for c in cases
                  if c.scene_tags.get("study_type", "stationary").startswith(candidate.split("_")[0])),
                 key=lambda c: c.score, default=None)
    # 若无直接匹配，允许"同子域"案例的 study_type 作为近邻锚（如 chip→芯片案例组）
    if anchor is None:
        anchor = cases[0] if cases else None
    # 3) 产出画像：study_type 采纳 anchor 的；equation_hints / solver_hint 从 anchor 的
    #    bc_schema_mapping.global_solver_settings 与各接口 equation_form 抽取
    ...
```

要点（"用户说关心寿命 → 温度循环 → 瞬态；关心最终温度 → 稳态"）：

| 用户关注点 | 触发 study_type | 案例锚 | 求解骨架来源 |
|-----------|----------------|--------|-------------|
| "会不会超过 85 度 / 最终温度" | stationary | chip_cooling / heat_sink 组 | 稳态求解 |
| "长期运行会不会坏 / 温度循环" | time_dependent | thermal_contact / 热应力案例 | 时间步 range + 瞬态 |
| "2.45GHz 微波 / 谐振" | frequency_transient | microwave_therapy / dielectric_probe | 频域→瞬态顺序 |
| "扫描不同风速对比" | parametric | backstep / heat_sink 组 | 参数扫描步 |

锚定后，把 `anchor.bc_schema_mapping` 的 `global_solver_settings` 作为 `FocusProfile.solver_hint`，L2/L5 层的字段清单直接继承它（接口方程形式、时间范围、频率、容差），而不是让 LLM 重猜。

---

## 7. 边聊边检索机制

非只检索一次。每轮用户回答后：

```python
def refresh_with_retrieval(state, verbose=False):
    """每轮对话后用累积信息重新检索，指导下一步问什么。"""
    accumulated = dict(state.field_values)
    accumulated["_initial_input"] = state.mentioned_factors.get("_initial_input", "")
    cases = guidance.retrieve_cases(accumulated, top_k=3)
    state.retrieved_cases = cases
    # 若新 top-case 与 manual 的 top-case 不同（信息使匹配漂移）→ 重建 manual
    new_top = cases[0].case_id if cases else None
    if new_top and (state.manual is None or state.manual.matched_cases[0].case_id != new_top):
        state.manual = guidance.build_manual(accumulated)
        # 当前层字段清单按新 manual 刷新（未确认字段保留，新增字段进 pending）
        guidance.refresh_layer(state.current_layer_ctx(), state.manual)
    # 重排当前层 ask_queue（已由新累积信息覆盖的字段跳过）
    ctx = state.current_layer_ctx()
    ctx.ask_queue = guidance.next_question(ctx, accumulated)  # 每次取前 1-3 个
```

- **进层时**：`begin_layer` 用最新 manual 抽取本层字段清单。
- **每轮后**：`refresh_with_retrieval` 重排待问队列，指导大脑下一步问什么。
- 效果示例：用户在第 2 层说"加一个强制风扇" → 累积信息命中 heat_sink_conjugate 组 → 第 4 层边界清单从"自然对流 h=5-10"切换为"入口 Inlet(Velocity) U0in + 出口 Outlet"，来源标注自动更新。

---

## 8. 保底机制（不留空洞）

用户对任一字段说"不知道 / 你帮我定"（复用 `_is_skip_answer` 判据）：

```python
def fallback_suggestion(field: GuidanceField) -> dict:
    """取该字段在来源案例里的值作为建议，标注来源。"""
    return {
        "value": field.suggested_value,          # 来自 case bc_schema_mapping
        "source": "agent_inferred",
        "evidence": f"案例 {field.source_case} 标准设置",
        "confidence": field.confidence,
    }
```

落地规则：
- 该字段记为 `kb_suggested`，`field_source[key]` 写入 `{source_case, confidence, evidence}`，**信息无空洞**。
- 表达时标注"来源：案例 <case_id>，置信度 <high/medium/low>"，用户可随时推翻。
- 若案例本身没给该参数值 → 用 `comsol_model_tree.json` 的该特征默认参数兜底（`status/working` + `parameters`），仍标注 `source=default`。
- 这是"用户不确定时的知识库建议 + 来源标注"的完整闭环，直接产出合法 `annotated_parameter`（`expression` + `source`），schema_formatter / B 引擎无需人工补。

---

## 9. 与 schema_formatter / command_engine_b / 挑战门控的衔接

### 9.1 schema_formatter

- `build_base_from_state` 已能读 `state.retrieved_judgments` 推 `matched_cases`。新增读 `state.field_values` / `state.field_source`，让 `reasoning_summary` 带上"分层路径"（如 `overall: 稳态芯片散热 → boundary: 翅片外壁 h=8(W/m^2*K)[来源 chip_cooling_001]`）。
- `build_bc_schema` 主流程不变。`assemble_plan` 产出的 `plan_draft` 直接作为 extract 失败时的兜底 base，减少对 LLM 写 JSON 的依赖。

### 9.2 command_engine_b

- **现状缺口被补上**：B 引擎的 `_gen_geometry` 目前是占位块、`_gen_materials` 是注释（`warnings`）。分层引导的 L1/L3 产出直接改变这一点：
  - L1 几何参数 → 写入新增可选 `metadata.geometry`（`geometry_type` / `dimension` / `bounds` / `features`），`_gen_geometry` 增加对该键的读取分支，生成真实几何代码（替换占位块）。
  - L3 材料 → `material_assignments[]` 现在有真实 `material.parameters`，`_gen_materials` 从注释升级为可取消注释的赋值代码。
- `validate_schema_complete` 的必填校验（`REQUIRED_PARAMS_BY_FEATURE` / `MODE_DEPENDENT_PARAMS`）不变；分层引导的字段清单恰好按这些必填键生成，**B 引擎校验从"退回 Agent A"转为"一次通过"**。

### 9.3 挑战门控（challenge.py 不变）

- 触发时机从"一次性 verifying"扩展为**每层确认后增量验证**：每层确认时把该层 `field_values` 里可量化的参数喂给 `validate_magnitude`，`compute_challenge_level` 逐层累积 `magnitude_results`。
- 若某层触发 `block`：暂停进入下一层，沿用现有 `REVALIDATION_HINT` 逻辑修正后再进。
- 反例检索：每层确认后对"该层假设"（如"忽略血流"、"仅固体传热"）跑一次 `retrieve_negation_knowledge`，命中 high 级反例就在进入下一层前向用户挑战（复用 `CHALLENGE_HINTS`）。
- 这使挑战门控从"最后一次性把关"升级为"每层即时把关"，更符合"信息无遗漏 + 全程确认"。

---

## 10. 模拟对话示例（分层引导轮次结构）

> 场景：芯片风冷散热。展示关注点锚定（最终温度→稳态）、逐层确认、边聊边检索、保底标注。
> 标记：`[L0]~[L5]`=层，`[检索]`=边聊边检索，`[确认]`=层确认，`[保底]`=KB 建议+来源。

```
用户: 我想模拟一个芯片散热，散热器用空气自然对流，环境 25 度，
      就想看芯片结温最终会不会超过 85 度。

[L0] Agent: 收到。我先确认整体理解（这是第 0 层，之后按 COMSOL 建模顺序逐层细化）：
       - 物理域: 传热 (Heat Transfer in Solids，芯片+散热器)
       - 器件类型: 单芯片 + 翅片散热器
       - 关注点: "最终结温会不会超 85 度" → 关心稳态峰值温度
       - 求解类型: 稳态 stationary
         （依据: 关注"最终温度"；案例库 heat_sink/芯片组均以稳态求解，置信度 high）
       请确认这几点，或补充（比如还关心长期运行的热循环寿命？）。

用户: 确认，稳态就行。芯片发热功率 3W。

[检索] （L0 确认后全层一次检索）→ 命中 chip_cooling_001(91分)、heat_sink_conjugate_001(85)、
       circuit_board_forced_3d_001(78) → 生成建模手册骨架（各层字段清单到参数级）。

[L1] Agent: 第 1 层 几何。依据匹配案例 chip_cooling_001 的字段清单：
       - 几何类型 geometry_type: BGA 芯片 + 铝翅片散热器 (3D)
       - 芯片尺寸: 10×10 mm，厚 1 mm
       - 散热器: 基板厚 5mm、翅片 8 片、高 20mm、厚 1mm、间距 5mm（参考案例默认值，可改）
       - 装配: 芯片与散热器之间 TIM 导热硅脂薄层 0.1mm
       - 边界命名建议: chip_top / tim_layer / fin_surfaces / board_side
       请给出你的几何尺寸（或说"按参考"）。

用户: 芯片 10×10，散热器 30×30 基板 5mm，翅片高 25mm 8片，其余按参考。

[L1确认] Agent: 本层确认:
       geometry_type=BGA+翅片散热器(3D) | 芯片=10×10×1mm | 基板=30×30×5mm |
       翅片=8片 高25mm 厚1mm | TIM=0.1mm | 命名选择=chip_top/tim_layer/fin_surfaces
       来源: chip_cooling_001(尺寸默认), 用户指定(芯片/基板/翅片)。确认？

用户: 确认。

[L2] Agent: 第 2 层 物理场。自然对流 + 只看结温 → 不建流场域，用换热关联式：
       - 接口: HeatTransferInSolids (ht)，域=芯片+TIM+散热器
       - 方程形式: Stationary
       - 耦合: 无（单物理场；不建流体域，故无共轭传热耦合）
       要建完整流场域（共轭传热，更准但更贵）吗？还是用表面换热关联式就行？

用户: 用换热关联式就行，我只要趋势。

[L3] Agent: 第 3 层 材料。字段清单（到参数级）:
       - 芯片: Silicon (自定义: k=130 W/(m·K), rho=2329 kg/m³, Cp=700 J/(kg·K))
       - TIM: 导热硅脂 (自定义: k=3 W/(m·K))
       - 散热器: Al 6061 (内置库或自定义: k=167, rho=2700, Cp=900)
       这些参数用参考值还是你自己填？

用户: 都用参考值吧，TIM 我用 2 的导热系数。

[L3确认] Agent: 芯片 k=130 | TIM k=2(用户改) | 散热器 Al k=167。来源标注如上。确认？

用户: 确认。

[L4] Agent: 第 4 层 边界条件（每类：BC 类型 + 作用边界 + 参数值）:
       1. 芯片热源: HeatSource 域→chip | 功率 3W（你给的）
       2. 散热器外表面: HeatFluxBoundary (ConvectiveHeatFlux)
            作用=fin_surfaces+基板外壁 | h=8 W/(m²·K)(自然对流参考), Text=25°C(环境)
       3. PCB 侧边/底面: ThermalInsulation（默认）
       4. 初始条件: 不需要（稳态）
       请逐项确认；对 2 的 h，你要给具体值吗？

用户: h 我不太确定，你帮我定吧。

[保底] Agent: [来源: 案例 heat_sink_conjugate_001, 置信度 medium] 空气自然对流
       h 典型范围 2~25 W/(m²·K)，取 h=8 W/(m²·K)，Text=25°C。可随时修改。

用户: 可以。

[L4确认] Agent: 芯片热源 3W | 翅片对流 h=8,Text=25 | 其余热绝缘 | 来源标注齐全。确认？

用户: 确认。

[L5] Agent: 第 5 层 求解。依据 chip_cooling_001 锚定:
       - study_type: stationary | 求解器: PARDISO
       - 相对容差: 0.001 | 网格提示: 翅片需薄层/边界层网格，自动网格尺寸 4
       - 关注结果: 最大结温 T_max（全局最大值探针）
       确认？

用户: 确认，帮我再查一下 85 度是不是合理。

[验证] （全层完成 → assemble_plan → 进入 verifying）
       - validate_magnitude("heat_source_power", 3, "W") → ok [0.1,10]
       - validate_magnitude("convection_coefficient", 8, ...) → ok [2,25]
       - retrieve_negation_knowledge("芯片散热 自然对流 仅固体传热") → 无 high 级反例
       挑战等级 accept → 进入 converging。

[汇总] Agent: 完整建模方案已生成（到参数级）:
       ┌ 几何: 芯片 10×10×1 + TIM 0.1 + Al 翅片散热器(基板30×30×5, 翅片8×25×1)
       ├ 物理场: ht=HeatTransferInSolids (Stationary)，无耦合
       ├ 材料: chip=Si(k130) | TIM=硅脂(k2) | sink=Al6061(k167)
       ├ 边界: HeatSource(3W)→chip | ConvectiveHeatFlux(h=8,Text=25)→fin_surfaces |
       │        ThermalInsulation→其余
       └ 求解: stationary, PARDISO, tol=0.001, 关注 T_max
       输入 '确认' 采纳，或补充/修改。
```

该对话展示：关注点锚定（"最终结温"→stationary）、L0 全层检索、逐层字段清单到参数级、每层确认、
边聊边检索（L2 用户选择不建流场 → L4 边界清单相应简化）、保底（h=8 标注来源）、全层完成汇总到验证。

---

## 11. 落地分期建议

| 阶段 | 范围 | 验收 |
|------|------|------|
| P0 骨架 | `guidance.py` 常量 + 数据结构 + `load/retrieve/extract`，state 新增字段 | 单测：`retrieve_cases` 对 chip 场景命中 chip_cooling_001 |
| P1 关注点 | `detect_focus` 关键词表 + 案例锚定 | 单测：寿命→time_dependent、最终温度→stationary |
| P2 单层循环 | `begin_layer / next_question / parse_answer / confirm_layer / fallback`，scaffold 接入 `_run_guidance` | 端到端对话（dry_run）走完 6 层 |
| P3 边聊边检索 | `refresh_with_retrieval` + manual 漂移重建 | 中途改关键词 → 待问队列重排 |
| P4 汇总衔接 | `assemble_plan` + schema_formatter/command_engine_b 读取 `metadata.geometry` 与真实材料 | `generate_script` 无几何占位警告、材料由注释变代码 |

### 风险与对策

- **字段清单过载**：多案例并集可能让单层字段过多 → `pending` 按必填/高置信度优先，每轮 `ask_queue` 只放 1-3 个字段（大脑不会一次问 20 项）。
- **结构化抽取置信度**：白话解析有歧义 → 确定性正则优先，未命中字段交给大脑追问，不强行填错值；抽取的每个值都写入 `field_source`，用户可推翻。
- **边聊边检索的抖动**：累积信息使匹配在案例组间来回漂移 → `refresh_with_retrieval` 只在该层 pending 为空或 top-case 变更时才重建 manual，且保留用户已确认字段（新字段才进 pending）。
- **向后兼容**：`guidance_mode` 默认 False，全部改动在分叉内，旧 68 个测试不受影响；灰度上线可逐场景开启。
