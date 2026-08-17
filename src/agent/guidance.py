"""
分层引导核心模块 (Layered Guidance)
=====================================
把旧的扁平 eliciting（一次检索 → 批量清单 → 关键词匹配收因子）升级为
**分层引导循环**：

  - 固定分层骨架（6 层 + 整体，顺序 = COMSOL 设置顺序）
  - 每层进入时从匹配案例的 `bc_schema_mapping` 动态生成该层字段清单（到参数级）
  - 对话引导：用户白话 → 结构化字段（`parse_answer`）
  - 每层确认：用户确认一层再进下一层（`confirm_layer`）
  - 关注点识别：用知识库 `scene_tags.study_type` 做确定性锚定（`detect_focus`）
  - 边聊边检索：每轮对话后用累积信息重新检索（`refresh_with_retrieval`）
  - 保底：用户"不知道/你定" → 知识库建议 + 来源标注（`fallback_suggestion`）
  - 汇总：`assemble_plan` 产出到参数级的建模方案（BC Schema 雏形，供 B 引擎）

入口场景理解（缝隙 → LLM 推断物理方向，而非填字段）：
  - 规则解析为空、字段抽取也填不上（如"加了散热器还是烫"）→
    `llm_scene_understanding` 推断物理方向：physical_clues（该是什么问题）/
    suggested_questions（该追问什么）/ case_direction（该查什么案例）。
  - 与 `llm_extract_fill` 分工：能填字段就填（extract），填不了就理解方向（scene）。
  - 方向词经 `retrieve_cases_by_direction` 补充检索；线索/追问由 scaffold 消费
    （记录 state、生成追问、刷新案例）。

纯逻辑模块，不 import scaffold / state（只鸭子类型访问 state 属性），避免循环依赖。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

_KB_DIR = Path(__file__).resolve().parent.parent.parent / "knowledge_base" / "structured"
_MODEL_TREE_PATH = Path(__file__).resolve().parent.parent.parent / "knowledge_base" / "comsol_model_tree.json"

# ── 枚举 ─────────────────────────────────────────────────

class FieldKind(str, Enum):
    MODE = "mode"
    VALUE = "value"
    SELECTION = "selection"
    MATERIAL_PARAM = "material_param"
    FREE_TEXT = "free_text"


class FieldStatus(str, Enum):
    PENDING = "pending"
    CONFIRMED = "confirmed"
    USER_VALUE = "user_value"
    KB_SUGGESTED = "kb_suggested"
    SKIPPED = "skipped"


class LayerStatus(str, Enum):
    ENTERING = "entering"
    GATHERING = "gathering"
    CONFIRMING = "confirming"
    DONE = "done"


# ── 分层骨架 (固定顺序) ──────────────────────────────────

@dataclass(frozen=True)
class LayerSpec:
    key: str
    index: int
    title: str
    goal: str


LAYERS: tuple[LayerSpec, ...] = (
    LayerSpec(key="overall", index=0, title="整体模型理解",
              goal="物理域、器件类型、关注点、求解类型"),
    LayerSpec(key="geometry", index=1, title="几何",
              goal="形状、尺寸、装配关系"),
    LayerSpec(key="physics", index=2, title="物理场",
              goal="选哪些接口、方程形式、是否需要耦合"),
    LayerSpec(key="material", index=3, title="材料",
              goal="哪些域什么材料、导入还是自填、参数值"),
    LayerSpec(key="boundary", index=4, title="边界条件",
              goal="选什么 BC、作用在哪条边界、参数值"),
    LayerSpec(key="solver", index=5, title="求解",
              goal="稳态/瞬态/频域、关注什么结果、精度"),
)

LAYER_KEYS: list[str] = [ls.key for ls in LAYERS]
LAYER_INDEX: dict[str, int] = {ls.key: ls.index for ls in LAYERS}
LAYER_SPEC: dict[str, LayerSpec] = {ls.key: ls for ls in LAYERS}


# ── 数据结构 ─────────────────────────────────────────────

@dataclass
class GuidanceField:
    """字段清单项（模板中的最小原子）。"""
    key: str
    label: str
    layer: str
    kind: FieldKind
    path: str                     # BC Schema 落位路径
    source_case: str              # 来源案例 case_id
    example: str = ""
    suggested_value: str = ""     # 保底建议值（来自案例）
    confidence: str = "medium"
    required: bool = False
    unit: str = ""
    status: FieldStatus = FieldStatus.PENDING


@dataclass
class CaseMatch:
    case_id: str
    score: float
    scene_tags: dict
    bc_schema_mapping: dict
    raw: dict = field(default_factory=dict)


@dataclass
class FocusProfile:
    study_type: str
    concern: str
    driver: str
    equation_hints: list = field(default_factory=list)
    solver_hint: dict = field(default_factory=dict)


@dataclass
class ModelingManual:
    matched_cases: list = field(default_factory=list)
    focus: FocusProfile | None = None
    fields_by_layer: dict = field(default_factory=dict)
    source_map: dict = field(default_factory=dict)
    built_at_round: int = 0


@dataclass
class LayerContext:
    key: str
    index: int
    fields: list = field(default_factory=list)
    status: LayerStatus = LayerStatus.GATHERING
    pending: list = field(default_factory=list)
    values: dict = field(default_factory=dict)
    ask_queue: list = field(default_factory=list)
    title: str = ""
    goal: str = ""
    # 该层"建议方案"是否已呈现给用户（begin_layer 新建时重置为 False）。
    # _run_guidance 首次走 gathering 用 entry=True（呈现建议方案），之后用 entry=False。
    proposal_shown: bool = False

    def __post_init__(self):
        self.field_map: dict = {f.key: f for f in self.fields}
        if not self.pending:
            self.pending = [f.key for f in self.fields]
        spec = LAYER_SPEC.get(self.key)
        if spec:
            self.title = spec.title
            self.goal = spec.goal
        else:
            self.index = LAYER_INDEX.get(self.key, 0)


@dataclass
class FieldFill:
    key: str
    value: str
    unit: str = ""
    source: str = "user_specified"


@dataclass
class FillResult:
    """结构化抽取/归位的结果（parse_answer / llm_extract_fill 的返回结构）。

    fills:          抽到的字段填充（list[FieldFill]；llm_extract_fill 里为
                    list[dict{field_key, value}]）
    layer_hint:      用户回答主要属于哪一层（None=当前层）
    intent:          answer | confirm | modify | unsure
    confirm_fields:  用户在确认哪些字段（field key）
    physical_clues / suggested_questions / case_direction:
                    入口场景理解（缝隙时 LLM 推断物理方向）：字段抽不上时给
                    物理解释、该追问什么、该补充检索什么方向词（默认空 list）。
    """
    fills: list = field(default_factory=list)
    layer_hint: str | None = None
    intent: str = "answer"
    confirm_fields: list = field(default_factory=list)
    # 入口场景理解（缝隙时 LLM 推断物理方向，替代/补充字段抽取）：
    # 规则解析空且字段抽取也填不上时，LLM 给出物理方向而非字段值。
    physical_clues: list = field(default_factory=list)          # ["可能是接触热阻问题", ...]
    suggested_questions: list = field(default_factory=list)     # 该追问什么（引导转向）
    case_direction: list = field(default_factory=list)          # 该查什么案例（补充检索方向词）


@dataclass
class LayerReport:
    layer: str
    confirmed: list = field(default_factory=list)
    kb_suggested: list = field(default_factory=list)
    skipped: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


# ── 案例加载 (全局缓存, 只读一次) ─────────────────────────

_CASES_CACHE: list[dict] | None = None
_CASE_TEXT_CACHE: dict[str, str] = {}


def load_cases() -> list[dict]:
    """缓存加载 knowledge_base/structured/*.json（全局缓存，只读一次）。"""
    global _CASES_CACHE
    if _CASES_CACHE is not None:
        return _CASES_CACHE
    cases: list[dict] = []
    for fpath in sorted(_KB_DIR.glob("*.json")):
        try:
            with open(fpath, "r", encoding="utf-8") as fp:
                cases.append(json.load(fp))
        except (json.JSONDecodeError, IOError):
            continue
    _CASES_CACHE = cases
    return cases


# ── 分词 (与 factor_retrieve 同风格) ──────────────────────

_SKIP_CHARS = set("的了是在用和或与为等可以对此之其及被由入于到不也还但如从将把对")


def _tokenize(text: str) -> tuple[list[str], list[str]]:
    """拆分出英文词元 + 有意义的汉字（用于跨中英文匹配）。"""
    tokens: list[str] = []
    for seg in (text or "").split():
        cur = ""
        for ch in seg:
            if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
                cur += ch
            else:
                if cur:
                    tokens.append(cur.lower())
                    cur = ""
        if cur:
            tokens.append(cur.lower())
    chinese = [ch for ch in (text or "") if "一" <= ch <= "鿿" and ch not in _SKIP_CHARS]
    return tokens, chinese


def _case_text(case: dict) -> str:
    """构建案例的可检索文本（缓存）。"""
    cid = case.get("case_id") or "?"
    if cid in _CASE_TEXT_CACHE:
        return _CASE_TEXT_CACHE[cid]
    parts: list[str] = []
    st = case.get("scene_tags", {})
    if isinstance(st, dict):
        parts.extend(str(v) for v in st.values())
    parts.append(str(case.get("source", {}).get("application_library_path", "")))
    for j in case.get("expert_judgments", []):
        for k in ("factor", "judgment", "evidence_original", "evidence_inferred",
                  "implication", "applicability_condition"):
            parts.append(str(j.get(k, "")))
        for na in j.get("not_applicable_when", []):
            parts.append(str(na))
        for alt in j.get("alternative_suggestions", []):
            if isinstance(alt, dict):
                parts.append(str(alt.get("scenario", "")) + " " + str(alt.get("suggestion", "")))
    mapping = case.get("bc_schema_mapping", {})
    for pi in mapping.get("physics_interfaces", []):
        parts.append(str(pi.get("comsol_interface", "")))
        parts.append(str(pi.get("domain", "")))
        parts.append(str(pi.get("sub_domain", "")))
        for bc in pi.get("boundary_conditions", []):
            parts.append(str(bc.get("feature_name", "")))
            parts.append(str(bc.get("label_cn", "")))
    for ref in case.get("cross_references", {}).get("applicable_to_scenarios", []):
        parts.append(str(ref))
    kp = case.get("key_parameters", {})
    if isinstance(kp, dict):
        for _k, v in kp.items():
            if isinstance(v, dict):
                parts.append(str(v.get("description", "")) + " " + str(v.get("value", "")))
            else:
                parts.append(f"{_k} {v}")
    text = " ".join(p for p in parts if p).lower()
    _CASE_TEXT_CACHE[cid] = text
    return text


# ── 案例匹配打分 ─────────────────────────────────────────

# 中文场景词 → 案例英文应用/几何关键词 (跨中英文桥，给匹配加分)
_APPLICATION_BRIDGE: dict[str, tuple[str, ...]] = {
    "芯片": ("chip", "electronic", "board", "package", "heat_sink"),
    "散热": ("heat_sink", "cooling", "chip"),
    "风扇": ("fan", "forced", "heat_sink"),
    "微波": ("microwave", "rf", "antenna", "coaxial"),
    "射频": ("rf", "radio", "microwave"),
    "皮肤": ("skin", "tissue", "bioheat"),
    "肿瘤": ("tumor", "ablation"),
    "肝脏": ("liver", "tumor"),
    "热敷": ("skin", "heat_patch", "thermal"),
    "消融": ("ablation", "tumor"),
    "电容": ("capacitor",),
    "线圈": ("coil", "inductor"),
    "管道": ("channel", "microchannel", "backstep"),
    "台阶": ("backstep",),
    "汇流": ("busbar",),
    "支架": ("bracket",),
    "水冷": ("water", "microchannel", "cooling"),
    "微通道": ("microchannel",),
    "悬臂": ("cantilever", "mems"),
    "电感": ("coil", "inductor", "magnetostatic"),
    "传感器": ("mems", "actuator", "sensor"),
    "执行器": ("actuator", "mems"),
    "压电": ("piezo", "actuator"),
}


def score_case(case: dict, accumulated: dict) -> float:
    """案例匹配打分（0~100）。

    accumulated 是累积字段值（field.key -> value），叠加以下信号：
      - 用户原始描述 / 对话记录的 token 命中（_initial_input / _conversation）
      - 各字段值（含场景标签、接口名、特征名、参数名）的 token 命中
      - 中文场景词 → 案例英文应用/几何关键词的跨语言桥（如"芯片"→chip/heat_sink）
    按"去重命中 token 数"计分，避免多值重复加分。
    """
    text = _case_text(case)
    if not text:
        return 0.0
    score = 0.0
    seen: set[str] = set()
    for k, v in (accumulated or {}).items():
        if not v:
            continue
        s = str(v).strip().lower()
        if not s:
            continue
        if s in text:
            score += 20
            seen.add(s)
        tks, chin = _tokenize(s)
        for t in tks:
            if t and t not in seen and t in text:
                seen.add(t)
                score += 3
        for ch in chin:
            if ch not in seen and ch in text:
                seen.add(ch)
                score += 1
        # 跨语言桥：中文场景词出现 → 对应英文关键词命中案例 → 加分
        for cn_word, en_kws in _APPLICATION_BRIDGE.items():
            if cn_word not in s:
                continue
            for ek in en_kws:
                if ek not in seen and ek in text:
                    seen.add(ek)
                    score += 4
    # 领域锚定：已确认的 overall 层字段给匹配案例加分 / 不匹配案例减分，
    # 避免通用词（热/温度/表面）把案例组带跑（如皮肤生物传热 ↔ 芯片散热）。
    score += _domain_anchor_bonus(case, accumulated)
    return max(0.0, min(500.0, float(score)))


# bc_schema domain 枚举别名规范化 (个别历史 KB 案例用单数 'electromagnetic',
# 而 schemas/bc_schema.json 的枚举是 'electromagnetics' → 提取时归一)
_DOMAIN_ALIASES = {
    "electromagnetic": "electromagnetics",
}


def _normalize_domain(val) -> str:
    return _DOMAIN_ALIASES.get(str(val or "").strip(), str(val or "").strip())


def _domain_family(val) -> str:
    v = str(val or "").lower()
    if any(k in v for k in ("bioheat", "thermal", "heat", "cooling", "contact_resistance",
                            "conjugate", "nonisothermal")):
        return "heat_transfer"
    if any(k in v for k in ("fluid", "flow", "channel", "laminar", "internal_flow",
                            "microfluid")):
        return "fluid_dynamics"
    if any(k in v for k in ("structural", "stress", "mems", "actuator", "cantilever",
                            "thermal_stress")):
        return "structural_mechanics"
    if any(k in v for k in ("electro", "magnet", "capacitor", "rf", "microwave",
                            "joule", "induction", "piezo")):
        return "electromagnetics"
    return v


def _domain_anchor_bonus(case: dict, accumulated: dict) -> float:
    """已确认的 overall 领域字段 → 匹配加分 / 明显不同领域减分。"""
    bonus = 0.0
    st = case.get("scene_tags", {})
    sub = accumulated.get("overall.sub_domain")
    if sub:
        case_sub = str(st.get("sub_domain", "") or "")
        if case_sub == str(sub):
            bonus += 40
        elif case_sub and _domain_family(case_sub) == _domain_family(sub):
            bonus += 15
        elif case_sub:
            bonus -= 25
    dom = accumulated.get("overall.physics_domain")
    if dom:
        case_dom = str(st.get("physics_domain", "") or "")
        if case_dom and case_dom == str(dom):
            bonus += 12
        elif case_dom and case_dom != str(dom) and _domain_family(case_dom) != _domain_family(dom):
            bonus -= 15
    return bonus


def retrieve_cases(accumulated: dict, top_k: int = 3) -> list[CaseMatch]:
    """按累积信息检索匹配案例（每层进入时 / 每轮对话后调用，边聊边检索）。"""
    top_k = max(1, int(top_k))
    scored: list[tuple[float, dict]] = []
    for case in load_cases():
        s = score_case(case, accumulated)
        if s > 0:
            scored.append((s, case))
    scored.sort(key=lambda x: -x[0])
    results: list[CaseMatch] = []
    for s, case in scored[:top_k]:
        results.append(CaseMatch(
            case_id=case.get("case_id", "?"),
            score=s,
            scene_tags=case.get("scene_tags", {}),
            bc_schema_mapping=case.get("bc_schema_mapping", {}),
            raw=case,
        ))
    return results


# ── 关注点识别 (study_type 锚定) ─────────────────────────

# (study_type, 触发关键词集) — 顺序即优先级
_STUDY_TRIGGERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("time_dependent", ("寿命", "循环", "疲劳", "温度循环", "反复", "长期运行",
                        "升温过程", "热响应", "瞬态", "随时间", "多久到", "烧到多少")),
    ("frequency_transient", ("微波", "射频", "GHz", "MHz", "谐振", "频带", "2.45")),
    ("frequency_stationary", ("S参数", "回波损耗", "传输系数", "谐振频率", "频域")),
    ("stationary", ("最终温度", "稳态", "平衡温度", "达到稳定", "工作温度",
                    "峰值温度", "热点", "会不会超过", "结温", "最大温度", "最高温度")),
    ("parametric", ("参数扫描", "扫掠", "对比", "不同风速", "敏感性", "优化")),
)

_CONCERN_LABELS = {
    "time_dependent": "关注升温过程 / 温度循环 / 长期运行寿命",
    "frequency_transient": "关注微波/射频加热过程",
    "frequency_stationary": "关注频域响应 (S参数 / 谐振)",
    "stationary": "关注最终温度 / 稳态平衡",
    "parametric": "关注参数扫描对比 / 敏感性",
}


def _matches_study(candidate: str, actual: str) -> bool:
    if candidate == "parametric":
        return "parametric" in (actual or "")
    return (actual or "").split("_")[0] == candidate.split("_")[0]


def detect_focus(user_input: str, cases: list[CaseMatch]) -> FocusProfile:
    """两段式关注点识别：关键词初判 → 案例 study_type 复核锚定。"""
    q = (user_input or "").lower()
    hits = [st for st, kws in _STUDY_TRIGGERS if any(k in q for k in kws)]
    candidate = hits[0] if hits else "stationary"

    anchor: CaseMatch | None = None
    best = -1.0
    for c in cases:
        actual = str(c.scene_tags.get("study_type", "stationary"))
        if _matches_study(candidate, actual) and c.score > best:
            best = c.score
            anchor = c
    if anchor is None and cases:
        anchor = cases[0]

    study = candidate
    if anchor is not None:
        actual = str(anchor.scene_tags.get("study_type", "stationary"))
        if candidate == "parametric" and "parametric" in actual:
            study = "parametric"
        elif candidate == "stationary" and "parametric" in actual and "stationary" in actual:
            study = "parametric"

    matched_kw = ""
    if hits:
        for st, kws in _STUDY_TRIGGERS:
            if st == candidate:
                for k in kws:
                    if k in q:
                        matched_kw = k
                        break
                break
    if matched_kw:
        driver = f"关键词命中: '{matched_kw}' → {candidate}"
    else:
        driver = "无关键词命中, 默认稳态 stationary"
    if anchor is not None:
        driver += f"; 案例锚定 {anchor.case_id} (study_type={anchor.scene_tags.get('study_type','')})"

    equation_hints: list[str] = []
    solver_hint: dict = {}
    if anchor is not None:
        mapping = anchor.bc_schema_mapping or {}
        equation_hints = [
            f"{pi.get('tag')}: {pi.get('equation_form', '')}"
            for pi in mapping.get("physics_interfaces", []) if pi.get("tag")
        ]
        solver_hint = mapping.get("global_solver_settings", {})

    return FocusProfile(
        study_type=study,
        concern=_CONCERN_LABELS.get(candidate, candidate),
        driver=driver,
        equation_hints=equation_hints,
        solver_hint=solver_hint,
    )


# ── 字段清单抽取 (从匹配案例 bc_schema_mapping 投影到参数级) ──

_CONF_WEIGHT = {"high": 3, "medium": 2, "low": 1}

_REQUIRED_PARAMS_BY_FEATURE = {
    "TemperatureBoundary": ("T0",),
    "BoundaryHeatSource": ("Qb_input",),
    "SurfaceToAmbientRadiation": ("epsilon_rad",),
    "ConvectiveHeatFlux": ("h", "Text"),
    "Outlet": ("p0",),
    "VolumeForce": ("F",),
    "ElectricPotential": ("V0",),
    "NormalCurrentDensity": ("nJ",),
    "Port": ("Pin",),
}

_MATERIAL_PROP_KEYS = {
    "k", "rho", "Cp", "C_p", "E", "nu", "sigma", "sigma_0", "alpha", "mu",
    "epsilonr", "epsilon_r", "density", "thermal_conductivity", "specific_heat",
}


def _g(key, label, layer, kind, path, source_case, example="", suggested="",
       confidence="medium", required=False) -> GuidanceField:
    return GuidanceField(key=key, label=label, layer=layer, kind=kind, path=path,
                         source_case=source_case, example=str(example),
                         suggested_value=str(suggested or ""), confidence=confidence,
                         required=required)


def _extract_overall(cases: list[CaseMatch], focus=None) -> list[GuidanceField]:
    """整体层字段：物理域 / 子域 / 应用 / 耦合 / 求解类型 / 场景描述（按 path 去重）。

    D2: 关注点识别的 study_type 覆盖整体层"求解类型"建议值，使引导在首层就
    向用户确认瞬态/稳态方向。
    """
    fields: list[GuidanceField] = []
    seen_paths: set[str] = set()
    for case in cases:
        st = case.scene_tags or {}
        items = [
            ("overall.physics_domain", "物理域", "mode", "metadata.tags.physics_domain",
             st.get("physics_domain", "")),
            ("overall.sub_domain", "子域", "mode", "metadata.tags.sub_domain",
             st.get("sub_domain", "")),
            ("overall.application", "应用场景", "mode", "metadata.tags.application",
             st.get("application", "") or st.get("medical_application", "")),
            ("overall.coupling", "耦合", "mode", "metadata.tags.custom_tags[]",
             st.get("coupling", "")),
            ("overall.study_type", "求解类型", "mode", "metadata.tags.study_type",
             st.get("study_type", "")),
        ]
        for key, label, kind, path, sv in items:
            if not sv or path in seen_paths:
                continue
            seen_paths.add(path)
            fields.append(_g(key, label, "overall", kind, path, case.case_id, sv, sv,
                             "high", True))
        if "metadata.description" not in seen_paths:
            apps = (case.raw or {}).get("cross_references", {}).get("applicable_to_scenarios", [])
            if apps:
                seen_paths.add("metadata.description")
                desc = "；".join(str(a) for a in apps)
                fields.append(_g("overall.description", "场景描述", "overall", "free_text",
                                 "metadata.description", case.case_id, desc, desc,
                                 "medium", False))
    fst = _focus_study_type(focus)
    if fst:
        for f in fields:
            if f.key == "overall.study_type":
                f.suggested_value = fst
                f.example = fst
                break
    return fields


def _extract_geometry(cases: list[CaseMatch]) -> list[GuidanceField]:
    fields: list[GuidanceField] = []
    seen: set[str] = set()
    for case in cases:
        st = case.scene_tags or {}
        for key, label, kind, path, sv, req in [
            ("geometry.geometry_type", "几何类型", "mode", "metadata.tags.geometry_type",
             st.get("geometry_type", ""), True),
            ("geometry.dimension", "维度", "mode", "metadata.tags.dimension",
             st.get("dimension", ""), True),
        ]:
            if not sv or key in seen:
                continue
            seen.add(key)
            fields.append(_g(key, label, "geometry", kind, path, case.case_id, sv, sv,
                             "high", req))
        kp = (case.raw or {}).get("key_parameters", {})
        geo = kp.get("geometry") if isinstance(kp, dict) else None
        if isinstance(geo, dict):
            for pk, pv in geo.items():
                key = f"geometry.{pk}"
                if key in seen:
                    continue
                seen.add(key)
                if isinstance(pv, dict):
                    label = pv.get("description", pk)
                    val = pv.get("value", "")
                    if isinstance(val, (dict, list)):
                        val = json.dumps(val, ensure_ascii=False)
                else:
                    label, val = pk, pv
                fields.append(_g(key, label, "geometry", "value", f"metadata.geometry.{pk}",
                                 case.case_id, str(val), str(val), "medium", False))
        elif isinstance(geo, str):
            key = "geometry.details"
            if key not in seen:
                seen.add(key)
                fields.append(_g(key, "几何参数", "geometry", "free_text",
                                 "metadata.geometry.details", case.case_id, geo, geo,
                                 "medium", False))
    return fields


def _extract_physics(cases: list[CaseMatch]) -> list[GuidanceField]:
    """物理场层字段：接口选择 + tag + 物理域 + 方程形式 + 耦合。

    结构（physics_interfaces / couplings 数组）由最高分案例决定，避免多案例
    接口索引打架（如皮肤场景混入肿瘤案例的 ec 与芯片案例的 rad）。
    """
    if not cases:
        return []
    fields: list[GuidanceField] = []
    seen_paths: set[str] = set()

    def _add(f):
        if f.path in seen_paths:
            return
        seen_paths.add(f.path)
        fields.append(f)

    for case in cases[:1]:
        mapping = case.bc_schema_mapping or {}
        for i, pi in enumerate(mapping.get("physics_interfaces", [])):
            tag = pi.get("tag", f"pi{i}")
            comsol = pi.get("comsol_interface", "")
            if not comsol:
                continue
            # tag 字段（plan 结构必填）
            _add(_g(f"physics.{tag}.tag", f"{tag} 标签", "physics", "selection",
                    f"physics_interfaces[{i}].tag", case.case_id, tag, tag, "high", True))
            # comsol_interface 字段
            _add(_g(f"physics.interface.{tag}", f"物理接口 {tag}", "physics", "selection",
                    f"physics_interfaces[{i}].comsol_interface", case.case_id,
                    comsol, comsol, "high", True))
            dom = _normalize_domain(pi.get("domain", ""))
            if dom:
                _add(_g(f"physics.{tag}.domain", f"{tag} 物理域", "physics", "mode",
                        f"physics_interfaces[{i}].domain", case.case_id, dom, dom,
                        "high", False))
            ef = pi.get("equation_form", "")
            if ef:
                _add(_g(f"physics.{tag}.equation_form", f"{tag} 方程形式", "physics", "mode",
                        f"physics_interfaces[{i}].equation_form", case.case_id, ef, ef,
                        "high", False))
        for ci, c in enumerate(mapping.get("couplings", [])):
            ctype = c.get("coupling_type", "")
            label = f"耦合 {c.get('from_tag')}→{c.get('to_tag')}"
            _add(_g(f"physics.coupling.{ci}", label, "physics", "mode",
                    f"couplings[{ci}].coupling_type", case.case_id, ctype, ctype,
                    "high", False))
            for kp, kpath, klabel in (
                ("from_tag", f"couplings[{ci}].from_tag", f"{label} 源接口"),
                ("to_tag", f"couplings[{ci}].to_tag", f"{label} 目标接口"),
            ):
                _add(_g(f"physics.coupling.{ci}.{kp}", klabel, "physics", "mode",
                        kpath, case.case_id, c.get(kp, ""), c.get(kp, ""), "high", False))
            _add(_g(f"physics.coupling.{ci}.direction", f"{label} 方向", "physics", "mode",
                    f"couplings[{ci}].direction", case.case_id, c.get("direction", "one_way"),
                    c.get("direction", "one_way"), "high", False))
    return fields


def _material_fields_from_case(case: CaseMatch) -> list[GuidanceField]:
    """从单个案例抽取材料层字段：schema 材料指派 + key_parameters 材料对象 + 域材料物性。

    结构（材料指派落位）由该案例决定，避免多案例 material_assignments 索引打架。
    """
    fields: list[GuidanceField] = []
    seen_paths: set[str] = set()
    mapping = case.bc_schema_mapping or {}

    def _add(f):
        if f.path in seen_paths:
            return
        seen_paths.add(f.path)
        fields.append(f)

    # 1) schema 级 material_assignments
    for i, pi in enumerate(mapping.get("physics_interfaces", [])):
        tag = pi.get("tag", f"pi{i}")
        for mi, ma in enumerate(pi.get("material_assignments", [])):
            mat = ma.get("material", {}) or {}
            name = mat.get("name", f"mat_{tag}_{mi}")
            base = f"physics_interfaces[{i}].material_assignments[{mi}]"
            _add(_g(f"material.{tag}.{mi}.name", f"{tag} 材料", "material", "selection",
                    f"{base}.material.name", case.case_id, name, name, "high", True))
            _add(_g(f"material.{tag}.{mi}.source", f"{tag} 材料来源", "material", "mode",
                    f"{base}.material.source", case.case_id, mat.get("source", "built_in"),
                    mat.get("source", "built_in"), "high", True))
            for pk, pv in (mat.get("parameters", {}) or {}).items():
                val = pv.get("expression", pv.get("value", "")) if isinstance(pv, dict) else pv
                _add(_g(f"material.{tag}.{mi}.{pk}", f"{tag} {pk}", "material", "material_param",
                        f"{base}.material.parameters.{pk}", case.case_id, str(val), str(val),
                        "medium", False))

    # 2) key_parameters 中的 material 对象（每个材料独立 material_assignments 索引）
    kp = (case.raw or {}).get("key_parameters", {})
    if isinstance(kp, dict):
        material_keys = [k for k in kp if "material" in str(k).lower()]
        for mi, mname in enumerate(material_keys):
            mval = kp[mname]
            if not isinstance(mval, dict):
                continue
            base = f"physics_interfaces[0].material_assignments[{mi}]"
            nm = mval.get("name", mname.replace("_", " "))
            _add(_g(f"material.{mname}.name", f"{mname} 材料", "material", "selection",
                    f"{base}.material.name", case.case_id, nm, nm, "high", True))
            _add(_g(f"material.{mname}.source", f"{mname} 来源", "material", "mode",
                    f"{base}.material.source", case.case_id, mval.get("source", "custom"),
                    mval.get("source", "custom"), "high", True))
            for pk, pv in mval.items():
                if pk in ("description", "name", "source", "unit"):
                    continue
                val = pv.get("expression", pv.get("value", "")) if isinstance(pv, dict) else pv
                _add(_g(f"material.{mname}.{pk}", f"{mname} {pk}", "material", "material_param",
                        f"{base}.material.parameters.{pk}", case.case_id, str(val), str(val),
                        "medium", False))

    # 3) domain_conditions 中的材料物性参数
    for i, pi in enumerate(mapping.get("physics_interfaces", [])):
        tag = pi.get("tag", f"pi{i}")
        n_ma = len(pi.get("material_assignments", []))
        for di, dc in enumerate(pi.get("domain_conditions", [])):
            fname = dc.get("feature_name", f"DC{di}")
            sel = dc.get("selection", "")
            mi = n_ma + di
            base = f"physics_interfaces[{i}].material_assignments[{mi}]"
            for pk, pv in (dc.get("parameters", {}) or {}).items():
                if pk not in _MATERIAL_PROP_KEYS and not pk.lower().startswith("epsilon"):
                    continue
                val = pv if isinstance(pv, str) else (
                    pv.get("expression", pv.get("value", "")) if isinstance(pv, dict) else pv)
                _add(_g(f"material.{tag}.domain{mi}.{pk}", f"{fname} {pk}", "material",
                        "material_param", f"{base}.material.parameters.{pk}",
                        case.case_id, str(val), str(val), "medium", False))
            if sel:
                _add(_g(f"material.{tag}.domain{mi}.selection", f"{fname} 材料域", "material",
                        "selection", f"{base}.selections.names[]", case.case_id,
                        sel, sel, "high", False))
    return fields


def _extract_material(cases: list[CaseMatch]) -> list[GuidanceField]:
    """材料层字段：从匹配案例抽取（D3 降级）。

    结构由最高分案例决定；若最高分案例无材料数据（如历史 chip_cooling_001），
    降级扫描其余匹配案例，返回第一个有材料字段的案例，避免材料层字段=0。
    """
    if not cases:
        return []
    for case in cases:
        fields = _material_fields_from_case(case)
        if fields:
            return fields
    return []


def _extract_boundary(cases: list[CaseMatch]) -> list[GuidanceField]:
    """边界层字段：每类 BC 的 feature_name + 作用边界 + mode + 参数值（到参数级）。

    结构（physics_interfaces 数组）由最高分案例决定，避免多案例 boundary_conditions
    索引打架；参数路径按 path 去重。
    """
    if not cases:
        return []
    case = cases[0]
    fields: list[GuidanceField] = []
    seen_paths: set[str] = set()
    mapping = case.bc_schema_mapping or {}

    def _add(f):
        if f.path in seen_paths:
            return
        seen_paths.add(f.path)
        fields.append(f)

    for i, pi in enumerate(mapping.get("physics_interfaces", [])):
        tag = pi.get("tag", f"pi{i}")
        for j, bc in enumerate(pi.get("boundary_conditions", [])):
            fname = bc.get("feature_name", f"BC{j}")
            label_cn = bc.get("label_cn", fname)
            sel = bc.get("selections") or {}
            sel_name = (bc.get("selection") or
                        (sel.get("names") or [None])[0] or f"{tag}_{fname}_{j}")
            base = f"physics_interfaces[{i}].boundary_conditions[{j}]"
            # feature_name（plan 结构必填）
            _add(_g(f"boundary.{tag}.{fname}.{j}.feature", f"{label_cn} 类型", "boundary",
                    "selection", f"{base}.feature_name", case.case_id, fname, fname,
                    "high", True))
            # 作用边界选择
            _add(_g(f"boundary.{tag}.{fname}.{j}.selection", f"{label_cn} 作用边界",
                    "boundary", "selection", f"{base}.selections.names[]", case.case_id,
                    sel_name, sel_name, "high", True))
            # mode
            mode = bc.get("mode")
            if isinstance(mode, dict):
                mval = (mode.get("BoundaryCondition") or mode.get("HeatFluxType")
                        or mode.get("forceType") or mode.get("type") or "")
                if mval:
                    _add(_g(f"boundary.{tag}.{fname}.{j}.mode", f"{label_cn} 模式",
                            "boundary", "mode", f"{base}.mode.type", case.case_id,
                            mval, mval, "high", True))
            # 参数值（到参数级）
            for pk, pv in (bc.get("parameters", {}) or {}).items():
                if isinstance(pv, dict):
                    val = pv.get("expression", "")
                    conf = pv.get("confidence", "medium")
                else:
                    val, conf = str(pv), "medium"
                required = pk in _REQUIRED_PARAMS_BY_FEATURE.get(fname, ())
                _add(_g(f"boundary.{tag}.{fname}.{j}.{pk}", f"{label_cn} {pk}",
                        "boundary", "value", f"{base}.parameters.{pk}", case.case_id,
                        val, val, conf, required))
        # 初始条件
        for kk, ic in enumerate(pi.get("initial_conditions", [])):
            ifname = ic.get("feature_name", f"IC{kk}")
            for pk, pv in (ic.get("parameters", {}) or {}).items():
                val = pv.get("expression", "") if isinstance(pv, dict) else str(pv)
                _add(_g(f"boundary.{tag}.init.{ifname}.{pk}", f"初始条件 {ifname} {pk}",
                        "boundary", "value",
                        f"physics_interfaces[{i}].initial_conditions[{kk}].parameters.{pk}",
                        case.case_id, val, val, "medium", False))
        # 域条件（非材料物性，属边界层）
        for kk, dc in enumerate(pi.get("domain_conditions", [])):
            dfname = dc.get("feature_name", f"DC{kk}")
            for pk, pv in (dc.get("parameters", {}) or {}).items():
                if pk in _MATERIAL_PROP_KEYS or pk.lower().startswith("epsilon"):
                    continue
                val = pv if isinstance(pv, str) else (
                    pv.get("expression", str(pv)) if isinstance(pv, dict) else str(pv))
                _add(_g(f"boundary.{tag}.domain.{dfname}.{pk}", f"{dfname} {pk}",
                        "boundary", "value",
                        f"physics_interfaces[{i}].domain_conditions[{kk}].parameters.{pk}",
                        case.case_id, str(val), str(val), "medium", False))
    return fields


def _deep_get(d: dict, keys: tuple[str, ...]):
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
        if cur is None:
            return None
    return cur


def _focus_study_type(focus) -> str | None:
    """从 focus（FocusProfile 或 dict）取 study_type，无则 None。"""
    if focus is None:
        return None
    if isinstance(focus, dict):
        return focus.get("study_type")
    return getattr(focus, "study_type", None) or None


def _extract_solver(cases: list[CaseMatch], focus=None) -> list[GuidanceField]:
    fields: list[GuidanceField] = []
    seen: set[str] = set()
    fst = _focus_study_type(focus)
    for case in cases:
        gss = case.bc_schema_mapping.get("global_solver_settings", {}) or {}
        study = gss.get("study_type", "stationary")
        key = "solver.study_type"
        if key not in seen:
            seen.add(key)
            # D2: 关注点识别（detect_focus）判定的 study_type 覆盖案例默认值，
            #     把"关心寿命/温度循环 → 瞬态"传导到 solver 层引导。
            eff = fst or study
            fields.append(_g(key, "求解类型", "solver", "mode",
                             "global_solver_settings.study_type", case.case_id,
                             eff, eff, "high", True))
        tkey = "solver.time_range"
        tr = _deep_get(gss, ("time_settings", "time_range")) or _deep_get(gss, ("time_dependent", "range"))
        if tr and tkey not in seen:
            seen.add(tkey)
            fields.append(_g(tkey, "时间范围", "solver", "value",
                             "global_solver_settings.time_settings.time_range",
                             case.case_id, tr, tr, "high", False))
        elif (fst or study) == "time_dependent" and tkey not in seen:
            # D2: focus 判定为瞬态但案例没给时间范围 → 补默认时间范围字段，
            #     让引导就"关注多长时间的升温过程"向用户提问（保底取默认 0~1h）。
            seen.add(tkey)
            fields.append(_g(tkey, "时间范围", "solver", "value",
                             "global_solver_settings.time_settings.time_range",
                             case.case_id, "range(0,60,3600)", "range(0,60,3600)",
                             "medium", False))
        fkey = "solver.frequency"
        freq = _deep_get(gss, ("frequency_settings", "frequency")) or _deep_get(gss, ("frequency", "value"))
        if freq and fkey not in seen:
            seen.add(fkey)
            fields.append(_g(fkey, "工作频率", "solver", "value",
                             "global_solver_settings.frequency_settings.frequency",
                             case.case_id, str(freq), str(freq), "high", False))
        tolkey = "solver.tolerance"
        tol = gss.get("relative_tolerance") or gss.get("tolerance")
        if not tol:
            tol = _deep_get(gss, ("solver_details", "relative_tolerance"))
        if tol and tolkey not in seen:
            seen.add(tolkey)
            fields.append(_g(tolkey, "相对容差", "solver", "value",
                             "global_solver_settings.relative_tolerance",
                             case.case_id, str(tol), str(tol), "medium", False))
        skey2 = "solver.solver"
        sv = gss.get("solver")
        if not isinstance(sv, str):
            sv = _deep_get(gss, ("solver_details", "solver_type")) or ""
        if not sv and gss.get("solver_recommendation"):
            sv = gss["solver_recommendation"]
        if sv and skey2 not in seen:
            seen.add(skey2)
            fields.append(_g(skey2, "求解器建议", "solver", "mode",
                             "global_solver_settings.solver_recommendation",
                             case.case_id, str(sv), str(sv)[:80], "medium", False))
        pkey = "solver.parametric_sweep"
        ps = gss.get("parametric_sweep")
        if ps and pkey not in seen:
            seen.add(pkey)
            txt = json.dumps(ps, ensure_ascii=False)
            fields.append(_g(pkey, "参数扫描", "solver", "value",
                             "global_solver_settings.parametric_sweep",
                             case.case_id, txt, txt, "medium", False))
    return fields


_EXTRACTORS = {
    "overall": _extract_overall,
    "geometry": _extract_geometry,
    "physics": _extract_physics,
    "material": _extract_material,
    "boundary": _extract_boundary,
    "solver": _extract_solver,
}


def extract_fields_for_layer(cases: list[CaseMatch], layer_key: str,
                             focus=None) -> list[GuidanceField]:
    """从匹配案例的 bc_schema_mapping 抽取该层字段清单（到参数级）。

    规则：按案例得分降序遍历，字段按 key 去重（高分会覆盖低分）。
    focus（关注点）传入 overall / solver 层：把 detect_focus 判定的 study_type
    叠加到"求解类型"字段，使引导与最终方案与关注点一致（D2）。
    """
    if layer_key not in _EXTRACTORS:
        return []
    sorted_cases = sorted(cases, key=lambda c: -c.score)
    fn = _EXTRACTORS[layer_key]
    if layer_key in ("solver", "overall"):
        return fn(sorted_cases, focus)
    return fn(sorted_cases)


# ── 手册构建 ─────────────────────────────────────────────

def build_manual(accumulated: dict, focus: FocusProfile | None,
                 cases: list[CaseMatch], round_: int = 0) -> ModelingManual:
    fields_by_layer = {ls.key: extract_fields_for_layer(cases, ls.key, focus) for ls in LAYERS}
    source_map: dict[str, str] = {}
    for fields in fields_by_layer.values():
        for f in fields:
            source_map[f.key] = f.source_case
    return ModelingManual(matched_cases=cases, focus=focus,
                          fields_by_layer=fields_by_layer, source_map=source_map,
                          built_at_round=round_)


# ── 会话 / 层状态机 ─────────────────────────────────────

def begin_session(state) -> ModelingManual:
    """进入引导会话：detect_focus → 全层一次检索 → build manual → 写入 state.manual。"""
    initial = state.mentioned_factors.get("_initial_input", "")
    acc = {"_initial_input": initial, "_conversation": initial}
    cases = retrieve_cases(acc, top_k=3)
    state.retrieved_cases = cases
    focus = detect_focus(initial, cases)
    manual = build_manual(acc, focus, cases, round_=0)
    state.manual = manual
    state.focus_profile = asdict(focus)
    return manual


def begin_layer(manual: ModelingManual, layer_key: str) -> LayerContext:
    """进入某层：extract_fields_for_layer → 初始化 LayerContext，pending=全部字段。"""
    fields = (manual.fields_by_layer or {}).get(layer_key, [])
    return LayerContext(key=layer_key, index=LAYER_INDEX.get(layer_key, 0), fields=fields)


def build_accumulated(state) -> dict:
    """累积信息：字段值 + 初始描述 + 全部对话记录。"""
    acc = dict(state.field_values or {})
    acc["_initial_input"] = state.mentioned_factors.get("_initial_input", "")
    inputs = [state.mentioned_factors.get("_initial_input", "")]
    for k, v in state.mentioned_factors.items():
        if k.startswith("_") and k != "_initial_input" and v:
            inputs.append(str(v))
    acc["_conversation"] = " ".join(i for i in inputs if i)
    return acc


def pending_fields(ctx: LayerContext) -> list[str]:
    return list(ctx.pending)


def layer_pending_empty(ctx: LayerContext) -> bool:
    return not ctx.pending


def _extract_value_from_accumulated(f: GuidanceField, accumulated: dict) -> str | None:
    """从累积对话文本中回溯一个字段的值（边聊边检索的补填，避免待问队列卡死）。"""
    text = " ".join(str(v) for v in (accumulated or {}).values() if v)
    if not text:
        return None
    if f.kind in (FieldKind.VALUE, FieldKind.MATERIAL_PARAM):
        pname = _field_param_name(f.key)
        kws = list(_PARAM_KEYWORDS.get(pname, ()))
        if _safe_param_keyword(pname):
            kws.append(pname)
        for kw in sorted(kws, key=len, reverse=True):
            if not kw:
                continue
            idx = text.find(kw)
            if idx < 0:
                continue
            window = text[idx: idx + 80]
            m = re.search(
                r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*"
                r"(?:\[([^\]]+)\]|([A-Za-zµμ°\^/\d().·%]+|度|摄氏度|瓦|米|毫米|秒|分钟|小时))?",
                window,
            )
            if m:
                return _make_expr(m.group(1), m.group(2) or m.group(3) or "")
    elif f.kind in (FieldKind.MODE, FieldKind.SELECTION):
        if _covered_by_accumulated(f, accumulated):
            return f.suggested_value
    return None


def resolve_covered_fields(ctx: LayerContext, state) -> int:
    """把"已由累积信息覆盖但未显式确认"的字段补填（来自对话记录），返回填充数。

    解决：用户在初始描述/之前轮次已给出某值（如"环境25度"），next_question 跳过它，
    但 parse_answer 没抓到 → 该字段永远 pending → 层卡死在 gathering。
    """
    accumulated = build_accumulated(state)
    filled = 0
    for key in list(ctx.pending):
        f = ctx.field_map.get(key)
        if f is None or f.status != FieldStatus.PENDING:
            continue
        if not _covered_by_accumulated(f, accumulated):
            continue
        val = _extract_value_from_accumulated(f, accumulated)
        if val is None:
            continue
        state.field_values[key] = val
        if f.kind in (FieldKind.VALUE, FieldKind.MATERIAL_PARAM):
            evidence = f"用户描述中已提及 ({f.label})"
        else:
            evidence = f"案例 {f.source_case} 建议值 (对话已含相关关键词)"
        state.field_source[key] = {
            "source_case": f.source_case,
            "confidence": f.confidence,
            "source": "user_specified",
            "evidence": evidence,
        }
        mark_field_confirmed(ctx, key)
        filled += 1
    return filled


def mark_field_confirmed(ctx: LayerContext, key: str) -> None:
    f = ctx.field_map.get(key)
    if f is not None:
        f.status = FieldStatus.USER_VALUE
    if key in ctx.pending:
        ctx.pending.remove(key)


def mark_field_kb_suggested(ctx: LayerContext, key: str) -> None:
    f = ctx.field_map.get(key)
    if f is not None:
        f.status = FieldStatus.KB_SUGGESTED
    if key in ctx.pending:
        ctx.pending.remove(key)


def reopen_layer(ctx: LayerContext) -> None:
    """用户补充/修改 → 回到 gathering，保留仍未确认的字段。"""
    ctx.status = LayerStatus.GATHERING
    ctx.pending = [k for k in ctx.pending if ctx.field_map[k].status == FieldStatus.PENDING]


def layer_most_relevant(state, supplement: str) -> str | None:
    """返回补充信息最可能对应的层 key（按字段关键词命中加权打分，取最大）。

    用于 converging 用户补充后重开引导：补充文本落在哪一层，就重开哪一层，
    而不是僵在原处或随机重开。

    评分基于本层字段的标签 / 参数关键词 / 建议值在补充文本中的命中（含已确认字段），
    因为 parse_answer 在 pending 为空时无法直接判层。
    """
    text = (supplement or "").strip()
    if not text:
        return None
    low = text.lower()
    best_key: str | None = None
    best_score = 0
    for ls in LAYERS:
        ctx = state.layer_contexts.get(ls.key)
        if ctx is None or not ctx.fields:
            continue
        score = 0
        for f in ctx.fields:
            pname = _field_param_name(f.key)
            kws = list(_PARAM_KEYWORDS.get(pname, ()))
            kws.append(pname)
            kws.append(str(f.suggested_value or ""))
            kws.append(str(f.label or ""))
            for kw in kws:
                if kw and kw.lower() in low:
                    score += max(len(kw), 2)
        if score > best_score:
            best_score, best_key = score, ls.key
    return best_key


def resume_guidance(state, supplement: str, verbose: bool = False) -> None:
    """converging 用户补充/修改 → 重开分层引导（回到最相关层 gathering）。

    全 6 层 done 后 current_layer=None，仅 reset_elicit() 会让 _run_guidance 空操作
    （僵尸死锁）。本函数重开"补充信息最相关"的层（无匹配回退 layer_done 最后一层），
    并从 layer_done 移除该层，使引导恢复收集→确认→推进（D1）。

    调用方随后应把补充文本解析进该层（_handle_guidance_user_input）。
    """
    if state.manual is None:
        return
    key = layer_most_relevant(state, supplement)
    if key is None:
        for ls in reversed(LAYERS):
            if ls.key in state.layer_done:
                key = ls.key
                break
    if key is None:
        key = LAYER_KEYS[0]
    ctx = state.layer_contexts.get(key)
    if ctx is None:
        ctx = begin_layer(state.manual, key)
        state.layer_contexts[key] = ctx
    reopen_layer(ctx)
    if key in state.layer_done:
        state.layer_done.remove(key)
    state.current_layer = key
    state.layer_confirm_asked = False
    state.stage = "eliciting"
    if verbose:
        print(f"  [引导] 用户补充 → 重开第 {ctx.index} 层 {ctx.key} (gathering), 继续分层引导")


def force_fill_stalled(ctx: LayerContext, state, verbose: bool = False) -> int:
    """gathering 卡死逃生：把剩余 pending 字段用 KB 建议值补填（标记 kb_suggested）。

    触发条件（由调用方判定）：
      - ask_queue 为空（pending 已覆盖但回溯无法抽取数值）
      - 用户连续 N 轮未给出可解析值且未跳过
    返回本次补填字段数。补填后 pending 清空 → 层自然进入 confirming。
    """
    filled = 0
    for key in list(ctx.pending):
        f = ctx.field_map.get(key)
        if f is None or f.status != FieldStatus.PENDING:
            continue
        sug = fallback_suggestion(f)
        state.field_values[key] = sug["value"]
        state.field_source[key] = {
            "source_case": f.source_case,
            "confidence": sug["confidence"],
            "evidence": sug["evidence"],
            "source": "agent_inferred",
        }
        mark_field_kb_suggested(ctx, key)
        filled += 1
        if verbose:
            print(f"  [引导] 强制推进 (卡死逃生): {key} = {sug['value']} ({sug['evidence']})")
    return filled


# ── 边聊边检索 ──────────────────────────────────────────

def refresh_layer(ctx: LayerContext, new_manual: ModelingManual) -> None:
    """当前层字段清单按新 manual 刷新（未确认字段保留，新增字段进 pending）。"""
    if ctx is None or new_manual is None:
        return
    new_fields = {f.key: f for f in new_manual.fields_by_layer.get(ctx.key, [])}
    merged: list[GuidanceField] = []
    seen: set[str] = set()
    for f in ctx.fields:                       # 保留已有（含已确认状态）
        if f.key in new_fields:
            merged.append(f)
            seen.add(f.key)
    for f in new_manual.fields_by_layer.get(ctx.key, []):   # 新增字段进 pending
        if f.key not in seen:
            merged.append(f)
            seen.add(f.key)
            if f.key not in ctx.pending:
                ctx.pending.append(f.key)
    ctx.fields = merged
    ctx.field_map = {f.key: f for f in merged}
    ctx.pending = [k for k in ctx.pending if k in seen]


def refresh_with_retrieval(state, verbose: bool = False) -> None:
    """每轮对话后用累积信息重新检索，指导下一步问什么。

    若新 top-case 与 manual 的 top-case 不同（信息使匹配漂移）→ 重建 manual，
    刷新当前层字段清单；否则仅重排当前层 ask_queue。
    """
    accumulated = build_accumulated(state)
    cases = retrieve_cases(accumulated, top_k=3)
    state.retrieved_cases = cases
    manual = state.manual
    old_top = manual.matched_cases[0].case_id if manual and manual.matched_cases else None
    new_top = cases[0].case_id if cases else None
    if new_top and new_top != old_top:
        focus = state.focus_profile
        if isinstance(focus, dict):
            focus = FocusProfile(
                study_type=focus.get("study_type", "stationary"),
                concern=focus.get("concern", ""),
                driver=focus.get("driver", ""),
                equation_hints=list(focus.get("equation_hints", [])),
                solver_hint=focus.get("solver_hint", {}),
            )
        state.manual = build_manual(accumulated, focus, cases, round_=state.guidance_round)
        refresh_layer(state.current_layer_ctx(), state.manual)
        if verbose:
            print(f"  [边聊边检索] 匹配漂移 → 重建手册, top={new_top}")
    ctx = state.current_layer_ctx()
    if ctx is not None:
        ctx.ask_queue = next_question(ctx, accumulated)


# ── 待问队列 (next_question) ─────────────────────────────

_PARAM_KEYWORDS: dict[str, tuple[str, ...]] = {
    "P0": ("发热功率", "芯片功率", "热源功率", "功耗", "总功率", "功率"),
    "Q0": ("体热源", "热源密度", "功率密度"),
    "Qb_input": ("边界热源", "面热源", "热流密度"),
    "q0_input": ("热通量", "热流密度", "向内热通量"),
    "h": ("换热系数", "对流系数", "对流换热", "换热"),
    "Text": ("环境温度", "外部温度", "环境", "室温"),
    "T0": ("温度", "初始温度", "固定温度", "温度场"),
    "Tustr": ("入口温度", "流入温度"),
    "U0": ("入口速度", "入口流速", "平均速度", "风速"),
    "U0in": ("入口速度", "入口流速", "风速"),
    "Uav": ("平均速度", "平均流速", "充分发展", "风速"),
    "Umax": ("最大速度",),
    "LaminarInflowOption": ("平均速度", "最大速度"),
    "mfr": ("质量流量", "流量"),
    "p0": ("压力", "出口压力", "压强"),
    "f0": ("法向应力", "开放边界"),
    "ds": ("厚度", "间隙", "薄层", "接触间隙"),
    "epsilon_rad": ("发射率", "辐射率"),
    "k": ("导热系数", "热导率", "thermal conductivity"),
    "rho": ("密度", "density"),
    "Cp": ("比热容", "比热", "specific heat"),
    "sigma": ("电导率", "conductivity"),
    "E": ("弹性模量", "杨氏模量", "young"),
    "nu": ("泊松比", "poisson"),
    "alpha": ("热膨胀", "线膨胀"),
    "epsilonr": ("相对介电常数", "介电常数"),
    "V0": ("电压", "电势", "激励电压"),
    "power": ("微波功率", "治疗功率", "功率"),
    "Pin": ("输入功率", "端口功率", "功率"),
    "time_range": ("时间", "多久", "持续"),
    "frequency": ("频率", "GHz", "MHz", "兆赫", "吉赫"),
    "relative_tolerance": ("容差", "精度"),
    "parametric_sweep": ("参数扫描", "扫描", "扫掠"),
    "source_mode": ("热率", "总功率", "体积"),
}

_MODE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "stationary": ("稳态", "stationary", "静态"),
    "time_dependent": ("瞬态", "time dependent", "时变", "随时间"),
    "frequency_transient": ("频域", "frequency", "微波", "瞬态耦合"),
    "frequency_stationary": ("频域", "frequency", "S参数"),
    "frequency_domain": ("频域", "frequency domain"),
    "parametric": ("参数扫描", "parametric", "扫描"),
    "ConvectiveHeatFlux": ("自然对流", "对流换热", "对流冷却", "convective"),
    "HeatFluxBoundary": ("对流换热", "热通量", "对流"),
    "ExternalNaturalConvection": ("外部自然对流", "自然对流"),
    "InternalForcedConvection": ("内部强制对流", "强制对流"),
    "ExternalForcedConvection": ("外部强制对流", "风扇", "风冷"),
    "GeneralInwardHeatFlux": ("向内热通量", "热通量", "heat flux"),
    "RadiationHeatFlux": ("辐射", "radiation"),
    "LaminarInflow": ("充分发展", "层流入口", "laminar inflow"),
    "Velocity": ("速度入口", "速度"),
    "MassFlow": ("质量流量", "流量"),
    "Pressure": ("压力入口", "压力", "pressure"),
    "NoSlip": ("无滑移", "no slip"),
    "Slip": ("滑移", "slip"),
    "HeatSource": ("热源", "发热", "加热", "heat source"),
    "ThermalInsulation": ("热绝缘", "绝热", "绝缘"),
    "TemperatureBoundary": ("固定温度", "恒温", "温度边界"),
    "HeatRate": ("总功率", "热率", "heat rate"),
    "heat_rate": ("总功率", "热率", "heat rate"),
    "TimeDependent": ("瞬态", "time dependent"),
    "DiffuseSurface": ("辐射", "漫射表面", "发射率"),
    "ThermalContact": ("热接触", "接触热阻", "导热脂", "间隙"),
}


def _field_param_name(key: str) -> str:
    return key.rsplit(".", 1)[-1]


def _safe_param_keyword(pname: str) -> bool:
    """单字母参数名（h/k/E/F 等）不宜作为原文关键词匹配。

    会误命中（h∈'GHz'、k∈'K'、E∈'e'、F∈'f'），把无关数值填进字段；
    规则优先后此类伪命中必须排除，只保留长度>=2 的参数名（P0/U0/ds 等）。
    """
    return len(pname) >= 2


def _feature_from_key(key: str) -> str | None:
    parts = key.split(".")
    for i, p in enumerate(parts):
        if p == "boundary" and i + 2 < len(parts):
            return parts[i + 2]
    return None


def _covered_by_accumulated(f: GuidanceField, accumulated: dict) -> bool:
    """判断某字段是否已被累积信息覆盖（跳过不再问）。"""
    if accumulated.get(f.key):
        return True
    if f.kind in (FieldKind.MODE, FieldKind.SELECTION):
        pname = _field_param_name(f.key)
        kws: list[str] = list(_PARAM_KEYWORDS.get(pname, ()))
        feat = _feature_from_key(f.key)
        if feat and feat in _MODE_KEYWORDS:
            kws += list(_MODE_KEYWORDS[feat])
        if f.suggested_value in _MODE_KEYWORDS:
            kws += list(_MODE_KEYWORDS[f.suggested_value])
        for v in accumulated.values():
            if not v:
                continue
            s = str(v).lower()
            if any(kw and kw.lower() in s for kw in kws):
                return True
    elif f.kind in (FieldKind.VALUE, FieldKind.MATERIAL_PARAM):
        pname = _field_param_name(f.key)
        kws = list(_PARAM_KEYWORDS.get(pname, ()))
        if _safe_param_keyword(pname):
            kws.append(pname)
        for v in accumulated.values():
            if not v:
                continue
            s = str(v).lower()
            if any(kw and kw.lower() in s for kw in kws) and re.search(r"\d", s):
                return True
    return False


def _ask_sort_key(f: GuidanceField) -> tuple:
    kind_order = {FieldKind.MODE: 0, FieldKind.SELECTION: 1,
                  FieldKind.VALUE: 2, FieldKind.MATERIAL_PARAM: 3, FieldKind.FREE_TEXT: 4}
    return (0 if f.required else 1,
            kind_order.get(f.kind, 5),
            -_CONF_WEIGHT.get(f.confidence, 2))


def next_question(ctx: LayerContext, accumulated: dict) -> list[str]:
    """边聊边检索：返回本轮该问的 field.key 队列（1-3 个，None 等价于空）。

    按 COMSOL 依赖顺序排列（mode 先于其参数、selection 先于值），
    跳过已由累积信息覆盖的字段。
    """
    if not ctx.pending:
        return []
    ordered = sorted(ctx.pending, key=lambda k: _ask_sort_key(ctx.field_map[k]))
    q: list[str] = []
    for key in ordered:
        f = ctx.field_map.get(key)
        if f is None or f.status != FieldStatus.PENDING:
            continue
        if _covered_by_accumulated(f, accumulated):
            continue
        q.append(key)
        if len(q) >= 3:
            break
    return q


def missing_required_fields(ctx: LayerContext) -> list[str]:
    """每层只追问"必填但没建议值"的字段（查缺失字段，有建议值的不追问）。

    建议方案已覆盖的字段（required 且有 case/知识库建议值）随方案展示、由用户
    确认或微调，代码不再追问；只有"必填但无建议值"的字段是代码的追问对象。

    返回按 mode/selection 优先排序的 field.key 列表（空 = 本层没有缺失必填）。
    """
    if not ctx.pending:
        return []
    ordered = sorted(ctx.pending, key=lambda k: _ask_sort_key(ctx.field_map[k]))
    missing: list[str] = []
    for key in ordered:
        f = ctx.field_map.get(key)
        if f is None or f.status != FieldStatus.PENDING:
            continue
        if f.required and not (f.suggested_value or "").strip():
            missing.append(key)
    return missing


# ── 结构化抽取 (parse_answer) ────────────────────────────

_NUMBER_UNIT_RE = re.compile(
    r"(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"\s*"
    r"(?:\[([^\]]+)\]|([A-Za-zµμ°\^/\d().·%]+|度|摄氏度|瓦|米|毫米|秒|分钟|小时))?"
)

_UNIT_CN = {
    "度": "degC", "摄氏度": "degC", "瓦": "W", "米": "m", "毫米": "mm",
    "秒": "s", "分钟": "min", "小时": "h", "米每秒": "m/s",
}


def _extract_numbers(text: str) -> list[tuple[str, str]]:
    return [(m.group(1), (m.group(2) or m.group(3) or "")) for m in _NUMBER_UNIT_RE.finditer(text)]


def _make_expr(num: str, unit: str) -> str:
    u = _UNIT_CN.get(unit, unit or "")
    return f"{num}[{u}]" if u else num


def _fill_mode_or_selection(ctx: LayerContext, key: str, text: str) -> FieldFill | None:
    f = ctx.field_map.get(key)
    if f is None:
        return None
    # study_type 类 mode 字段（overall.study_type / solver.study_type）：
    # 用关注点识别关键词全集匹配，用户说"稳态/瞬态/温度循环/参数扫描"都能解析，
    # 不受 suggested_value（可能被 focus 覆盖）限制（D2 兼容）。
    if _field_param_name(key) == "study_type":
        low = text.lower()
        for st, kws in _STUDY_TRIGGERS:
            if any(kw and kw.lower() in low for kw in kws):
                return FieldFill(key=key, value=st, source="user_specified")
    sv = str(f.suggested_value or "")
    kws: list[str] = []
    feat = _feature_from_key(key)
    if feat and feat in _MODE_KEYWORDS:
        kws += list(_MODE_KEYWORDS[feat])
    if sv and sv in _MODE_KEYWORDS:
        kws += list(_MODE_KEYWORDS[sv])
    if sv:
        kws.append(sv)
    chin = "".join(ch for ch in (f.label or "") if "一" <= ch <= "鿿")
    if chin:
        kws.append(chin)
    low = text.lower()
    for kw in kws:
        if kw and kw.lower() in low:
            return FieldFill(key=key, value=sv, source="user_specified")
    return None


def _fill_value(ctx: LayerContext, key: str, text: str, matches: list[tuple[str, str]]) -> FieldFill | None:
    f = ctx.field_map.get(key)
    if f is None or not matches:
        return None
    pname = _field_param_name(key)
    kws = list(_PARAM_KEYWORDS.get(pname, ()))
    if _safe_param_keyword(pname):
        kws.append(pname)
    hit = max((kw for kw in kws if kw and kw.lower() in text.lower()), key=len, default=None)
    if hit is None:
        return None
    num, unit = matches[0]
    return FieldFill(key=key, value=_make_expr(num, unit), unit=unit, source="user_specified")


def _rules_leave_gap(text: str, fills: list[FieldFill], ctx: LayerContext) -> bool:
    """判定规则命中是否留下"缝隙"（命中但置信低，需 LLM 兜底理解）。

    缝隙标准（返回 True → 触发 LLM）：
      - 文本含数值，但规则结果没填上任何 value/material_param 字段
        （用户给了数值，规则却只命中 mode/selection 或没把数值归位 → 低置信）。
    规则结果为空不在本函数判定（调用方在 fills 为空时已直接进 LLM 路径）。
    只有 mode/selection 命中（文本无数值）不算缝隙：那是对建议值的普通确认。
    """
    if not _extract_numbers(text):
        return False
    for f in fills:
        ff = ctx.field_map.get(f.key)
        if ff is not None and ff.kind in (FieldKind.VALUE, FieldKind.MATERIAL_PARAM):
            return False
    return True


def parse_answer(ctx: LayerContext, user_text: str, brain=None,
                 layer_fields=None, case_matches=None) -> FillResult:
    """结构化抽取：规则优先，缝隙才 LLM（阶段 1a 触发策略改造）。

    返回 FillResult（含 fills / layer_hint / intent / confirm_fields）。
    确定性规则是主力，LLM 只在规则解析失败/置信低时介入：
      1) 规则先解析（_parse_answer_deterministic + _intent_from_text）。
      2) 用户"你帮我定"/含糊（intent=unsure）→ 不调 LLM，由案例兜底
         （fallback_suggestion / _adopt_pending_suggestions）处理；但规则已抽到的
         具体值保留（"你定吧，功率按5W"的 5W 不能丢），其余字段再按案例建议兜底。
      3) 纯确认（intent=confirm 且规则无填充）→ 不调 LLM，确认由确认逻辑处理。
      4) 规则命中且明确（无缝隙）→ 直接用规则结果，不调 LLM。
      5) 缝隙（规则 fills 为空 / 命中但置信低）→ 才调 LLM 兜底理解
         （llm_extract_fill）；LLM 失败/不可用/无可用结果 → 退回规则结果。
    - layer_fields / case_matches 供 LLM 上下文使用（默认取 ctx.fields / 空）。
    扫描本层全部字段（含已确认字段）：gathering 填 pending，层确认后用户补充/修改
    数值时也能命中并覆盖已确认字段（D1 收敛后修改依赖此行为）。
    """
    text = (user_text or "").strip()
    if not text:
        return FillResult(fills=[], intent="unsure")

    intent = _intent_from_text(text)
    fills = _parse_answer_deterministic(ctx, text)

    # 1) "你帮我定"/含糊 → 不调 LLM，案例兜底（下游 fallback_suggestion / _adopt_pending_suggestions）。
    #    但规则已解析出的具体值要保留（如"你定吧，功率按5W"里的 5W 不能丢，否则用户给的值被
    #    案例建议覆盖），其余字段仍由下游按案例建议兜底补填。
    if intent == "unsure":
        return FillResult(fills=fills, intent="unsure")

    # 2) 纯确认（规则无填充）→ 不调 LLM，确认由 _is_confirmation / confirm_layer 处理
    if intent == "confirm" and not fills:
        return FillResult(fills=[], intent="confirm")

    # 3) 规则命中且明确（无缝隙）→ 直接用规则结果，不调 LLM
    if fills and not _rules_leave_gap(text, fills, ctx):
        return FillResult(fills=fills, layer_hint=None, intent=intent)

    # 4) 缝隙（规则解析空 / 命中但置信低）→ 才调 LLM 兜底理解。
    #    入口场景理解的分工：先试字段抽取（能填字段就填 llm_extract_fill）；
    #    抽不到具体字段值（用户给的是物理症状，如"加了散热器还是烫"）→ 场景理解
    #    （llm_scene_understanding 推断物理方向：该查什么案例 case_direction /
    #    该追问什么 suggested_questions），结果经 FillResult 透出给 scaffold 处理。
    if brain is not None:
        try:
            raw = llm_extract_fill(ctx, text, layer_fields, case_matches, brain)
            if _llm_extraction_usable(raw):
                llm_fills = [
                    FieldFill(key=it["field_key"], value=it["value"], source="llm_extract")
                    for it in raw["fills"]
                ]
                # LLM 只给层提示/意图而没抽到具体值（fills 为空）时，合并规则结果，
                # 避免用户已给出的具体数值落空；layer_hint/intent/confirm_fields 仍
                # 以 LLM 结果为准。
                if not llm_fills:
                    llm_fills = list(fills)
                if llm_fills:
                    return FillResult(fills=llm_fills, layer_hint=raw["layer_hint"],
                                      intent=raw["intent"], confirm_fields=raw["confirm_fields"])
        except Exception:
            pass  # LLM 异常 → 退回规则结果
        # 字段抽不上 → 场景理解（推断物理方向，供 scaffold 补充检索/追问/记录）
        try:
            scene = llm_scene_understanding(ctx, text, case_matches, brain)
            if _scene_understanding_usable(scene):
                return FillResult(
                    fills=fills, layer_hint=None, intent=intent,
                    physical_clues=scene["physical_clues"],
                    suggested_questions=scene["suggested_questions"],
                    case_direction=scene["case_direction"],
                )
        except Exception:
            pass  # 场景理解异常 → 退回规则结果

    # 5) LLM 不可用 / 失败 / 无可用结果 → 退回规则结果（可能为空）
    return FillResult(fills=fills, layer_hint=None, intent=intent)


def _parse_answer_deterministic(ctx: LayerContext, text: str) -> list[FieldFill]:
    """确定性关键词抽取（规则优先的主力解析器）。

    规则返回空 / 置信低（_rules_leave_gap）时，parse_answer 才转调 LLM 兜底。
    """
    fills: list[FieldFill] = []
    keys = [k for k in ctx.field_map if k in ctx.field_map]

    # 1) mode / selection 关键词
    for key in keys:
        f = ctx.field_map[key]
        if f.kind in (FieldKind.MODE, FieldKind.SELECTION):
            fill = _fill_mode_or_selection(ctx, key, text)
            if fill:
                fills.append(fill)

    # 2) value / material_param 数值抽取（最长关键词命中者优先拿数值）
    matches = _extract_numbers(text)
    if matches:
        cands: list[tuple[int, str]] = []
        for key in keys:
            f = ctx.field_map[key]
            if f.kind not in (FieldKind.VALUE, FieldKind.MATERIAL_PARAM):
                continue
            pname = _field_param_name(key)
            kws = list(_PARAM_KEYWORDS.get(pname, ()))
            if _safe_param_keyword(pname):
                kws.append(pname)
            hit = max((kw for kw in kws if kw and kw.lower() in text.lower()), key=len, default=None)
            if hit:
                cands.append((len(hit), key))
        cands.sort(key=lambda x: -x[0])
        unused = list(matches)
        for _, key in cands:
            if not unused:
                break
            fill = _fill_value(ctx, key, text, unused)
            if fill:
                unused.pop(0)
                fills.append(fill)
    return fills


# ── LLM 抽取 / 归位 (阶段 1a) ─────────────────────────────

_LLM_INTENTS = ("answer", "confirm", "modify", "unsure")


def _parse_llm_json(content) -> dict | None:
    """容错解析 LLM 返回的 JSON：直接解析 → ```json 代码块 → 首 { 到末 } 跨度。

    全部失败返回 None（调用方走确定性兜底）。
    """
    if not content or not str(content).strip():
        return None
    raw = str(content).strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, ValueError):
        pass
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
    if m:
        try:
            obj = json.loads(m.group(1).strip())
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, ValueError):
            pass
    m = re.search(r"\{[\s\S]*\}", raw)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, ValueError):
            pass
    return None


def _empty_fill_result() -> dict:
    """LLM 失败时的空结构（intent=unsure → 调用方判定不可用 → 确定性兜底）。"""
    return {"fills": [], "layer_hint": None, "intent": "unsure", "confirm_fields": []}


def _resolve_fill_key(ctx: LayerContext, field_key: str, layer_fields) -> str | None:
    """把 LLM 给出的 field_key 归位到真实字段 key。

    优先级：本层已知字段 → 同层前缀透传（LLM 可补充当前层未知参数）→
    按参数名/中文标签模糊匹配已知字段。无法归位返回 None。
    """
    key = str(field_key or "").strip()
    if not key:
        return None
    if key in ctx.field_map:
        return key
    if key.split(".")[0] == ctx.key:
        return key
    pname = key.rsplit(".", 1)[-1].lower()
    for f in (layer_fields or ctx.fields):
        label = str(f.label or "").lower()
        if f.key.rsplit(".", 1)[-1].lower() == pname or label == key.lower() or label == pname:
            return f.key
    return None


def _normalize_fill_result(obj, ctx: LayerContext, layer_fields) -> dict:
    """把 LLM 解析出的 JSON 归一化为标准返回结构，字段 key 归位/过滤。"""
    out = {"fills": [], "layer_hint": None, "intent": "answer", "confirm_fields": []}
    if not isinstance(obj, dict):
        return out
    hint = obj.get("layer_hint")
    out["layer_hint"] = str(hint).strip() if hint else None
    intent = str(obj.get("intent") or "").strip()
    out["intent"] = intent if intent in _LLM_INTENTS else "answer"
    cf = obj.get("confirm_fields")
    out["confirm_fields"] = [str(k) for k in cf] if isinstance(cf, list) else []
    for it in obj.get("fills") or []:
        if not isinstance(it, dict):
            continue
        fk = it.get("field_key") or it.get("key")
        val = it.get("value")
        if fk is None or val is None:
            continue
        resolved = _resolve_fill_key(ctx, fk, layer_fields)
        if resolved is None:
            continue
        out["fills"].append({"field_key": resolved, "value": str(val)})
    return out


def _build_extract_prompt(ctx: LayerContext, layer_fields, case_matches) -> str:
    """构造 LLM 抽取的系统提示词：任务 + JSON 契约 + 当前层字段清单 + 匹配案例。"""
    L = [
        "[SYSTEM] 你是 COMSOL 建模引导助手的信息抽取模块。",
        "从用户的一句话回答中抽取结构化信息。只输出一个 JSON 对象，不要任何其他文字、解释或代码块标记。",
        "JSON 格式：",
        '{"fills": [{"field_key": "...", "value": "..."}], "layer_hint": "..." 或 null, '
        '"intent": "answer"|"confirm"|"modify"|"unsure", "confirm_fields": ["..."]}',
        "字段说明：",
        "  - fills: 用户回答中明确给出的字段值。field_key 优先用下方字段清单里的 key；",
        "    用户说口语时（如'10mm见方'=边长、'1m/s'=风速）你负责归位到最合适的字段；",
        '    若清单里没有合适字段但确实是当前层信息，可用 "<层key>.<参数名>" 形式补充。',
        '    value 带单位（如 "10mm"、"1m/s"、"3[W]"）。',
        "  - layer_hint: 用户回答主要属于哪一层：overall/geometry/physics/material/boundary/solver；无法判断给 null。",
        "  - intent: answer=提供新信息; confirm=确认; modify=修改已有值; unsure=不知道/不确定。",
        "  - confirm_fields: 用户在明确确认哪些字段（用 field key）。",
        f"当前层: {ctx.key} ({ctx.title})。",
        "当前层字段清单（key | 中文名 | 建议值 | 单位）：",
    ]
    for f in (layer_fields or ctx.fields):
        L.append(f"  - {f.key} | {f.label} | 建议: {f.suggested_value or '—'} | 单位: {f.unit or '—'}")
    if case_matches:
        L.append("匹配案例（参考上下文，不要照抄其建议值）：")
        for c in list(case_matches)[:3]:
            cid = c.case_id if hasattr(c, "case_id") else c.get("case_id", "?")
            L.append(f"  - {cid}")
    return "\n".join(L)


def llm_extract_fill(ctx: LayerContext, user_text: str, layer_fields,
                     case_matches, brain) -> dict:
    """调用 LLM 抽取/归位用户回答，返回结构化 dict（阶段 1a）。

    返回: {"fills": [{"field_key", "value"}], "layer_hint", "intent", "confirm_fields"}
    brain 由外部（scaffold）注入，便于测试用 mock。
    容错：LLM 返回坏 JSON / 抛异常 → 返回空结构（intent=unsure），调用方据此
    走确定性兜底，不崩溃。
    """
    fields = layer_fields if layer_fields is not None else ctx.fields
    prompt = _build_extract_prompt(ctx, fields, case_matches)
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": user_text},
    ]
    try:
        resp = brain.chat(messages)
        content = (resp or {}).get("content")
    except Exception:
        content = None
    obj = _parse_llm_json(content)
    if obj is None:
        return _empty_fill_result()
    return _normalize_fill_result(obj, ctx, fields)


def _llm_extraction_usable(raw) -> bool:
    """LLM 结果是否可用：有 fills / layer_hint / 明确意图（confirm|modify）。"""
    if not isinstance(raw, dict):
        return False
    if raw.get("fills") or raw.get("layer_hint"):
        return True
    return raw.get("intent") in ("confirm", "modify")


# ── 入口场景理解 (缝隙 → LLM 推断物理方向) ──────────────

def _build_scene_prompt(ctx, case_matches) -> str:
    """构造场景理解的系统提示词：让 LLM 推断物理方向而非填字段。"""
    L = [
        "[SYSTEM] 你是 COMSOL 建模引导助手的场景理解模块。",
        "用户说的是一句物理症状描述（如'加了散热器还是烫'），规则解析不出任何字段值。",
        "不要试图填字段，而是推断背后的物理方向，输出 JSON：",
        '{"physical_clues": ["...", "..."], "suggested_questions": ["...", "..."], '
        '"case_direction": ["...", "..."]}',
        "字段说明：",
        "  - physical_clues: 1-3 条最可能的物理原因推断（中文，如'可能是接触热阻问题'）。",
        "  - suggested_questions: 1-3 个最该追问用户的澄清问题（中文，如'芯片和散热器之间用了导热硅脂吗？'）。",
        "  - case_direction: 1-3 个值得补充检索的英文方向词（如 thermal_contact / heat_sink_conjugate），"
        "用于引导案例库检索，必须在知识库可检索文本中出现过（如 thermal_contact、contact_resistance、"
        "heat_sink、conjugate、microchannel、forced_convection、natural_convection、joule_heating、"
        "bioheat、thermal_stress、electrostatic、magnetostatic 等）。",
        "只输出一个 JSON 对象，不要任何其他文字、解释或代码块标记。",
        f"当前层: {ctx.key} ({ctx.title})。",
    ]
    if case_matches:
        L.append("当前匹配案例（参考上下文，不要照抄）：")
        for c in list(case_matches)[:3]:
            cid = c.case_id if hasattr(c, "case_id") else c.get("case_id", "?")
            L.append(f"  - {cid}")
    return "\n".join(L)


def _normalize_scene_result(obj) -> dict:
    """把 LLM 场景理解 JSON 归一化为标准结构（全空 = 不可用）。"""
    out = {"physical_clues": [], "suggested_questions": [], "case_direction": []}
    if not isinstance(obj, dict):
        return out
    for key in ("physical_clues", "suggested_questions", "case_direction"):
        vals = obj.get(key)
        if not isinstance(vals, list):
            continue
        cleaned = []
        for v in vals:
            s = str(v).strip()
            if s and s not in cleaned:
                cleaned.append(s)
        out[key] = cleaned[:3]
    return out


def _scene_understanding_usable(scene: dict) -> bool:
    """场景理解结果是否可用：至少有一条线索/追问/方向词。"""
    if not isinstance(scene, dict):
        return False
    return bool(scene.get("physical_clues") or scene.get("suggested_questions")
                or scene.get("case_direction"))


def llm_scene_understanding(ctx: LayerContext, user_text: str, cases,
                            brain) -> dict:
    """入口场景理解：规则解析为缝隙时，LLM 推断物理方向（该查什么案例/该追问什么）。

    返回（未做字段抽取）:
      {"physical_clues": [...], "suggested_questions": [...], "case_direction": [...]}
    分工：字段抽取（llm_extract_fill）负责'能填字段就填'；场景理解负责'填不了就理解方向'，
    产出供 scaffold 做补充检索（case_direction）、追问（suggested_questions）、
    记录线索（physical_clues → state）——不直接改字段值。
    容错：LLM 坏 JSON / 抛异常 / 无可用结果 → 返回全空结构，调用方不崩溃。
    """
    prompt = _build_scene_prompt(ctx, cases)
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": str(user_text or "")},
    ]
    try:
        resp = brain.chat(messages)
        content = (resp or {}).get("content")
    except Exception:
        content = None
    obj = _parse_llm_json(content)
    if obj is None:
        return {"physical_clues": [], "suggested_questions": [], "case_direction": []}
    return _normalize_scene_result(obj)


def retrieve_cases_by_direction(directions: list, top_k: int = 3) -> list[CaseMatch]:
    """按场景理解的 case_direction 补充检索：方向词作为可检索信号驱动 score_case。

    'added' 前缀（语义为补充信号，不污染 _initial_input 覆盖判断）进入
    _case_text 参与 token 命中加分；若方向词全部落空（返回空），回退到
    当前默认检索结果，保证补充检索永不静默掏空案例。
    """
    acc: dict = {"_initial_input": " ".join(str(d) for d in (directions or [])),
                 "_conversation": " ".join(str(d) for d in (directions or []))}
    for d in (directions or []):
        acc[f"added.{d}"] = d
    res = retrieve_cases(acc, top_k=top_k)
    if res:
        return res
    return retrieve_cases({"_initial_input": "", "_conversation": ""}, top_k=top_k)


def _intent_from_text(text: str) -> str:
    """确定性兜底的意图判定（LLM 缺省/失败时使用）。

    P1-1 触发机制：口径与 scaffold._is_confirmation 保持一致——纯口语确认
    （"可以/好/是的/行"等）归 confirm，避免纯确认误走缝隙路径触发 LLM。
    修改优先于确认：含"改成/调整为/改"等修改句式时归 modify，避免"可以改成X"
    被误判为纯确认；委托/含糊归 unsure（案例兜底，不调 LLM）。
    """
    t = (text or "").strip().lower()
    if any(m in t for m in ("修改", "改成", "改为", "换成", "调整为", "调成", "补", "改")):
        return "modify"
    if any(m in t for m in ("不知道", "不清楚", "不确定", "帮我定", "你定",
                            "你决定", "看着办", "说了算", "按你说", "按你的",
                            "听你的", "照你说的", "你来安排", "随便", "跳过",
                            "skip", "unknown", "n/a")):
        return "unsure"
    if any(m in t for m in ("确认", "可以", "同意", "没问题", "没问题了", "是的",
                            "采纳", "可以了", "ok", "yes", "y", "好", "行")):
        return "confirm"
    return "answer"


# ── 保底机制 ─────────────────────────────────────────────

_MODEL_TREE_CACHE: dict | None = None


def _load_model_tree() -> dict:
    global _MODEL_TREE_CACHE
    if _MODEL_TREE_CACHE is not None:
        return _MODEL_TREE_CACHE
    try:
        with open(_MODEL_TREE_PATH, "r", encoding="utf-8") as fp:
            _MODEL_TREE_CACHE = json.load(fp)
    except (json.JSONDecodeError, IOError):
        _MODEL_TREE_CACHE = {}
    return _MODEL_TREE_CACHE


def _model_tree_default(field: GuidanceField) -> str:
    """案例没给该参数值时，从 comsol_model_tree.json 的特征默认参数兜底。"""
    tree = _load_model_tree()
    pname = _field_param_name(field.key)
    feat = _feature_from_key(field.key)
    if not tree or not feat:
        return ""
    for node in tree.values():
        fnode = (node.get("features") or {}).get(feat)
        if not fnode:
            continue
        p = (fnode.get("parameters") or {}).get(pname)
        if isinstance(p, dict):
            if p.get("value") is not None:
                return str(p["value"])
            if p.get("default") is not None:
                return str(p["default"])
    return ""


def fallback_suggestion(field: GuidanceField) -> dict:
    """保底：用户说"不知道/你定" → 取知识库建议值 + 来源标注。"""
    value = field.suggested_value or ""
    if not value:
        value = _model_tree_default(field)
    if not value:
        value = f"<{field.key} 默认>"
    return {
        "value": value,
        "source": "agent_inferred",
        "evidence": f"案例 {field.source_case} 标准设置" if field.source_case else "知识库特征默认值",
        "confidence": field.confidence,
    }


# ── 层确认 ───────────────────────────────────────────────

def accumulate_layer(ctx: LayerContext, state) -> None:
    """每层信息写入 SessionState（field_values / field_source 已在对话中写入）。

    此处同步 ctx.values 快照，并把仍未标记的字段标记为已确认。
    """
    for f in ctx.fields:
        if f.key in (state.field_values or {}):
            ctx.values[f.key] = state.field_values[f.key]
            if f.status == FieldStatus.PENDING:
                f.status = FieldStatus.CONFIRMED


def confirm_layer(ctx: LayerContext, state) -> LayerReport:
    """层确认：陈列本层已确认值（含来源标注），用户确认后 status=done。"""
    accumulate_layer(ctx, state)
    report = LayerReport(layer=ctx.key)
    for f in ctx.fields:
        if f.key not in (state.field_values or {}):
            continue
        val = state.field_values[f.key]
        src = state.field_source.get(f.key, {}) or {}
        entry = {
            "key": f.key,
            "label": f.label,
            "value": val,
            "source_case": src.get("source_case", f.source_case),
            "confidence": src.get("confidence", f.confidence),
            "source": src.get("source", "user_specified"),
        }
        if f.status == FieldStatus.KB_SUGGESTED:
            report.kb_suggested.append(entry)
        elif f.status == FieldStatus.SKIPPED:
            report.skipped.append(entry)
        else:
            report.confirmed.append(entry)
    ctx.status = LayerStatus.DONE
    return report


# ── 每层量级验证（增量，喂给挑战门控） ───────────────────

_MAGNITUDE_PARAM_MAP = {
    "h": "convection_coefficient",
    "P0": "heat_source_power",
    "power": "heat_source_power",
    "Pin": "heat_source_power",
    "T0": "temperature",
    "Text": "temperature",
    "k": "thermal_conductivity",
    "Cp": "specific_heat",
}


def validate_layer_values(state, layer_key: str, scene: str = "分层引导") -> list[dict]:
    """把某层 field_values 里可量化的参数喂给 validate_magnitude（逐层累积）。"""
    from .tools.magnitude_validate import validate_magnitude  # 延迟导入避免启动开销
    results: list[dict] = []
    for k, v in (state.field_values or {}).items():
        if not k.startswith(layer_key + ".") or not v:
            continue
        pname = _field_param_name(k)
        param = _MAGNITUDE_PARAM_MAP.get(pname)
        if not param:
            continue
        m = re.search(r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", str(v))
        if not m:
            continue
        try:
            r = validate_magnitude.run(param_name=param, value=float(m.group(1)),
                                       unit="", scene=scene)
            if isinstance(r, dict) and r.get("param_name"):
                results.append(r)
        except Exception:
            continue
    return results


# ── 汇总 (assemble_plan) ────────────────────────────────

_INDEX_SEG = re.compile(r"^(\w+)\[(\d+)\]$")
_APPEND_SEG = re.compile(r"^(\w+)\[\]$")


def _set_at_path(obj: dict, path: str, value) -> dict:
    segs = path.split(".")
    cur = obj
    for i, seg in enumerate(segs):
        a = _APPEND_SEG.match(seg)
        if a:
            name = a.group(1)
            if name not in cur or not isinstance(cur[name], list):
                cur[name] = []
            cur[name].append(value)
            return obj
        m = _INDEX_SEG.match(seg)
        last = i == len(segs) - 1
        if m:
            name, idx = m.group(1), int(m.group(2))
            if name not in cur or not isinstance(cur[name], list):
                cur[name] = []
            while len(cur[name]) <= idx:
                cur[name].append({} if not last else None)
            if last:
                cur[name][idx] = value
            else:
                if not isinstance(cur[name][idx], dict):
                    cur[name][idx] = {}
                cur = cur[name][idx]
        else:
            if last:
                cur[seg] = value
            else:
                if seg not in cur or not isinstance(cur[seg], dict):
                    cur[seg] = {}
                cur = cur[seg]
    return obj


def _is_param_path(path: str) -> bool:
    return ".parameters." in path


def _wrap_param(value, src: dict) -> dict:
    if isinstance(value, dict) and "expression" in value:
        d = dict(value)
        d.setdefault("source", "agent_inferred")
        return d
    return {
        "expression": str(value),
        "source": src.get("source", "agent_inferred"),
        "confidence": src.get("confidence", "medium"),
        "evidence": src.get("evidence", f"案例 {src.get('source_case', '')} 标准设置"),
    }


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _title(state) -> str:
    q = str(state.mentioned_factors.get("_initial_input", "") or "")
    short = q if len(q) <= 40 else q[:40] + "…"
    return f"{short} 边界条件配置"


# B 引擎 MODE_REQUIRED_FEATURES 对齐 (缺少 mode 即报错)
_MODE_REQUIRED_FEATURES = {
    "HeatFluxBoundary", "BoundaryLoad", "Inlet", "Wall",
    "Port", "LumpedPort", "CoaxialPort",
}
# feature → mode 选择器在 COMSOL 属性中的键 (B 引擎 _mode_value 读取)
_MODE_KEY_BY_FEATURE = {
    "HeatFluxBoundary": "HeatFluxType",
    "Inlet": "BoundaryCondition",
    "Wall": "WallCondition",
    "BoundaryLoad": "forceType",
    "Port": "PortType",
    "LumpedPort": "PortType",
    "CoaxialPort": "type",
}


def _infer_mode(fname: str, params: dict) -> dict:
    """知识库映射省略 mode 时为 mode 必填特征补默认值（按已有参数推断）。

    bc_schema 要求 mode 必填特征带 source 标注（required ["*Type", "source"]），
    这里统一补 agent_inferred 来源，保证产出 JSON 通过 schema 校验。
    """
    src = {"source": "agent_inferred", "confidence": "medium",
           "evidence": "知识库映射省略 mode, 按已有参数推断的默认模式"}
    if fname == "HeatFluxBoundary":
        if "q0_input" in params:
            return {"HeatFluxType": "GeneralInwardHeatFlux", "source": src}
        return {"HeatFluxType": "ConvectiveHeatFlux", "source": src}
    if fname in ("Inlet",):
        if "U0in" in params:
            return {"BoundaryCondition": "Velocity", "source": src}
        if "p0" in params:
            return {"BoundaryCondition": "Pressure", "source": src}
        if "mfr" in params:
            return {"BoundaryCondition": "MassFlow", "source": src}
        if "Uav" in params or "LaminarInflowOption" in params:
            return {"BoundaryCondition": "LaminarInflow", "source": src}
        return {"BoundaryCondition": "LaminarInflow", "source": src}
    if fname == "Wall":
        return {"WallCondition": "NoSlip", "source": src}
    if fname == "BoundaryLoad":
        return ({"forceType": "Pressure", "source": src} if "pressure" in params
                else {"forceType": "ForceArea", "source": src})
    if fname == "CoaxialPort":
        return {"type": "TEM", "source": src}
    return {"type": "", "source": src}


def _ensure_plan_complete(plan: dict) -> None:
    """补 B 引擎必填但知识库映射常省略的默认值（Outlet p0 / selections.names / mode / source）。"""
    for pi in plan.get("physics_interfaces", []):
        # bc_schema 要求 InitialValues 属 initial_conditions（不在 boundary_conditions）：
        # 把 boundary_conditions 中的 InitialValues 条目规范化挪到 initial_conditions。
        kept, init_values = [], []
        for bc in pi.get("boundary_conditions", []):
            if isinstance(bc, dict) and bc.get("feature_name") == "InitialValues":
                init_values.append(bc)
            else:
                kept.append(bc)
        if init_values:
            pi["boundary_conditions"] = kept
            ics = pi.setdefault("initial_conditions", [])
            for iv in init_values:
                if not iv.get("selections") or not iv["selections"].get("names"):
                    iv["selections"] = {"names": ["sel_auto"]}
                ics.append(iv)
        for bc in pi.get("boundary_conditions", []):
            if not bc.get("selections") or not bc["selections"].get("names"):
                bc["selections"] = {"names": ["sel_auto"]}
            fname = bc.get("feature_name", "")
            params = bc.setdefault("parameters", {})
            if fname == "Outlet" and not params.get("p0"):
                params["p0"] = {"expression": "0[Pa]", "source": "default", "confidence": "high"}
            # mode 必填特征: type→特征键别名, 缺失则按参数推断默认
            if fname in _MODE_REQUIRED_FEATURES:
                mode = bc.get("mode")
                if not isinstance(mode, dict) or not mode:
                    bc["mode"] = _infer_mode(fname, params)
                else:
                    mk = _MODE_KEY_BY_FEATURE.get(fname)
                    if mk and mk not in mode and mode.get("type"):
                        mode[mk] = mode["type"]
                    # 用户/KB 提供的 mode 若缺 source（schema 必填），补 agent_inferred 标注
                    if not mode.get("source"):
                        mode["source"] = {"source": "agent_inferred", "confidence": "medium",
                                          "evidence": "模式标注由 Agent 补全"}
            # 对流热通量: 别名参数 (convective_heat_transfer_coefficient→h) + 补默认 Text
            if fname == "HeatFluxBoundary" and \
                    (bc.get("mode") or {}).get("HeatFluxType") == "ConvectiveHeatFlux":
                if not params.get("h") and params.get("convective_heat_transfer_coefficient"):
                    params["h"] = params["convective_heat_transfer_coefficient"]
                if not params.get("h"):
                    params["h"] = {"expression": "10[W/(m^2*K)]", "source": "default",
                                   "confidence": "medium"}
                if not params.get("Text"):
                    params["Text"] = {"expression": "298.15[K]", "source": "default",
                                      "confidence": "high"}
            for pk, pv in params.items():
                if isinstance(pv, dict) and not pv.get("source"):
                    pv["source"] = "agent_inferred"
        # material_assignments 必填 selections（schema required），材料层抽取常只回填
        # material.name/source/parameters → 缺 selections 时补默认域选择。
        for ma in pi.get("material_assignments") or []:
            if isinstance(ma, dict):
                sel = ma.get("selections")
                if not isinstance(sel, dict) or not sel.get("names"):
                    ma["selections"] = {"names": ["sel_auto"]}


def assemble_plan(state) -> dict:
    """全层完成后汇总为到参数级的建模方案（BC Schema 实例雏形）。

    逐层把 field_values 按 path 回填到 manual 的结构上，产出：
      - metadata（tags / description / matched_cases / reasoning_summary）
      - physics_interfaces（含真实 material_assignments、initial_conditions）
      - couplings
      - global_solver_settings
      - 新增可选 metadata.geometry（L1 产出的几何参数，B 引擎可读）
    """
    manual = state.manual or {}
    plan: dict = {
        "schema_version": "1.0",
        "metadata": {
            "title": _title(state),
            "description": "",
            "tags": {},
            "generated_at": _now_iso(),
            "user_query": str(state.mentioned_factors.get("_initial_input", "") or ""),
            "matched_cases": [],
            "reasoning_summary": "",
        },
        "physics_interfaces": [],
        "couplings": [],
        "global_solver_settings": {},
    }

    # 回填字段值
    fields_by_layer = manual.fields_by_layer or {}
    for fields in fields_by_layer.values():
        for f in fields:
            if f.key not in (state.field_values or {}):
                continue
            value = state.field_values[f.key]
            if value in (None, ""):
                continue
            if _is_param_path(f.path):
                value = _wrap_param(value, state.field_source.get(f.key, {}) or {})
            _set_at_path(plan, f.path, value)

    # matched_cases / reasoning_summary
    matched = []
    for c in (manual.matched_cases or []):
        cid = c.case_id if hasattr(c, "case_id") else c.get("case_id")
        if cid and cid not in matched:
            matched.append(cid)
    plan["metadata"]["matched_cases"] = matched
    layers_desc = []
    for ls in LAYERS:
        vals = [str(v) for k, v in (state.field_values or {}).items()
                if k.startswith(ls.key + ".") and v]
        if vals:
            layers_desc.append(f"{ls.key}: {'; '.join(vals[:6])}")
    plan["metadata"]["reasoning_summary"] = "；".join(layers_desc) or "分层引导完成"

    _ensure_plan_complete(plan)

    # D2: 关注点识别 → 最终方案传导。detect_focus 判定的 study_type 写入
    # global_solver_settings.study_type 与 metadata.tags.study_type；
    # 用户显式指定（source=user_specified）的求解类型优先，不覆盖。
    focus = state.focus_profile
    if isinstance(focus, dict) and focus.get("study_type"):
        fst = focus["study_type"]
        gss = plan["global_solver_settings"]
        st_src = (state.field_source or {}).get("solver.study_type", {}) or {}
        if gss.get("study_type") != fst and st_src.get("source") != "user_specified":
            gss["study_type"] = fst
        if gss.get("study_type") == "time_dependent":
            ts = gss.setdefault("time_settings", {})
            if not ts.get("time_range"):
                ts["time_range"] = str(state.field_values.get("solver.time_range")
                                       or "range(0,60,3600)")
                ts.setdefault("time_unit", "s")
        tags = plan["metadata"].setdefault("tags", {})
        ov_src = (state.field_source or {}).get("overall.study_type", {}) or {}
        if tags.get("study_type") != fst and ov_src.get("source") != "user_specified":
            tags["study_type"] = fst

    return plan


def build_verification_query(state) -> str:
    """构造 verifying 阶段的反例/量级检索 query（覆盖比只用初始描述更全）。"""
    parts = [str(state.mentioned_factors.get("_initial_input", "") or "")]
    for k, v in (state.field_values or {}).items():
        if v:
            parts.append(f"{_field_param_name(k)}={v}")
    return " ".join(p for p in parts if p)[:500]


# ── 建议方案数据存储 (方案 A) ─────────────────────────────
# 每层建议方案生成时完整存进 state.proposal_data（字段值 + 来源 + 解释），
# 对话只展示精简清单（label = value [来源]），用户追问"为什么/这是什么"时
# 从存储调出完整解释（get_proposal_detail），不重新生成、不占用展示上下文。

# 参数名的中文物理含义（"这是什么/为什么" 的解释来源）
_PARAM_DESCRIPTIONS: dict[str, str] = {
    "P0": "发热总功率；COMSOL Heat Source 按 Heat rate 模式把总功率均匀分配到芯片域体积，"
          "比热流密度更贴近芯片整体发热的物理事实。",
    "Q0": "体热源功率密度（W/m^3），用于发热分布在体积内的场景。",
    "Qb_input": "边界热源/热流密度（W/m^2），用于发热集中在表面而非体积的场景。",
    "q0_input": "向内热通量（W/m^2），已知表面热流密度时使用。",
    "h": "对流换热系数，决定边界与环境之间的换热强度；自然对流典型 5~15 W/(m^2*K)，"
         "风扇强制对流更高，经验值会显著影响温度结果。",
    "Text": "环境温度（Ambient temperature），对流换热边界的环境侧参考温度。",
    "T0": "初始/固定温度；温度边界或瞬态初始场需要。",
    "Tustr": "流入温度（Inflow 边界），共轭传热中流体入口的温度，通常取环境温度。",
    "U0": "入口平均流速，决定对流换热的强度。",
    "Uav": "充分发展层流入口的平均速度，Fully Developed Flow 模式用 Uav 指定，"
           "避免显式建模入口段（长直通道 L/D>>1 时合理）。",
    "U0in": "入口流速，Velocity 入口边界使用。",
    "epsilon_rad": "表面发射率，决定表面辐射换热强度；抛光金属约 0.05-0.1，"
                   "黑漆/阳极氧化表面 0.8-0.95，忽略辐射可能使温升偏高 10°C 以上。",
    "ds": "薄层/间隙厚度，用于 Thermal Contact 等效薄阻层建模，决定接触热阻大小。",
    "k": "导热系数（W/(m*K)），材料的导热能力。",
    "rho": "材料密度（kg/m^3）。",
    "Cp": "比热容（J/(kg*K)），材料的储热能力。",
    "p0": "出口压力，压力出口边界默认 0[Pa]。",
    "V0": "激励电压（电势），用于电势边界。",
    "Pin": "输入功率，端口/线圈的激励功率。",
    "time_range": "瞬态求解的时间范围，决定仿真跨度和采样时刻。",
    "frequency": "工作频率，频域/瞬态求解的激励频率。",
    "relative_tolerance": "相对容差，求解器收敛精度要求。",
    "source_mode": "热源模式：Heat rate（总功率）按体积均匀分布，Heat Flux（热流密度）按面积分布。",
}

# mode/selection 建议值本身的中文含义
_MODE_VALUE_DESCRIPTIONS: dict[str, str] = {
    "stationary": "稳态求解：关注最终平衡温度（如结温会不会超过阈值），忽略瞬态过程。",
    "time_dependent": "瞬态求解：关注升温过程、温度循环、长期运行的寿命问题。",
    "frequency_transient": "频域瞬态：微波/射频加热过程，激励按频率变化。",
    "frequency_stationary": "频域稳态：关注频域响应（S参数/谐振）。",
    "frequency_domain": "频域求解：以激励频率为参数求解稳态响应。",
    "parametric": "参数扫描：对比不同参数下的结果（如不同风速）。",
    "heat_transfer": "传热接口族：处理固体导热、对流与辐射的耦合传热。",
    "conjugate_heat_transfer": "共轭传热：固体导热与流体对流耦合，必须同时建固体域和流体域。",
    "fluid_dynamics": "流体力学接口：描述空气/水的流动与对流换热。",
    "structural_mechanics": "结构力学接口：热应力/变形等。",
    "electromagnetics": "电磁接口族：电场/磁场/射频/微波源。",
}


def _rationale_for_field(f: GuidanceField) -> str:
    """从来源案例 bc_schema_mapping 的 rationale 字段取设计依据（边界/物理接口）。

    边界字段 key 形如 boundary.<tag>.<feature>.<idx>.<param> → 对应
    physics_interfaces[i].boundary_conditions[idx].rationale；物理接口字段 →
    physics_interfaces[i].rationale。取不到返回空串。
    """
    if not f.source_case:
        return ""
    case = next((c for c in load_cases() if (c.get("case_id") or "") == f.source_case), None)
    if case is None:
        return ""
    mapping = case.get("bc_schema_mapping") or {}
    parts = f.key.split(".")
    try:
        if len(parts) >= 4 and parts[0] == "boundary":
            tag, feature, idx = parts[1], parts[2], parts[3]
            for pi in mapping.get("physics_interfaces", []) or []:
                if pi.get("tag") != tag:
                    continue
                bcs = pi.get("boundary_conditions", []) or []
                if idx.isdigit() and int(idx) < len(bcs) \
                        and bcs[int(idx)].get("feature_name") == feature:
                    r = bcs[int(idx)].get("rationale")
                    if r:
                        return str(r)
        if len(parts) >= 2 and parts[0] == "physics":
            for cand_tag in (parts[1], parts[2] if len(parts) > 2 else ""):
                for pi in mapping.get("physics_interfaces", []) or []:
                    if pi.get("tag") == cand_tag and pi.get("rationale"):
                        return str(pi["rationale"])
    except (TypeError, ValueError):
        pass
    return ""


def _field_explanation(f: GuidanceField, value: str) -> str:
    """为该字段生成"为什么/这是什么"的简要解释（数据存储用，不进对话展示）。

    优先级：参数描述 → mode/selection 值描述 → 案例 bc_schema_mapping 的
    rationale → 通用模板。解释随字段值确定，不依赖 LLM、不重新生成。
    """
    label = f.label or _field_param_name(f.key)
    val = value or "（未定）"
    src = f"案例 {f.source_case}" if f.source_case else "知识库"
    pname = _field_param_name(f.key)
    head = f"「{label}」建议值 {val}，来自{src} 的标准设置"
    desc = _PARAM_DESCRIPTIONS.get(pname)
    if not desc and f.kind in (FieldKind.MODE, FieldKind.SELECTION):
        desc = _MODE_VALUE_DESCRIPTIONS.get(str(value or "").strip())
    if not desc:
        desc = _rationale_for_field(f)
    if not desc:
        kws = _PARAM_KEYWORDS.get(pname)
        if kws:
            desc = f"该参数即「{'、'.join(list(kws)[:2])}」相关设置。"
        else:
            desc = f"该字段按{src}的标准做法给出建议值。"
    return f"{head}。{desc}"


# ── 提示生成 ─────────────────────────────────────────────

def build_layer_proposal(ctx: LayerContext, state) -> list[dict]:
    """生成该层建议方案（来自匹配案例的字段值，案例兜底）。

    每条: {key, label, value, source_case, required, kind}。
      - 已确认/已填字段 → 取用户或已确认值
      - 待填字段 → 取案例建议值（fallback_suggestion 兜底到知识库特征默认）
    这就是每层"建议方案"的来源：从匹配案例的 bc_schema_mapping 投影到参数级字段，
    每个字段的建议值即案例的标准设置（阶段 1b 引导产出）。

    方案 A：生成的同时把完整数据（字段值 + 来源 + 解释）存进 state.proposal_data，
    对话只消费本函数返回的精简清单，解释内容按需由 get_proposal_detail 调出。
    """
    proposal: list[dict] = []
    for f in ctx.fields:
        if f.status != FieldStatus.PENDING and f.key in (state.field_values or {}):
            value = state.field_values[f.key]
        else:
            value = fallback_suggestion(f)["value"]
        proposal.append({
            "key": f.key,
            "label": f.label,
            "value": value,
            "source_case": f.source_case,
            "required": f.required,
            "kind": str(f.kind),
        })
    if state is not None:
        state.proposal_data[ctx.key] = _build_proposal_data(ctx, state)
    return proposal


def build_guidance_prompt(ctx: LayerContext, state, entry: bool = False) -> str:
    """生成注入 LLM 的 [LAYER-ELICIT] 系统提示（建议方案 + 请用户确认/调整）。

    entry 语义（区分"层首次进入"与"继续引导"，由 scaffold 用 proposal_shown 驱动）：
      - entry=True（每层首次进入）：把匹配案例的建议方案整体呈现给用户（阶段 1b 引导
        产出）。用户只需'确认'或'微调'。建议值来自匹配案例的字段值（案例兜底）。
      - entry=False（该层已进入过、建议方案已呈现）：继续引导本轮交互，不重复整张
        建议方案表，避免 LLM 每次只回'已确认'壳。

    交互语义（scaffold 在代码层确定性处理）：
      - 用户'确认/同意/可以' → 采纳全部建议
      - 用户'X改成Y'/'X是Y' → 只改该字段，其余保留建议
      - 用户'你帮我定'/含糊 → 直接采纳案例建议（标注'基于案例 X 的建议'）
    """
    L = [f"[SYSTEM] [LAYER-{ctx.index}] 当前层: {ctx.title} (key={ctx.key})",
         f"本层目标: {ctx.goal}"]
    if entry:
        # 层首次进入：精简建议方案表（方案 A：只展示 label = value [来源]，不展示解释）。
        # 建议方案由代码直接输出给用户（展示收归代码），此处仅作 LLM 上下文参考，
        # 不再指示 LLM 转述建议方案。
        if ctx.fields:
            proposal = build_layer_proposal(ctx, state)
            cases = sorted({item["source_case"] for item in proposal if item["source_case"]})
            case_ref = "、".join(cases) if cases else "知识库"
            L.append(f"根据知识库（案例 {case_ref}），这类场景本层通常这样设置（建议方案）：")
            for item in proposal:
                req = "必填" if item["required"] else "可选"
                L.append(f"  - {item['label']} = {item['value']}  [来源: {item['source_case']}] ({req})")
            L.append("（建议方案已由系统代码直接呈现给用户，请确认，或告诉我要调整的项（如'风速改1m/s'）。不要重复展示以上建议方案整表。）")
            L.append("若用户追问'为什么/这是什么/展开'，从已存储的建议方案数据中调出解释说明。")
            # 方案 A：该层建议方案已展示 → 标记 shown
            if state is not None and ctx.key in (state.proposal_data or {}):
                state.proposal_data[ctx.key]["shown"] = True
        else:
            L.append("本层暂无建议字段，可向用户确认是否跳过，或继续下一层。")
        L.append("交互语义：")
        L.append("  - 用户说'确认/同意/可以' → 采纳全部建议")
        L.append("  - 用户说'X改成Y'/'X是Y' → 只改该字段，其余保留建议")
        L.append("  - 用户说'你帮我定'/含糊 → 直接采纳案例建议，标注'基于案例 X 的建议'")
    else:
        # 层已进入过（建议方案已呈现）：继续引导，不重复整表
        if ctx.fields:
            L.append("本层建议方案已在上轮呈现给用户。继续按交互语义引导：")
            L.append("  - 用户说'确认/同意/可以' → 采纳全部建议，进入本层确认")
            L.append("  - 用户说'X改成Y'/'X是Y' → 只改该字段，其余保留建议")
            L.append("  - 用户说'你帮我定'/含糊 → 直接采纳案例建议，标注'基于案例 X 的建议'")
            L.append("  - 仍有未确认字段时，在建议值基础上请用户确认或微调")
        else:
            L.append("本层暂无建议字段，可向用户确认是否跳过，或继续下一层。")
    return "\n".join(L)


def build_confirm_prompt(ctx: LayerContext, state) -> str:
    """生成 [LAYER-CONFIRM] 提示：陈列本层已确认值（含来源标注）请用户确认。"""
    L = [f"[SYSTEM] [LAYER-CONFIRM] 第 {ctx.index} 层 ({ctx.key}) 信息已收集完毕, "
         f"请向用户陈列本层所有确认值并请求确认:"]
    if not ctx.fields:
        L.append("  (本层无待确认字段)")
    for f in ctx.fields:
        if f.key in (state.field_values or {}):
            val = state.field_values[f.key]
            src = state.field_source.get(f.key, {}) or {}
            sc = src.get("source_case", f.source_case)
            conf = src.get("confidence", f.confidence)
            L.append(f"  - {f.label} = {val}  [来源: {sc}, 置信度: {conf}]")
    L.append("用户确认后进入下一层; 用户补充/修改则回到本层重新收集。")
    return "\n".join(L)


def _one_field_detail(f: dict) -> str:
    """格式化单条字段的完整解释（含来源与解释）。"""
    req = "必填" if f.get("required") else "可选"
    src = f.get("source_case") or "知识库"
    expl = f.get("explanation") or ""
    return f"- {f.get('label')} = {f.get('value')}  [来源: {src}] ({req})：{expl}"


def _format_proposal_detail(data: dict, field_label=None) -> str:
    """把存储的建议方案数据格式化为可读文本。

    field_label=None → 返回该层全部字段的解释；否则返回命中的单字段解释
    （先精确匹配 label/value，再对 label/value 做包含匹配，用户口语追问可命中）。
    """
    fields = data.get("fields") or []
    explanations = data.get("explanations") or {}
    if field_label:
        q = str(field_label).strip()
        if q:
            ql = q.lower()
            for f in fields:
                if str(f.get("label")) == q or str(f.get("value")) == q:
                    return _one_field_detail(f)
            for f in fields:
                hay = f"{f.get('label')} {f.get('value')}"
                if ql and ql in hay.lower():
                    return _one_field_detail(f)
            return explanations.get(q, f"（未找到字段「{q}」的详细解释，以下是该层建议方案全文：）\n"
                                     + _format_proposal_detail(data))
    if not fields:
        return "（该层暂无建议方案字段）"
    lines = [f"- {f.get('label')} = {f.get('value')}  [来源: {f.get('source_case') or '知识库'}]"
             f" ({'必填' if f.get('required') else '可选'})：{f.get('explanation') or ''}"
             for f in fields]
    return "\n".join(lines)


def get_proposal_detail(state, layer_key: str, field_label=None) -> str:
    """用户追问时，从 state.proposal_data 调出该层/该字段的完整解释（方案 A）。

    只读取已存储的数据并格式化，不重新生成（存储缺失时才用当前层上下文现算，
    不调 LLM）。返回可直接注入对话的文本。
    """
    data = (state.proposal_data or {}).get(layer_key)
    if data and (data.get("fields") or data.get("explanations")):
        return _format_proposal_detail(data, field_label)
    ctx = (state.layer_contexts or {}).get(layer_key)
    if ctx is not None:
        data = _build_proposal_data(ctx, state)
        return _format_proposal_detail(data, field_label)
    return f"（暂无 {layer_key} 层的建议方案解释）"


def _build_proposal_data(ctx: LayerContext, state) -> dict:
    """构建该层建议方案数据（fields + explanations + shown/proposal_asked）。

    build_layer_proposal 生成并存这份数据；此处用于存储缺失时的兜底重建。
    """
    rich_fields: list[dict] = []
    explanations: dict[str, str] = {}
    for f in ctx.fields:
        if f.status != FieldStatus.PENDING and f.key in (state.field_values or {}):
            value = state.field_values[f.key]
        else:
            value = fallback_suggestion(f)["value"]
        expl = _field_explanation(f, value)
        rich_fields.append({
            "label": f.label,
            "value": value,
            "source_case": f.source_case,
            "required": f.required,
            "kind": str(f.kind),
            "explanation": expl,
        })
        explanations[f.label] = expl
    prev = (state.proposal_data or {}).get(ctx.key) or {}
    return {
        "fields": rich_fields,
        "explanations": explanations,
        "shown": prev.get("shown", False),
        "proposal_asked": prev.get("proposal_asked", False),
    }


# ── 便捷入口（供外部调用） ───────────────────────────────

def current_layer_key(state) -> str | None:
    return getattr(state, "current_layer", None)
