"""
对话状态管理器 (SessionState)
==============================
追踪每轮对话的物理因子覆盖情况、缺失项和用户决策。

Stage 流程:
  eliciting → verifying → converging → output

  eliciting  : 状态机驱动信息收集 — 进入时用知识库检索结果确定缺失因子集,
               逐一向用户追问缺失因子 (不再依赖 LLM 自觉)
  verifying  : 对用户提供的信息做反例检查、量级验证
  converging : 确认所有因子已覆盖,准备输出 BC Schema (需用户显式确认才收敛)
  output     : 最终输出
"""

import re


# ── 常见因子的中文别名 (关键词覆盖检测用) ──────────────────
# 用户大多用中文描述, 而知识库因子名多为英文技术标识。
# 该映射让 update_mentioned 能通过中文关键词识别"用户已提供该因子"。
_FACTOR_ALIASES: dict[str, list[str]] = {
    "blood_perfusion_parameters": ["血流灌注", "灌注率", "血液灌注"],
    "blood_perfusion_as_heat_sink": ["血流灌注", "灌注率", "血液灌注"],
    "temperature_boundary_fixed_value": ["固定温度", "环境温度", "初始温度场"],
    "body_temperature_boundary": ["体温", "核心温度", "37度"],
    "convective_boundary_approximation": ["对流换热系数", "换热系数", "对流"],
    "convective_heat_flux_approximation": ["对流换热", "热流密度"],
    "convective_flux_external_forced_correlation": ["强迫对流", "强制对流", "翅片", "散热器"],
    "skin_initial_temperature": ["初始温度", "初始温"],
    "inlet_velocity_profile": ["风速", "入口流速", "入口速度", "来流速度"],
    "inlet_velocity_profile_custom_parabolic": ["风速", "入口流速", "入口速度"],
    "inlet_boundary_fully_developed_flow": ["入口", "入口段", "充分发展"],
    "inlet_boundary_microchannel_laminar": ["入口流速", "入口", "流量"],
    "heat_source_modeling_chip": ["发热功率", "芯片功率", "热源功率"],
    "heat_source_density_vs_total_power": ["热源功率", "发热功率", "体积热源"],
    "skin_thickness_in_mm_wave_model": ["皮肤厚度", "厚度"],
    "ambient_temperature": ["环境温度", "室温", "环境"],
    "outlet_backflow_and_open_boundary": ["出口", "回流"],
}


class SessionState:
    """管理 Agent 与用户的交互状态,驱动 ReAct 循环的阶段转换。"""

    def __init__(self, user_input: str):
        # ── 用户已确认的因子 ―――――――――――――――――――――――――――
        # key=因子名, value=用户提供的值/描述
        self.mentioned_factors: dict[str, str] = {}

        # ── Agent 发现的缺失因子 (按优先级排序) ――――――――
        self.missing_factors: list[str] = []

        # ── 已追问过的因子 ―――――――――――――――――――――――――――
        self.queried_factors: set[str] = set()

        # ── dry-run 批量回答已注入标记 (仅测试/演示用) ――
        self._dry_answered: bool = False

        # ── 用户假设/决策记录 ――――――――――――――――――――――――
        self.user_choices: list[dict] = []

        # ── 当前阶段 ―――――――――――――――――――――――――――――――
        self.stage: str = "eliciting"

        # ── 知识库检索缓存 ――――――――――――――――――――――――――
        self.retrieved_judgments: list[dict] = []
        self.retrieved_warnings: list[dict] = []
        self.magnitude_results: list[dict] = []

        # ── 挑战分级门控 (由 scaffold 在 verifying 阶段确定性计算) ――
        # 取值: None | accept | prompt | challenge | block
        self.challenge_level: str | None = None

        # ── 自动验证标记 (scaffold 进入 verifying 时置 True) ――
        # 表示反例检索等确定性验证已执行, 推进不依赖 LLM 是否主动调工具
        self.auto_verified: bool = False

        # ── 方案草案已展示标记 (converging 阶段用) ――
        # 首次输出草案后置 True, 用户确认/补充时判断
        self.draft_shown: bool = False

        # ── block 修正后待重新校验标记 ――――――――――――――――
        # True = 用户已修正数值, 但修正值尚未重新通过量级校验, 不得推进到 converging
        self.revalidation_pending: bool = False

        # ── 是否已收敛 ―――――――――――――――――――――――――――――
        self.converged: bool = False

        # ── 最终 BC Schema JSON (converging 阶段由 schema_formatter 生成) ――
        # 用户确认收敛后, 系统把 LLM 方案文本组装成符合 bc_schema.json 的实例存入此处,
        # 供用户审阅 / 交给 Command Engine B。None = 尚未生成。
        self.final_schema: dict | None = None

        # ── 状态机驱动信息收集 (eliciting) 标记 ――――――――
        # True = 首次进入 eliciting 已用知识库确定缺失因子集 (只初始化一次)
        self.elicit_initialized: bool = False
        # 当前正在向用户追问的因子 (用户回答后标记已覆盖)
        self.pending_factor: str | None = None
        # 已被用户信息覆盖的因子 (不再作为缺失因子)
        self.covered_factors: set[str] = set()
        # 用户明确表示不知道/跳过的因子
        self.skipped_factors: set[str] = set()

        # ── 分层引导状态 (guidance_mode=True 时启用) ───────
        # 全部有默认值，向后兼容：不启用引导时行为不变（走旧 flat eliciting）
        self.guidance_mode: bool = False            # 分层引导是否启用
        self.guidance_round: int = 0                # 对话轮次（边聊边检索的节拍器）
        self.manual: dict | None = None             # ModelingManual（全层一次检索骨架）
        self.focus_profile: dict | None = None      # FocusProfile（关注点识别）
        self.current_layer: str | None = None       # 当前层 key
        self.layer_done: list[str] = []             # 已完成层（顺序审计）
        self.layer_contexts: dict = {}              # 各层上下文 key -> LayerContext
        self.field_values: dict = {}                # field.key -> 已确认值（全局累积）
        self.field_source: dict = {}                # field.key -> {source_case, confidence, evidence}
        self.retrieved_cases: list = []             # 匹配案例缓存（避免重复 IO）
        self.plan_draft: dict | None = None         # assemble_plan 产出的方案雏形
        self.layer_confirm_asked: bool = False      # 当前层确认是否已陈列
        self.guidance_no_progress: int = 0          # gathering 连续无推进轮数（D4 卡死逃生计数）
        # 每层建议方案数据（方案 A：生成时完整存储，对话只展示精简版）
        # 结构: layer_key -> {fields:[{label,value,source_case,required,kind,explanation}],
        #                     explanations:{label:str}, shown:bool, proposal_asked:bool}
        self.proposal_data: dict = {}

        # 本轮是否由代码直接输出（展示/追问/确认收归代码，LLM 不再转述）
        # 由 _run_guidance 每轮设置，_code_present_guidance_round 消费后清空。
        # 取值: None | "proposal"（展示精简建议方案）| "ask_missing"（追问缺失必填字段）
        #      | "confirm"（展示确认清单）
        self.pending_presentation: str | None = None

        # ── 入口场景理解（缝隙 → LLM 推断物理方向）──
        # 规则解析为空、字段抽取也填不上时，LLM 推断物理方向：
        #   - scene_clues: 累计的物理线索（physical_clues），供后续引导参考
        #   - pending_scene: 待代码转述的澄清问题（suggested_questions），
        #     由 _code_present_scene_round 消费后清空；{questions:[...]}
        self.scene_clues: list[str] = []
        self.pending_scene: dict | None = None

        # 记录初始输入
        if user_input:
            self.mentioned_factors["_initial_input"] = user_input

    # ── 因子管理 ────────────────────────────────────────

    def update_mentioned(self, factor: str, value: str) -> None:
        """记录用户已确认的因子及其值。

        自动检查: 若 value 文本包含某个缺失因子的关键词, 说明用户已提供该因子,
        将其从 missing 中移除 (不再追问)。
        """
        self.mentioned_factors[factor] = value
        for f in list(self.missing_factors):
            if self.factor_covered_by(f, value):
                self.mark_factor_covered(f)

    def set_missing(self, factors: list[str]) -> None:
        """设置 Agent 发现的缺失因子列表 (来自知识库因子集, 按检索顺序)。"""
        self.missing_factors = list(factors)

    def mark_factor_covered(self, factor: str) -> None:
        """标记因子已被用户信息覆盖: 从缺失列表移除, 不再追问。"""
        if factor in self.missing_factors:
            self.missing_factors.remove(factor)
        self.queried_factors.add(factor)
        self.covered_factors.add(factor)

    def mark_factor_skipped(self, factor: str) -> None:
        """标记用户明确表示不知道/跳过该因子: 视为已处理, 不再追问。"""
        self.skipped_factors.add(factor)
        self.mark_factor_covered(factor)

    def detect_covered(self, text: str) -> list[str]:
        """返回文本覆盖了哪些缺失因子 (按关键词匹配)。"""
        return [f for f in self.missing_factors if self.factor_covered_by(f, text)]

    def factor_covered_by(self, factor: str, text: str) -> bool:
        """判断用户文本是否包含因子的关键词 (说明用户已提到该因子)。"""
        t = (text or "").lower()
        for kw in self._factor_keywords(factor):
            if kw and kw in t:
                return True
        return False

    @staticmethod
    def _factor_keywords(factor: str) -> set[str]:
        """从因子名提取可匹配的关键词: 英文词元 + 中文片段 + 常见中文别名。"""
        kws = set(_FACTOR_ALIASES.get(factor, []))
        for w in re.split(r"[^A-Za-z]+", factor):
            if len(w) >= 2:
                kws.add(w.lower())
        chin = "".join(ch for ch in factor if "一" <= ch <= "鿿")
        if chin:
            kws.add(chin)
        return kws

    def get_unqueried(self) -> list[str]:
        """返回尚未追问且未被用户提及的缺失因子列表。"""
        return [f for f in self.missing_factors
                if f not in self.queried_factors and f not in self.mentioned_factors]

    def next_missing(self) -> str | None:
        """取下一个未追问且未被用户提及的缺失因子,同时标记为已追问。"""
        for f in self.missing_factors:
            if f not in self.queried_factors and f not in self.mentioned_factors:
                self.queried_factors.add(f)
                return f
        return None

    # ── 决策记录 ────────────────────────────────────────

    def add_choice(
        self,
        factor: str,
        choice: str,
        challenged: bool,
        confirmed: bool,
        note: str = "",
    ) -> None:
        """记录用户对某个因子的选择/决策。"""
        self.user_choices.append({
            "factor": factor,
            "choice": choice,
            "challenged": challenged,
            "confirmed": confirmed,
            "note": note,
        })

    # ── 阶段转换 ────────────────────────────────────────

    def check_convergence(self) -> bool:
        """
        检查是否满足收敛条件,推进阶段。

        阶段推进规则:
          eliciting → verifying  : 自动推进 (无未追问的缺失因子)
          verifying → converging  : 需调用 mark_verified() 手动推进
          converging → output     : 自动推进 (converged=True)

        返回 True 表示已可输出最终结果。
        """
        if self.converged:
            return True

        # eliciting → verifying: 无未追问的缺失因子
        if self.stage == "eliciting" and not self.get_unqueried():
            self.stage = "verifying"
            return False

        # converging → output: 准备就绪
        if self.stage == "converging":
            self.converged = True
            self.stage = "output"
            return True

        return False

    def mark_verified(self) -> None:
        """手动推进 verifying → converging, 表示验证阶段完成。"""
        if self.stage == "verifying":
            self.stage = "converging"

    def reset_elicit(self) -> None:
        """重新进入 eliciting 阶段 (例如用户补充了新信息后继续追问)。

        清空 elicit_initialized / pending_factor, 使下一次进入 eliciting 时
        重新评估缺失因子 (考虑新补充的信息)。
        保留 missing/queried/covered 状态, 避免已覆盖因子被重复追问。
        """
        self.stage = "eliciting"
        self.converged = False
        self.elicit_initialized = False
        self.pending_factor = None

    # ── 分层引导 ────────────────────────────────────────

    def advance_layer(self) -> bool:
        """当前层 done 后推进到下一层；全部 6 层 done → 返回 True（可进入 verifying）。"""
        # 延迟导入避免循环依赖（guidance 不 import state）
        from .guidance import LAYER_KEYS
        keys = LAYER_KEYS
        if self.current_layer in keys:
            idx = keys.index(self.current_layer)
            for k in keys[idx + 1:]:
                if k not in self.layer_done:
                    self.current_layer = k
                    return False
        self.current_layer = None
        return True

    def current_layer_ctx(self):
        """返回当前层上下文（无当前层时返回 None）。"""
        if not self.current_layer:
            return None
        return self.layer_contexts.get(self.current_layer)

    def all_layers_done(self) -> bool:
        """layer_done 覆盖全部 LAYERS key（overall+geometry+physics+material+boundary+solver）。"""
        from .guidance import LAYER_KEYS
        return all(k in self.layer_done for k in LAYER_KEYS)

    def reset_guidance_to_verifying(self) -> None:
        """全层完成 → 从引导直接进入 verifying（重新走反例检索 + 挑战门控）。"""
        self.stage = "verifying"
        self.auto_verified = False
        self.challenge_level = None
        self.revalidation_pending = False
        self.retrieved_warnings = []
        self.magnitude_results = []

    # ── 工具 ────────────────────────────────────────────

    def summary(self) -> dict:
        """返回状态的快照,供调试或日志使用。"""
        return {
            "stage": self.stage,
            "mentioned_factors": dict(self.mentioned_factors),
            "missing_factors": list(self.missing_factors),
            "queried_factors": sorted(self.queried_factors),
            "covered_factors": sorted(self.covered_factors),
            "skipped_factors": sorted(self.skipped_factors),
            "user_choices": list(self.user_choices),
            "converged": self.converged,
            "judgment_count": len(self.retrieved_judgments),
            "warning_count": len(self.retrieved_warnings),
            "magnitude_count": len(self.magnitude_results),
            "challenge_level": self.challenge_level,
            "auto_verified": self.auto_verified,
            "revalidation_pending": self.revalidation_pending,
            "elicit_initialized": self.elicit_initialized,
            "pending_factor": self.pending_factor,
            # 最终 BC Schema JSON 是否已生成 (converging 完成后)
            "final_schema_ready": self.final_schema is not None,
            # 分层引导状态
            "guidance_mode": self.guidance_mode,
            "current_layer": self.current_layer,
            "layer_done": list(self.layer_done),
            "field_value_count": len(self.field_values),
            "plan_draft_ready": self.plan_draft is not None,
            "guidance_no_progress": self.guidance_no_progress,
            "proposal_data_layers": sorted((self.proposal_data or {}).keys()),
            "scene_clues": list(self.scene_clues),
        }
