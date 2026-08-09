# -*- coding: utf-8 -*-
"""
Command Engine B — BC Schema JSON → livelink Python 脚本
=========================================================
A+B 闭环的最后一环：把 BC Schema（schemas/bc_schema.json 的实例）确定性翻译为
COMSOL Livelink（mph 库）可执行的 Python 脚本字符串。

设计原则（关键规则）：
  1. 纯代码生成器 —— 不连接 COMSOL，不 import mph，只生成脚本文本（测试安全）。
  2. 校验先行 —— 缺失必填参数时返回 errors 列表（这是退回 Agent A 的机制）。
  3. 查表驱动 —— INTERFACE_MAP / FEATURE_MAP 集中管理接口名与特征名。
  4. 生成脚本符合 COMSOL_PYTHON_HANDOFF.md 已验证模式：
     带单位、用 model.java() 底层 API、独立模式 start()。
  5. 生成的脚本保证可被 compile() 编译（语法/缩进正确）。

用法:
    python -X utf8 -m src.command_engine_b input_bc_schema.json [output_dir]

公共接口:
    validate_schema_complete(bc_schema)      -> list[str]      # 校验错误列表(空=通过)
    generate_script(bc_schema, output_dir)   -> (str, list, list)  # (script, errors, warnings)
    save_script(script_str, path)            -> None
    main(argv)                               -> int
"""

from __future__ import annotations

import datetime
import json
import os
import re
from pathlib import Path

__all__ = [
    "validate_schema_complete",
    "generate_script",
    "save_script",
    "main",
]

# ── 常量 ─────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "mph"
DEFAULT_COMSOL_ROOT = r"D:\COMSOL 6.3\COMSOL63\Multiphysics"
DEFAULT_BLOCK_SIZE = "10[mm] 10[mm] 10[mm]"

# 已知 COMSOL Java 接口名（用于提示，未知不阻断——可能是合法但未收录的接口）
KNOWN_INTERFACES = {
    "HeatTransfer", "HeatTransferInSolids", "HeatTransferInSolidsAndFluids",
    "BioHeat", "SolidMechanics", "LaminarFlow", "CreepingFlow",
    "TurbulentFlowkeps", "Electrostatics", "ConductiveMedia",
    "ElectromagneticWaves", "ElectromagneticWavesFrequencyDomain",
    "ElectricCurrents", "SurfaceToSurfaceRadiation", "Shell", "Truss",
    "MagneticFields", "Acoustics", "PiezoelectricEffect",
}

# 需要 mode 分支的特征（缺少 mode 即报错）
MODE_REQUIRED_FEATURES = {
    "HeatFluxBoundary", "BoundaryLoad", "Inlet", "Wall",
    "Port", "LumpedPort", "CoaxialPort",
}

# 各特征固定必填参数（feature_name → 必填参数键）
# 对齐 real_feature_check.json（真实 COMSOL 验证）：
#   - ConvectiveOutflow: 默认对流流出，无必填参数（无需登记）
#   - ThermalContact: 模式相关（等效薄阻层需 ds、CMY 关联式需 p_contact 等），
#     无单一固定必填参数，故不在此硬性约束（由 mode 校验/人工确认兜底）
#   - ConvectiveHeatFlux 便捷特征: 本质是 HeatFluxBoundary + ConvectiveHeatFlux 模式，
#     必须给 h 与 Text（与下方 MODE_DEPENDENT_PARAMS 的 HeatFluxBoundary 分支一致）
REQUIRED_PARAMS_BY_FEATURE = {
    "TemperatureBoundary": ["T0"],
    "BoundaryHeatSource": ["Qb_input"],
    "SurfaceToAmbientRadiation": ["epsilon_rad"],
    "ConvectiveHeatFlux": ["h", "Text"],
    "Outlet": ["p0"],
    "VolumeForce": ["F"],
    "ElectricPotential": ["V0"],  # es 与 ConductiveMedia 共用
    "NormalCurrentDensity": ["nJ"],
    "Port": ["Pin"],
}

# mode 依赖的必填参数：(feature_name, mode_key, mode值) → 必填参数键
MODE_DEPENDENT_PARAMS = {
    ("HeatFluxBoundary", "HeatFluxType", "GeneralInwardHeatFlux"): ["q0_input"],
    ("HeatFluxBoundary", "HeatFluxType", "ConvectiveHeatFlux"): ["h", "Text"],
    ("BoundaryLoad", "forceType", "Pressure"): ["pressure"],
    ("BoundaryLoad", "forceType", "ForceArea"): ["F", "force"],
    ("Inlet", "BoundaryCondition", "Velocity"): ["U0in"],
    ("Inlet", "BoundaryCondition", "Pressure"): ["p0"],
    ("Inlet", "BoundaryCondition", "MassFlow"): ["mfr"],
    # COMSOL 6.3 充分发展流入口 = Laminar Inflow 边界（LaminarInflowOption=Uav/Umax, 参数 Uav/Umax）
    ("Inlet", "BoundaryCondition", "LaminarInflow"): ["Uav"],
}

# INTERFACE_MAP: comsol_interface → 创建说明。
# livelink 中所有接口统一用 physics().create(tag, java_name, "geom1")，
# 此处记录 Java 名 + 备注，未知接口生成时标 warning。
INTERFACE_MAP = {
    "HeatTransfer": {"java_name": "HeatTransfer", "note": "传热接口"},
    "HeatTransferInSolids": {"java_name": "HeatTransferInSolids", "note": "固体传热接口"},
    "HeatTransferInSolidsAndFluids": {"java_name": "HeatTransferInSolidsAndFluids", "note": "共轭传热接口"},
    "BioHeat": {"java_name": "BioHeat", "note": "生物传热接口"},
    "SolidMechanics": {"java_name": "SolidMechanics", "note": "固体力学接口"},
    "LaminarFlow": {"java_name": "LaminarFlow", "note": "层流接口"},
    "CreepingFlow": {"java_name": "CreepingFlow", "note": "蠕动流接口"},
    "TurbulentFlowkeps": {"java_name": "TurbulentFlowkeps", "note": "湍流 k-eps 接口"},
    "Electrostatics": {"java_name": "Electrostatics", "note": "静电接口"},
    "ConductiveMedia": {"java_name": "ConductiveMedia", "note": "导电介质接口"},
    "ElectromagneticWaves": {"java_name": "ElectromagneticWaves", "note": "电磁波接口(瞬态)"},
    "ElectromagneticWavesFrequencyDomain": {"java_name": "ElectromagneticWavesFrequencyDomain", "note": "电磁波频域接口"},
    "ElectricCurrents": {"java_name": "ElectricCurrents", "note": "电流接口"},
    "SurfaceToSurfaceRadiation": {"java_name": "SurfaceToSurfaceRadiation", "note": "表面对表面辐射接口"},
}


def _feature_map_default(feature_name: str) -> dict:
    """未在 FEATURE_MAP 中登记的特征 → 直接以同名创建，不做特殊处理。"""
    return {"type": feature_name, "mode_prop": None, "mode_key": None,
            "skip_params": (), "param_aliases": {}, "no_params": False}


# FEATURE_MAP: feature_name → 生成参数。
#   type           : COMSOL 特征类型（feature().create 的第二个参数）
#   mode_prop      : mode 选择器映射到的 COMSOL 属性名（如 HeatFluxType）
#   mode_key       : 从 bc["mode"] 读取的值键（默认 "type"）
#   skip_params    : 不是 COMSOL 属性、仅用于辅助的参数键（跳过并注释）
#   param_aliases  : BC 参数键 → COMSOL 属性名的别名映射（默认直传）
#   no_params      : 无参数特征（如 Ground/Free/Symmetry）
FEATURE_MAP: dict[str, dict] = {
    # ── HeatTransfer / BioHeat ──
    "TemperatureBoundary": {"type": "TemperatureBoundary"},
    "HeatFluxBoundary": {"type": "HeatFluxBoundary", "mode_prop": "HeatFluxType",
                         "mode_key": "HeatFluxType", "skip_params": ("HeatTransferCoefficientType",)},
    "ConvectiveHeatFlux": {"type": "HeatFluxBoundary", "mode_prop": "HeatFluxType",
                           "param_aliases": {}, "mode_value_override": "ConvectiveHeatFlux"},
    "SurfaceToAmbientRadiation": {"type": "SurfaceToAmbientRadiation",
                                  "param_aliases": {"T": "Tamb"}},
    "ThermalInsulation": {"type": "ThermalInsulation", "no_params": True},
    "BoundaryHeatSource": {"type": "BoundaryHeatSource"},
    "ConvectiveOutflow": {"type": "ConvectiveOutflow"},
    "ThinLayer": {"type": "ThinLayer"},
    "Symmetry": {"type": "Symmetry", "no_params": True},
    "HeatSource": {"type": "HeatSource", "skip_params": ("source_mode",),
                   "param_aliases": {"P0": "P0", "Q0": "Q0"}},
    "Inflow": {"type": "Inflow", "param_aliases": {"Tustr": "Tustr"}},
    # Outflow 是便捷名，真实 COMSOL HeatTransfer 特征为 ConvectiveOutflow
    # （knowledge_base/real_feature_check.json: HeatTransfer.ok 已验证）
    "Outflow": {"type": "ConvectiveOutflow"},
    "ThermalContact": {"type": "ThermalContact", "skip_params": ("contact_model", "layer_material")},
    "DiffuseSurface": {"type": "DiffuseSurface"},
    # ── SolidMechanics ──
    "Fixed": {"type": "Fixed", "no_params": True},
    "Free": {"type": "Free", "no_params": True},
    "BoundaryLoad": {"type": "BoundaryLoad", "mode_prop": "forceType", "mode_key": "forceType"},
    "Roller": {"type": "Roller"},
    "RigidConnector": {"type": "RigidConnector"},
    "Contact": {"type": "Contact"},
    "ThinElasticLayer": {"type": "ThinElasticLayer"},
    # ── 流体 (LaminarFlow / CreepingFlow / TurbulentFlow) ──
    "Inlet": {"type": "Inlet", "mode_prop": "BoundaryCondition", "mode_key": "BoundaryCondition"},
    "Outlet": {"type": "Outlet"},
    "Wall": {"type": "Wall", "mode_prop": "BoundaryCondition", "mode_key": "WallCondition"},
    "OpenBoundary": {"type": "OpenBoundary"},
    "PeriodicFlowCondition": {"type": "PeriodicFlowCondition"},
    "VolumeForce": {"type": "VolumeForce"},
    "FluidFluidInterface": {"type": "FluidFluidInterface"},
    # ── 静电 / 导电介质 ──
    "ElectricPotential": {"type": "ElectricPotential"},
    "Ground": {"type": "Ground", "no_params": True},
    "SurfaceChargeDensity": {"type": "SurfaceChargeDensity"},
    "PeriodicCondition": {"type": "PeriodicCondition"},
    "NormalCurrentDensity": {"type": "NormalCurrentDensity"},
    "CurrentSource": {"type": "CurrentSource"},
    "ContactResistance": {"type": "ContactResistance"},
    # ── 电磁波 ──
    "PerfectElectricConductor": {"type": "PerfectElectricConductor", "no_params": True},
    "PerfectMagneticConductor": {"type": "PerfectMagneticConductor", "no_params": True},
    "Port": {"type": "Port", "mode_prop": "PortType", "mode_key": "PortType"},
    "LumpedPort": {"type": "LumpedPort", "mode_prop": "PortType", "mode_key": "PortType"},
    "CoaxialPort": {"type": "CoaxialPort", "mode_prop": "PortCoaxialModeType", "mode_key": "type",
                    "param_aliases": {"power": "Pin", "P_in": "Pin", "port_mode": "PortCoaxialModeType"}},
    "ScatteringBoundaryCondition": {"type": "ScatteringBoundaryCondition", "no_params": True},
    "ImpedanceBoundaryCondition": {"type": "ImpedanceBoundaryCondition"},
    "MagneticField": {"type": "MagneticField"},
    "ElectricField": {"type": "ElectricField"},
    "SurfaceCurrent": {"type": "SurfaceCurrent"},
    "SurfaceMagneticCurrent": {"type": "SurfaceMagneticCurrent"},
    "MatchedBoundary": {"type": "MatchedBoundary"},
    "AbsorbingBoundary": {"type": "AbsorbingBoundary"},
    "TransitionBoundaryCondition": {"type": "TransitionBoundaryCondition"},
}

# 特征短名（生成变量名用），未收录则取小写前缀
_SHORT_NAMES = {
    "TemperatureBoundary": "temp", "HeatFluxBoundary": "hflux", "ConvectiveHeatFlux": "hflux",
    "SurfaceToAmbientRadiation": "rad", "ThermalInsulation": "insul", "BoundaryHeatSource": "bhs",
    "ConvectiveOutflow": "cout", "ThinLayer": "thin", "Symmetry": "sym", "HeatSource": "hsrc",
    "Inflow": "inflow", "Outflow": "outflow", "ThermalContact": "tcontact", "DiffuseSurface": "dsurf",
    "Fixed": "fix", "Free": "free", "BoundaryLoad": "load", "Roller": "roller",
    "RigidConnector": "rigid", "Contact": "contact", "ThinElasticLayer": "tel",
    "Inlet": "inlet", "Outlet": "outlet", "Wall": "wall", "OpenBoundary": "open",
    "PeriodicFlowCondition": "pfc", "VolumeForce": "vforce", "FluidFluidInterface": "ffi",
    "ElectricPotential": "elec", "Ground": "gnd", "SurfaceChargeDensity": "scd",
    "PeriodicCondition": "per", "NormalCurrentDensity": "ncd", "CurrentSource": "csrc",
    "ContactResistance": "cres", "PerfectElectricConductor": "pec",
    "PerfectMagneticConductor": "pmc", "Port": "port", "LumpedPort": "lump",
    "CoaxialPort": "coax", "ScatteringBoundaryCondition": "sbc",
    "ImpedanceBoundaryCondition": "ibc", "MagneticField": "mag", "ElectricField": "efield",
    "SurfaceCurrent": "scur", "SurfaceMagneticCurrent": "smag", "MatchedBoundary": "match",
    "AbsorbingBoundary": "absorb", "TransitionBoundaryCondition": "tbc",
    "InitialValues": "init", "Temperature": "init", "Velocity": "init", "ElectricPotentialInit": "init",
}

# 初始条件特征名 → 创建的 COMSOL 特征类型
_INITIAL_FEATURE_TYPES = {
    "Temperature": "InitialValues", "Velocity": "InitialValues",
    "ElectricPotential": "InitialValues", "InitialValues": "InitialValues",
}


# ── 小工具 ───────────────────────────────────────────────

def _py_str(s: str) -> str:
    """把字符串转成合法的 Python 字符串字面量（双引号、转义反斜杠/引号）。"""
    return json.dumps(str(s), ensure_ascii=False)


def _short(feature_name: str) -> str:
    """特征短名（小写），用于生成变量名。"""
    name = _SHORT_NAMES.get(feature_name)
    if name:
        return name
    base = re.sub(r"[^a-z]", "", feature_name.lower()) or "feat"
    return base[:6]


def _synthesize_expression(val: dict) -> str | None:
    """从参数值字典提取 COMSOL 表达式。

    有 expression 直接用；否则若含 numeric_value/value+unit 则合成 '22[V]'。
    """
    if not isinstance(val, dict):
        return None
    if val.get("expression"):
        return str(val["expression"])
    nv = val.get("numeric_value", val.get("value"))
    unit = val.get("unit") or ""
    if nv is not None and nv != "":
        return f"{nv}[{unit}]" if unit else str(nv)
    return None


def _mode_value(bc: dict, mode_key: str | None) -> str | None:
    """从 bc["mode"] 读取模式值。优先 mode_key 指定键，其次 "type"（兼容旧格式）。"""
    mode = bc.get("mode")
    if not isinstance(mode, dict):
        return None
    if mode_key and mode.get(mode_key):
        return str(mode[mode_key])
    if mode.get("type"):
        return str(mode["type"])
    return None


# ── 1) 校验（先于生成） ─────────────────────────────────

def validate_schema_complete(bc_schema: dict) -> list[str]:
    """校验 BC Schema 实例是否完整到可翻译为脚本。

    返回错误列表（空列表 = 通过）。错误格式含 interface 定位信息，
    供退回 Agent A 时指出"哪个接口缺什么"。

    校验内容（对齐 schemas/bc_schema.json 的 required / allOf）：
      - 顶层 required: schema_version / metadata / physics_interfaces
      - 每个 interface: tag / comsol_interface / domain / boundary_conditions
      - 每个 BC: feature_name / selections / parameters，及按 feature+mode 的必填参数
      - 每个 annotated_parameter: expression + source
      - couplings 必填字段 / solver settings 必填字段
    """
    errors: list[str] = []

    if not isinstance(bc_schema, dict):
        return ["bc_schema 不是 JSON 对象"]

    # 顶层必填
    if not bc_schema.get("schema_version"):
        errors.append("顶层缺 schema_version")
    md = bc_schema.get("metadata")
    if not isinstance(md, dict) or not md.get("title"):
        errors.append("顶层缺 metadata.title")

    interfaces = bc_schema.get("physics_interfaces")
    if not isinstance(interfaces, list) or not interfaces:
        errors.append("physics_interfaces 为空（至少 1 个物理接口）")
        return errors

    for pi_idx, pi in enumerate(interfaces, start=1):
        loc = f"physics_interfaces[{pi_idx-1}]"
        if not isinstance(pi, dict):
            errors.append(f"{loc}: 不是对象")
            continue
        tag = pi.get("tag")
        label = f"{loc} (tag={tag!r})"
        for field in ("tag", "comsol_interface", "domain", "boundary_conditions"):
            if field not in pi or pi.get(field) in (None, ""):
                errors.append(f"{label}: 缺必填字段 {field!r}")
        if not pi.get("comsol_interface"):
            continue

        bcs = pi.get("boundary_conditions") or []
        if not isinstance(bcs, list):
            errors.append(f"{label}: boundary_conditions 不是数组")
            continue
        if not bcs:
            errors.append(f"{label}: boundary_conditions 为空（每个接口至少需声明默认边界）")
        for bc_idx, bc in enumerate(bcs):
            if isinstance(bc, dict):
                errors.extend(_validate_bc(bc, f"{label} boundary_conditions[{bc_idx}]"))
            else:
                errors.append(f"{label} boundary_conditions[{bc_idx}]: 不是对象")

        # 初始条件 / 材料指派：可选，若存在则做轻量校验
        for ic in pi.get("initial_conditions") or []:
            if isinstance(ic, dict):
                if not ic.get("feature_name"):
                    errors.append(f"{label} initial_condition: 缺 feature_name")
                for pk, pv in (ic.get("parameters") or {}).items():
                    if isinstance(pv, dict) and not pv.get("expression"):
                        errors.append(f"{label} initial_condition.{pk}: 缺 expression")
        for ma in pi.get("material_assignments") or []:
            if isinstance(ma, dict) and not ma.get("material"):
                errors.append(f"{label} material_assignment: 缺 material")

    # 耦合
    couplings = bc_schema.get("couplings")
    if isinstance(couplings, list):
        for c_idx, c in enumerate(couplings):
            if not isinstance(c, dict):
                errors.append(f"couplings[{c_idx}]: 不是对象")
                continue
            for field in ("from_tag", "to_tag", "coupling_type", "direction"):
                if not c.get(field):
                    errors.append(f"couplings[{c_idx}]: 缺 {field!r}")

    # 求解设置
    gss = bc_schema.get("global_solver_settings")
    if isinstance(gss, dict) and not gss.get("study_type"):
        errors.append("global_solver_settings: 缺 study_type")

    return errors


def _validate_bc(bc: dict, loc: str) -> list[str]:
    """校验单个边界条件对象，返回错误列表。"""
    errors: list[str] = []
    feature = bc.get("feature_name")
    if not feature:
        errors.append(f"{loc}: 缺 feature_name")
        return errors
    base = f"{loc} (feature={feature!r})"

    # 必填参数（按 feature）
    for pk in REQUIRED_PARAMS_BY_FEATURE.get(feature, []):
        if not _has_param(bc, pk):
            errors.append(f"{base}: 缺必填参数 {pk!r}")

    # mode 依赖的必填参数
    if feature in MODE_REQUIRED_FEATURES:
        mode = bc.get("mode")
        if not isinstance(mode, dict):
            errors.append(f"{base}: 缺 mode 选择")
        else:
            mval = _mode_value(bc, FEATURE_MAP.get(feature, {}).get("mode_key"))
            for (feat, mkey, mvalue), reqs in MODE_DEPENDENT_PARAMS.items():
                if feat == feature and mval == mvalue:
                    for pk in reqs:
                        if not _has_param(bc, pk):
                            errors.append(f"{base} (mode={mvalue}): 缺必填参数 {pk!r}")

    # 参数值必须是带 expression+source 的 annotated_parameter
    params = bc.get("parameters")
    if params is not None and not isinstance(params, dict):
        errors.append(f"{base}: parameters 不是对象")
    elif isinstance(params, dict):
        for pk, pv in params.items():
            if pv is None:
                continue
            if isinstance(pv, dict):
                if "expression" not in pv:
                    errors.append(f"{base}: 参数 {pk!r} 缺 expression")
                if "source" not in pv:
                    errors.append(f"{base}: 参数 {pk!r} 缺 source 标注")
            elif not isinstance(pv, (str, int, float)):
                errors.append(f"{base}: 参数 {pk!r} 的值类型不合法")

    # selections
    sel = bc.get("selections")
    if not isinstance(sel, dict) or not sel.get("names"):
        errors.append(f"{base}: 缺 selections.names（至少 1 个选择名）")

    return errors


def _has_param(bc: dict, key: str) -> bool:
    """判断 BC 参数对象中某键是否存在且非空。"""
    params = bc.get("parameters")
    if not isinstance(params, dict):
        return False
    val = params.get(key)
    return val not in (None, "", {}, [])


# ── 2) 脚本生成 ─────────────────────────────────────────

def generate_script(bc_schema: dict, output_dir: str | os.PathLike | None = None
                    ) -> tuple[str, list[str], list[str]]:
    """把 BC Schema 实例翻译为 livelink Python 脚本。

    返回:
      (script_str, errors, warnings)
        script_str : 可执行的 Python 脚本字符串（纯文本，不连 COMSOL）
        errors     : 校验错误列表。非空表示 schema 不完整（应退回 Agent A）
        warnings   : 生成期警告（占位几何 / 材料与耦合用注释 / 未收录接口等）
    """
    errors = validate_schema_complete(bc_schema)
    warnings: list[str] = []

    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir

    title = _md(bc_schema, "title") or "COMSOL 模型"
    description = _md(bc_schema, "description")
    user_query = _md(bc_schema, "user_query")
    matched = _md(bc_schema, "matched_cases") or []
    reasoning = _md(bc_schema, "reasoning_summary")
    model_name = _sanitize_model_name(title)

    L: list[str] = []
    L.append(_header_block(bc_schema, title, description, user_query, matched, reasoning))
    L.append("import os")
    L.append("")
    L.append(f"os.environ[\"COMSOL_ROOT\"] = {_py_str(str(DEFAULT_COMSOL_ROOT))}")
    L.append("")
    L.append("from mph import start")
    L.append("")
    L.append(f"MODEL_NAME = {_py_str(model_name)}")
    L.append(f"OUTPUT_PATH = {_py_str(str(out_dir / f'{model_name}.mph'))}")
    L.append("")
    L.append("")
    L.append("def build_model():")
    L.append("    \"\"\"构建 COMSOL 模型并保存为 .mph 文件。\"\"\"")
    L.append("    client = start()")
    L.append("    model = client.create(MODEL_NAME)")
    L.append("")

    # ── 1. 几何（占位块） ──
    L.extend(_gen_geometry(bc_schema, warnings))

    # ── 2. 物理场与边界条件 ──
    interfaces = bc_schema.get("physics_interfaces") or []
    for pi in interfaces:
        if not isinstance(pi, dict) or not pi.get("comsol_interface"):
            continue
        L.extend(_gen_interface(pi, bc_schema, warnings))

    # ── 3. 初始条件 / 材料 / 耦合（注释） ──
    L.extend(_gen_initial_conditions(interfaces))
    L.extend(_gen_materials(interfaces, warnings))
    L.extend(_gen_couplings(bc_schema))

    # ── 4. 网格 ──
    L.extend(_gen_mesh(bc_schema, interfaces, warnings))

    # ── 5. 求解 ──
    L.extend(_gen_solver(bc_schema))

    # ── 6. 保存 ──
    L.append("    # ── 6. 保存 ──")
    L.append("    model.java.save(OUTPUT_PATH)")
    L.append("    print(f\"模型已保存: {OUTPUT_PATH}\", flush=True)")
    L.append("    client.clear()")
    L.append("    return OUTPUT_PATH")
    L.append("")
    L.append("")
    L.append("if __name__ == \"__main__\":")
    L.append("    print(build_model(), flush=True)")
    L.append("")

    script = "\n".join(L)
    return script, errors, warnings


def _header_block(bc_schema, title, description, user_query, matched, reasoning) -> str:
    """生成脚本头注释。"""
    gen_at = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    lines = [
        "# -*- coding: utf-8 -*-",
        f"\"\"\"",
        f"COMSOL Livelink 脚本 — 由 Command Engine B 自动生成",
        f"生成时间: {gen_at}",
        f"模型标题: {title}",
    ]
    if description:
        lines.append(f"模型说明: {description}")
    if user_query:
        lines.append(f"用户需求: {user_query}")
    if matched:
        lines.append(f"参考案例: {', '.join(str(m) for m in matched)}")
    if reasoning:
        lines.append(f"推理摘要: {reasoning}")
    lines += [
        "",
        "注意: 本脚本由 BC Schema 确定性翻译, 几何为占位块, 命名选择/材料/多物理场耦合",
        "需在 COMSOL 中人工完善后再求解。",
        "运行: D:/Python3.9/Python39/python.exe -u this_script.py",
        "\"\"\"",
    ]
    return "\n".join(lines)


def _gen_geometry(bc_schema: dict, warnings: list[str]) -> list[str]:
    """生成占位几何块。schema 无 geometry 定义 → 默认 10mm Block 并标 warning。"""
    warnings.append("几何信息未在 BC Schema 中定义, 已生成默认 10mm 立方体占位块 (需人工替换)")
    geom_type = ((bc_schema.get("metadata") or {}).get("tags") or {}).get("geometry_type")
    dim = ((bc_schema.get("metadata") or {}).get("tags") or {}).get("dimension") or "3D"
    dim_code = 3 if dim == "3D" else 2 if dim.startswith("2D") else 3
    L = [
        "    # ── 1. 几何 (占位: 默认立方体, 请按实际几何替换) ──",
        "    model.java.component().create(\"comp1\", True)",
        f"    model.java.component(\"comp1\").geom().create(\"geom1\", {dim_code})",
        "    geom = model.java.component(\"comp1\").geom(\"geom1\")",
        "    blk1 = geom.feature().create(\"blk1\", \"Block\")",
        f"    blk1.set(\"size\", {_py_str(DEFAULT_BLOCK_SIZE)})",
        "    geom.run()",
        "",
    ]
    if geom_type:
        L.insert(1, f"    # 场景几何类型提示: {geom_type}")
    return L


def _gen_interface(pi: dict, bc_schema: dict, warnings: list[str]) -> list[str]:
    """生成单个物理接口及其边界条件的代码。"""
    tag = pi["tag"]
    java_name = pi.get("comsol_interface")
    L: list[str] = []

    known = INTERFACE_MAP.get(java_name) or {}
    note = known.get("note", "")
    if not known:
        warnings.append(f"接口 {java_name!r} 未在 INTERFACE_MAP 登记, 仍按其 Java 名创建")
    L.append(f"    # ── 2. 物理接口 {tag}: {java_name} ({note}) ──")
    L.append(f"    {tag} = model.java.component(\"comp1\").physics().create("
             f"{_py_str(tag)}, {_py_str(java_name)}, \"geom1\")")

    # 变量名计数（同一接口内同名短名递增后缀）
    counters: dict[str, int] = {}
    bcs = pi.get("boundary_conditions") or []
    for i, bc in enumerate(bcs, start=1):
        if not isinstance(bc, dict) or not bc.get("feature_name"):
            continue
        L.extend(_gen_bc(tag, bc, i, counters))

    L.append("")
    return L


def _gen_bc(phys_var: str, bc: dict, index: int, counters: dict) -> list[str]:
    """生成单个边界条件特征代码。"""
    feature = bc["feature_name"]
    fmap = dict(FEATURE_MAP.get(feature) or _feature_map_default(feature))
    ctype = fmap.get("type") or feature
    short = _short(feature)
    n = counters.get(short, 0) + 1
    counters[short] = n
    var = f"{short}{n}" if n > 1 else short

    labels = (bc.get("selections") or {}).get("labels") or []
    label_txt = f"  # {labels[0]}" if labels else ""
    L = [
        f"    # 边界条件: {feature}{label_txt}",
        f"    {phys_var}.feature().create({_py_str(var)}, {_py_str(ctype)})",
        f"    {var} = {phys_var}.feature({_py_str(var)})",
    ]

    # 已 set 的属性（mode 与参数别名可能指向同一属性, 需去重）
    already_set: set[str] = set()

    # mode 选择器
    mode_val = None
    override = fmap.get("mode_value_override")
    if override:
        mode_val = override
    elif fmap.get("mode_prop"):
        mode_val = _mode_value(bc, fmap.get("mode_key"))
    if fmap.get("mode_prop") and mode_val:
        L.append(f"    {var}.set({_py_str(fmap['mode_prop'])}, {_py_str(mode_val)})")
        already_set.add(fmap["mode_prop"])
        # HeatFluxBoundary 二级模式: HeatTransferCoefficientType
        if feature == "HeatFluxBoundary":
            htc = (bc.get("mode") or {}).get("HeatTransferCoefficientType") or {}
            if htc.get("type"):
                L.append(f"    {var}.set(\"HeatTransferCoefficientType\", {_py_str(htc['type'])})")
                already_set.add("HeatTransferCoefficientType")

    # 参数
    skip = set(fmap.get("skip_params") or ())
    aliases = fmap.get("param_aliases") or {}
    params = bc.get("parameters")
    if isinstance(params, dict):
        for pk, pv in params.items():
            if pk in skip:
                continue
            expr = _synthesize_expression(pv) if isinstance(pv, dict) else pv
            if expr is None:
                L.append(f"    # 参数 {pk}={pv!r}: 非表达式值, 需人工确认")
                continue
            prop = aliases.get(pk, pk)
            if prop in already_set:  # 与 mode 选择器重复, 跳过
                continue
            already_set.add(prop)
            src_note = _source_note(pv)
            L.append(f"    {var}.set({_py_str(prop)}, {_py_str(expr)}){src_note}")

    # 边界选择
    L.extend(_gen_selection(var, bc))

    # 空参数特征补充说明
    if fmap.get("no_params") and not params:
        L.append(f"    # 特征 {feature} 无参数（使用默认设置）")
    return L


def _gen_selection(var: str, bc: dict) -> list[str]:
    """生成边界选择代码（best-effort）。

    all_boundaries/all_domains → 全选; manual 命名选择 → 注释说明。
    """
    sel = bc.get("selections") or {}
    names = sel.get("names") or []
    labels = sel.get("labels") or []
    stype = sel.get("selection_type") or "manual"
    L: list[str] = []
    if not names:
        return L
    if stype in ("all_boundaries", "all_domains"):
        L.append(f"    {var}.selection().all()")
        return L
    # manual: 引用命名选择（几何中需存在该选择）
    L.append(f"    # 边界选择: {labels or names}")
    L.append(f"    # 需先在几何中定义命名选择后启用: {var}.selection().named({_py_str(names[0])})")
    return L


def _source_note(pv) -> str:
    """参数来源标注注释。"""
    if not isinstance(pv, dict):
        return ""
    src = pv.get("source")
    if src == "default":
        return "  # source=default"
    conf = pv.get("confidence")
    if src:
        return f"  # source={src}" + (f" ({conf})" if conf else "")
    return ""


def _gen_initial_conditions(interfaces: list) -> list[str]:
    """生成初始条件代码。"""
    L: list[str] = []
    has_any = False
    for pi in interfaces:
        if not isinstance(pi, dict):
            continue
        tag = pi.get("tag")
        ics = pi.get("initial_conditions") or []
        for ic in ics:
            if not isinstance(ic, dict) or not ic.get("feature_name"):
                continue
            has_any = True
            init_type = _INITIAL_FEATURE_TYPES.get(ic["feature_name"], "InitialValues")
            short = _short("InitialValues")
            L.append(f"    # 初始条件: {tag}.{ic['feature_name']}")
            L.append(f"    {tag}.feature().create({_py_str(short)}, {_py_str(init_type)})")
            iv = f"{tag}_{short}"
            L.append(f"    {iv} = {tag}.feature({_py_str(short)})")
            for pk, pv in (ic.get("parameters") or {}).items():
                expr = _synthesize_expression(pv) if isinstance(pv, dict) else pv
                if expr is None:
                    continue
                L.append(f"    {iv}.set({_py_str(pk)}, {_py_str(expr)}){_source_note(pv)}")
            L.append("")
    if not has_any:
        L.append("    # 未定义初始条件（瞬态问题需人工补充 InitialValues 节点）")
        L.append("")
    return L


def _gen_materials(interfaces: list, warnings: list[str]) -> list[str]:
    """生成材料指派注释（livelink 内置材料创建路径复杂, 先注释标记）。"""
    L: list[str] = []
    total = 0
    for pi in interfaces:
        if not isinstance(pi, dict):
            continue
        for ma in pi.get("material_assignments") or []:
            if not isinstance(ma, dict):
                continue
            mat = ma.get("material") or {}
            total += 1
            name = mat.get("name") or "(未命名)"
            src = mat.get("source") or "built_in"
            dom = (ma.get("selections") or {}).get("labels") or (ma.get("selections") or {}).get("names") or []
            L.append(f"    # 材料指派: {name!r} (source={src}) → 域 {dom}")
            if mat.get("parameters"):
                L.append("    #   自定义物性参数需在 COMSOL 中配置材料节点:")
                for pk, pv in mat.get("parameters", {}).items():
                    expr = _synthesize_expression(pv) if isinstance(pv, dict) else pv
                    if expr:
                        L.append(f"    #     {pk} = {expr}")
    if total == 0:
        L.append("    # 未定义材料指派（求解需先在 COMSOL 中添加材料）")
    warnings.append(f"材料指派共 {total} 条, 已生成为注释 (需在 COMSOL 中人工配置)")
    L.append("")
    return L


def _gen_couplings(bc_schema: dict) -> list[str]:
    """生成多物理场耦合注释（livelink 加耦合接口较复杂, 先注释标记）。"""
    couplings = bc_schema.get("couplings") or []
    L: list[str] = []
    if not couplings:
        L.append("    # 未定义多物理场耦合")
        L.append("")
        return L
    L.append("    # ── 多物理场耦合（需在 COMSOL 中人工添加耦合节点） ──")
    for c in couplings:
        if not isinstance(c, dict):
            continue
        ctype = c.get("coupling_type") or "?"
        direction = c.get("direction") or "?"
        fr = c.get("from_tag", "?")
        to = c.get("to_tag", "?")
        rationale = c.get("rationale") or ""
        L.append(f"    # 耦合: {fr} → {to}  [{ctype}, {direction}]")
        if rationale:
            L.append(f"    #   理由: {rationale}")
    L.append("")
    return L


def _gen_mesh(bc_schema: dict, interfaces: list, warnings: list[str]) -> list[str]:
    """生成网格代码。"""
    L = [
        "    # ── 3. 网格 ──",
        "    mesh = model.java.component(\"comp1\").mesh().create(\"mesh1\")",
        "    mesh.autoMeshSize(4)   # 1=极粗 ... 5=细",
    ]
    # 网格提示 → 注释
    hints: list[str] = []
    for pi in interfaces:
        if isinstance(pi, dict) and pi.get("mesh_hints"):
            mh = pi["mesh_hints"]
            tag = pi.get("tag", "?")
            if mh.get("max_element_size"):
                expr = _synthesize_expression(mh["max_element_size"]) if isinstance(mh["max_element_size"], dict) else mh["max_element_size"]
                hints.append(f"{tag}: max_element_size={expr}")
            if mh.get("boundary_layers"):
                hints.append(f"{tag}: 需边界层网格")
    if hints:
        L.append("    # 网格提示: " + "; ".join(hints))
    L.append("    mesh.run()")
    L.append("")
    return L


def _gen_solver(bc_schema: dict) -> list[str]:
    """根据 study_type 生成求解步骤代码。"""
    gss = bc_schema.get("global_solver_settings") or {}
    study_type = gss.get("study_type") or "stationary"
    L = ["    # ── 4. 求解 ──"]

    time_settings = gss.get("time_settings") or {}
    freq_settings = gss.get("frequency_settings") or {}

    if study_type == "stationary":
        L += [
            "    model.java.study().create(\"std1\")",
            "    model.java.study(\"std1\").feature().create(\"stat\", \"Stationary\")",
        ]
    elif study_type == "time_dependent":
        tlist = time_settings.get("time_range", "range(0, 15, 600)")
        L += [
            "    model.java.study().create(\"std1\")",
            "    model.java.study(\"std1\").feature().create(\"time\", \"Time\")",
            f"    model.java.study(\"std1\").feature(\"time\").set(\"tlist\", {_py_str(tlist)})",
            "    # 时间单位提示: " + str(time_settings.get("time_unit", "s")),
        ]
    elif study_type in ("frequency_transient", "frequency_stationary"):
        freq = freq_settings.get("frequency", "2.45[GHz]")
        tlist = time_settings.get("time_range", "range(0, 15, 600)")
        second_step = "transient" if study_type == "frequency_transient" else "stationary"
        L += [
            "    # 研究 1: 频域求解（电磁场）",
            "    model.java.study().create(\"std1\")",
            "    model.java.study(\"std1\").feature().create(\"freq\", \"Frequency\")",
            f"    model.java.study(\"std1\").feature(\"freq\").set(\"freq\", {_py_str(freq)})",
            f"    # 研究 2: {'瞬态' if second_step == 'transient' else '稳态'}求解（传热）",
            "    model.java.study().create(\"std2\")",
        ]
        if second_step == "transient":
            L += [
                "    model.java.study(\"std2\").feature().create(\"time\", \"Time\")",
                f"    model.java.study(\"std2\").feature(\"time\").set(\"tlist\", {_py_str(tlist)})",
            ]
        else:
            L += ["    model.java.study(\"std2\").feature().create(\"stat\", \"Stationary\")"]
    elif study_type == "parametric":
        L += [
            "    model.java.study().create(\"std1\")",
            "    model.java.study(\"std1\").feature().create(\"stat\", \"Stationary\")",
        ]
        ps = gss.get("parametric_sweep")
        if ps:
            L.append(f"    # 参数扫描: {ps.get('parameter_name')} = {ps.get('values')}")
    else:
        L += ["    model.java.study().create(\"std1\")",
              "    model.java.study(\"std1\").feature().create(\"stat\", \"Stationary\")",
              f"    # 未知 study_type={study_type!r}, 已回退为稳态"]

    # 求解器 + 执行
    n_studies = 2 if study_type in ("frequency_transient", "frequency_stationary") else 1
    for i in range(1, n_studies + 1):
        L += [
            f"    model.java.sol().create(\"sol{i}\")",
            f"    model.java.sol(\"sol{i}\").study(\"std{i}\")",
            f"    model.java.sol(\"sol{i}\").attach(\"std{i}\")",
            f"    model.java.sol(\"sol{i}\").runAll()",
        ]

    # solver_sequence_hints 注释
    hints = gss.get("solver_sequence_hints")
    if hints:
        L.append("    # 求解顺序提示:")
        for h in hints:
            if isinstance(h, dict):
                L.append(f"    #   {h.get('step_type')} ({', '.join(h.get('physics_tags', []))}): {h.get('description', '')}")
    L.append("")
    return L


# ── 3) 辅助 ─────────────────────────────────────────────

def _md(bc_schema: dict, key: str):
    """读 metadata 字段。"""
    md = bc_schema.get("metadata")
    if isinstance(md, dict):
        return md.get(key)
    return None


def _sanitize_model_name(title: str) -> str:
    """把标题转成 COMSOL 模型名（合法标识符）。"""
    slug = re.sub(r"[^0-9a-zA-Z_]+", "_", str(title)).strip("_").lower()
    if not slug:
        return "model"
    if slug[0].isdigit():
        slug = "m_" + slug
    return "model_" + slug[:40]


def save_script(script_str: str, path: str | os.PathLike) -> None:
    """把脚本写入文件（UTF-8）。"""
    p = Path(path)
    if p.parent and not p.parent.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(script_str, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """命令行入口: python -X utf8 -m src.command_engine_b input.json [output_dir]"""
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__)
        return 1
    input_path = argv[0]
    output_dir = argv[1] if len(argv) > 1 else None

    with open(input_path, "r", encoding="utf-8") as fp:
        bc_schema = json.load(fp)

    script, errors, warnings = generate_script(bc_schema, output_dir)

    if errors:
        print("=== SCHEMA 校验错误 (需退回 Agent A) ===")
        for e in errors:
            print(" -", e)
    if warnings:
        print("=== 警告 ===")
        for w in warnings:
            print(" -", w)

    out_path = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
    out_file = out_path / f"{_sanitize_model_name(_md(bc_schema, 'title') or 'model')}.py"
    save_script(script, out_file)
    print(f"脚本已生成: {out_file}")
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
