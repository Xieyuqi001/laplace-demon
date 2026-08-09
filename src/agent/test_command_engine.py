# -*- coding: utf-8 -*-
"""
单元测试: Command Engine B (command_engine_b)
=============================================
把 BC Schema JSON 翻译为 livelink Python 脚本（纯代码生成器, 不连 COMSOL）。

覆盖:
  1. validate_schema_complete  完整实例 → 无错误
  2. validate_schema_complete  缺必填参数 → errors 非空（退回 Agent A 机制）
  3. generate_script  chip_cooling 多物理场 → physics().create / 模式映射 / 去重
  4. generate_script  TemperatureBoundary (T0=37[degC]) → set("T0", "37[degC]")
  5. generate_script  EMW 微波热疗 → PerfectElectricConductor / CoaxialPort
  6. generate_script  求解类型 stationary / time_dependent / frequency_transient
  7. 纯函数保证: 生成脚本可被 compile() 编译, 不 import mph, 不启动 COMSOL
  8. save_script   写文件

运行:
  python -X utf8 -m pytest src/agent/test_command_engine.py -v
"""

import json
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.command_engine_b import (
    generate_script,
    save_script,
    validate_schema_complete,
)

SCHEMA_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "schemas", "bc_schema.json")
CHIP_COOLING_PATH = os.path.join(os.path.dirname(__file__), "..", "..",
                                 "knowledge_base", "structured", "01_chip_cooling.json")
MICROWAVE_PATH = os.path.join(os.path.dirname(__file__), "..", "..",
                              "knowledge_base", "structured", "03_microwave_therapy.json")


# ── 测试夹具 ────────────────────────────────────────────

def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def _complete(mapping: dict, title: str = "测试模型") -> dict:
    """把案例库的 bc_schema_mapping（部分字段）补齐为完整 BC Schema 实例。

    模拟 Agent A 的 finalize：补 schema_version / metadata / selections.names。
    """
    s = json.loads(json.dumps(mapping))
    s["schema_version"] = "1.0"
    s["metadata"] = {"title": title, "tags": {"dimension": "3D"}}
    for pi in s.get("physics_interfaces") or []:
        for bc in pi.get("boundary_conditions") or []:
            if not bc.get("selections") or not bc["selections"].get("names"):
                bc["selections"] = {"names": ["sel_auto"]}
            # 模拟 Agent A finalize: 案例库映射省略的必填参数补默认值
            if bc.get("feature_name") == "Outlet" and not bc["parameters"].get("p0"):
                bc["parameters"]["p0"] = {"expression": "0[Pa]", "source": "default"}
        for ic in pi.get("initial_conditions") or []:
            if not ic.get("selections") or not ic["selections"].get("names"):
                ic["selections"] = {"names": ["sel_auto"]}
    return s


def _chip_cooling_schema() -> dict:
    return _complete(_load_json(CHIP_COOLING_PATH)["bc_schema_mapping"], "电子芯片冷却")


def _microwave_schema() -> dict:
    s = _complete(_load_json(MICROWAVE_PATH)["bc_schema_mapping"], "微波热疗")
    for pi in s["physics_interfaces"]:
        for bc in pi["boundary_conditions"]:
            if bc.get("feature_name") == "CoaxialPort":
                bc["mode"] = {"type": "TEM", "source": {"source": "user_specified"}}
    return s


def _tumor_ablation_example() -> dict:
    """bc_schema.json 自带的完整合法示例（射频消融 + BioHeat 耦合）。"""
    return json.loads(json.dumps(_load_json(SCHEMA_PATH)["examples"][0]))


def _minimal_temp_schema() -> dict:
    return {
        "schema_version": "1.0",
        "metadata": {"title": "温度边界测试"},
        "physics_interfaces": [
            {
                "tag": "ht",
                "comsol_interface": "HeatTransfer",
                "domain": "heat_transfer",
                "boundary_conditions": [
                    {
                        "feature_name": "TemperatureBoundary",
                        "selections": {"names": ["tissue_exterior"], "labels": ["组织外壁"]},
                        "parameters": {"T0": {"expression": "37[degC]", "source": "agent_inferred", "confidence": "high"}},
                    }
                ],
            }
        ],
        "global_solver_settings": {"study_type": "stationary"},
    }


def _assert_compiles(script: str) -> None:
    """断言脚本可被 compile() 编译（无语法/缩进错误）。"""
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        compile(script, "<generated>", "exec")


# ── 1) 校验: 完整实例 ──────────────────────────────────

def test_validate_complete_tumor_ablation():
    assert validate_schema_complete(_tumor_ablation_example()) == []


def test_validate_complete_chip_cooling():
    assert validate_schema_complete(_chip_cooling_schema()) == []


# ── 2) 校验: 缺必填参数 → errors 非空 ──────────────────

def test_validate_missing_t0():
    s = _minimal_temp_schema()
    s["physics_interfaces"][0]["boundary_conditions"][0]["parameters"] = {}
    errors = validate_schema_complete(s)
    assert errors, "TemperatureBoundary 缺 T0 应报错"
    assert any("T0" in e for e in errors)
    # 错误应带接口定位信息（退回 Agent A 所需）
    assert any("TemperatureBoundary" in e for e in errors)


def test_validate_missing_convective_h_text():
    s = _minimal_temp_schema()
    s["physics_interfaces"][0]["boundary_conditions"] = [{
        "feature_name": "HeatFluxBoundary",
        "selections": {"names": ["wall"]},
        "mode": {"HeatFluxType": "ConvectiveHeatFlux", "source": {"source": "default"}},
        "parameters": {},
    }]
    errors = validate_schema_complete(s)
    assert errors
    assert any("h" in e for e in errors)
    assert any("Text" in e for e in errors)


def test_validate_missing_mode():
    s = _minimal_temp_schema()
    s["physics_interfaces"][0]["boundary_conditions"] = [{
        "feature_name": "HeatFluxBoundary",
        "selections": {"names": ["wall"]},
        "parameters": {"q0_input": {"expression": "10[W/m^2]", "source": "default"}},
    }]
    errors = validate_schema_complete(s)
    assert errors
    assert any("mode" in e for e in errors)


def test_validate_missing_physics_interfaces():
    assert validate_schema_complete({}) != []
    assert validate_schema_complete({"physics_interfaces": []}) != []
    assert validate_schema_complete("not a dict") != []


def test_validate_missing_port_pin():
    s = _microwave_schema()
    for pi in s["physics_interfaces"]:
        for bc in pi["boundary_conditions"]:
            if bc.get("feature_name") == "CoaxialPort":
                bc["parameters"] = {"port_mode": {"expression": "TEM", "source": "default"}}
    # CoaxialPort 不强制 Pin, 仍应通过（Pin 只在 Port 特征强制）
    assert validate_schema_complete(s) == []


# ── 3) 生成: chip_cooling 多物理场 ─────────────────────

def test_generate_chip_cooling_snippets():
    script, errors, warnings = generate_script(_chip_cooling_schema())
    assert errors == []
    _assert_compiles(script)
    # 三个物理接口
    assert 'physics().create("ht", "HeatTransfer", "geom1")' in script
    assert 'physics().create("spf", "LaminarFlow", "geom1")' in script
    assert 'physics().create("rad", "SurfaceToSurfaceRadiation", "geom1")' in script
    # 域热源 HeatSource + 芯片功率
    assert 'feature().create("hsrc", "HeatSource")' in script
    assert 'set("P0", "5[W]")' in script
    # 对流热通量 → 映射为 HeatFluxBoundary + 对流模式
    assert 'set("HeatFluxType", "ConvectiveHeatFlux")' in script
    assert 'set("h", "10[W/(m^2*K)]")' in script
    assert 'set("Text", "293.15[K]")' in script
    # Outflow（便捷名）→ 真实 COMSOL 特征 ConvectiveOutflow
    assert 'feature().create("outflow", "ConvectiveOutflow")' in script
    assert 'feature().create("outflow", "Outflow")' not in script
    assert '"Outflow"' not in script  # 生成的脚本不得再出现 Outflow 特征类型
    # 入口充分发展流 → COMSOL 6.3 Laminar Inflow 边界（BoundaryCondition=LaminarInflow, LaminarInflowOption=Uav）
    assert 'set("BoundaryCondition", "LaminarInflow")' in script
    assert 'set("LaminarInflowOption", "Uav")' in script
    assert 'set("Uav", "1.5[m/s]")' in script
    # 壁面无滑移
    assert 'set("BoundaryCondition", "NoSlip")' in script
    # 辐射漫射表面（含重复特征编号去重）
    assert 'feature().create("dsurf", "DiffuseSurface")' in script
    assert 'feature().create("dsurf2", "DiffuseSurface")' in script
    # 多物理场耦合以注释标记
    assert "conjugate_heat_transfer" in script
    assert "# 耦合" in script
    # 材料以注释标记
    assert "材料指派" in script


def test_outflow_maps_to_convective_outflow():
    """Outflow 是便捷名 → FEATURE_MAP 转换为真实 COMSOL 特征 ConvectiveOutflow。

    对齐 knowledge_base/real_feature_check.json: HeatTransfer.ok 列表。
    """
    s = {
        "schema_version": "1.0",
        "metadata": {"title": "流出测试"},
        "physics_interfaces": [
            {
                "tag": "ht",
                "comsol_interface": "HeatTransfer",
                "domain": "heat_transfer",
                "boundary_conditions": [
                    {"feature_name": "Outflow", "selections": {"names": ["out"]},
                     "parameters": {}},
                ],
            }
        ],
        "global_solver_settings": {"study_type": "stationary"},
    }
    script, errors, warnings = generate_script(s)
    assert errors == []
    _assert_compiles(script)
    assert 'feature().create("outflow", "ConvectiveOutflow")' in script
    assert 'feature().create("outflow", "Outflow")' not in script


def test_convective_heat_flux_convenience_feature_creates_heat_flux_boundary():
    """ConvectiveHeatFlux 便捷特征 → create 名必须是 HeatFluxBoundary,
    再 set("HeatFluxType", "ConvectiveHeatFlux")，而非用 ConvectiveHeatFlux 当 create 名。"""
    s = {
        "schema_version": "1.0",
        "metadata": {"title": "对流测试"},
        "physics_interfaces": [
            {
                "tag": "ht",
                "comsol_interface": "HeatTransfer",
                "domain": "heat_transfer",
                "boundary_conditions": [
                    {"feature_name": "ConvectiveHeatFlux",
                     "selections": {"names": ["wall"]},
                     "parameters": {
                         "h": {"expression": "10[W/(m^2*K)]", "source": "default"},
                         "Text": {"expression": "293.15[K]", "source": "default"},
                     }},
                ],
            }
        ],
        "global_solver_settings": {"study_type": "stationary"},
    }
    script, errors, warnings = generate_script(s)
    assert errors == []
    _assert_compiles(script)
    assert 'feature().create("hflux", "HeatFluxBoundary")' in script
    assert 'feature().create("hflux", "ConvectiveHeatFlux")' not in script
    assert 'set("HeatFluxType", "ConvectiveHeatFlux")' in script
    assert 'set("h", "10[W/(m^2*K)]")' in script
    assert 'set("Text", "293.15[K]")' in script


def test_validate_missing_convective_heat_flux_h_text():
    """ConvectiveHeatFlux 便捷特征缺 h/Text → errors（与真实 COMSOL 必填一致）。"""
    s = {
        "schema_version": "1.0",
        "metadata": {"title": "对流必填测试"},
        "physics_interfaces": [
            {
                "tag": "ht",
                "comsol_interface": "HeatTransfer",
                "domain": "heat_transfer",
                "boundary_conditions": [
                    {"feature_name": "ConvectiveHeatFlux",
                     "selections": {"names": ["wall"]},
                     "parameters": {}},
                ],
            }
        ],
        "global_solver_settings": {"study_type": "stationary"},
    }
    errors = validate_schema_complete(s)
    assert any("h" in e for e in errors)
    assert any("Text" in e for e in errors)


# ── 4) 生成: TemperatureBoundary ────────────────────────

def test_generate_temperature_boundary():
    script, errors, warnings = generate_script(_minimal_temp_schema())
    assert errors == []
    _assert_compiles(script)
    assert 'feature().create("temp", "TemperatureBoundary")' in script
    assert 'set("T0", "37[degC]")' in script
    # 头注释包含模型标题
    assert "温度边界测试" in script


def test_generate_tumor_ablation_example():
    script, errors, warnings = generate_script(_tumor_ablation_example())
    assert errors == []
    _assert_compiles(script)
    assert 'physics().create("ec", "ElectricCurrents", "geom1")' in script
    assert 'set("V0", "22[V]")' in script
    assert 'feature().create("temp", "TemperatureBoundary")' in script
    assert 'set("T0", "37[degC]")' in script


# ── 5) 生成: EMW 微波热疗 ──────────────────────────────

def test_generate_microwave_emw():
    script, errors, warnings = generate_script(_microwave_schema())
    assert errors == []
    _assert_compiles(script)
    assert 'physics().create("emw", "ElectromagneticWavesFrequencyDomain", "geom1")' in script
    assert 'feature().create("pec", "PerfectElectricConductor")' in script
    assert 'feature().create("coax", "CoaxialPort")' in script
    assert 'set("PortCoaxialModeType", "TEM")' in script
    assert 'set("Pin", "10[W]")' in script
    assert 'feature().create("sbc", "ScatteringBoundaryCondition")' in script


# ── 6) 生成: 求解类型 ──────────────────────────────────

def test_solver_stationary():
    s = _minimal_temp_schema()
    s["global_solver_settings"] = {"study_type": "stationary"}
    script, errors, _ = generate_script(s)
    assert errors == []
    _assert_compiles(script)
    assert 'feature().create("stat", "Stationary")' in script
    assert "runAll()" in script


def test_solver_time_dependent():
    s = _minimal_temp_schema()
    s["global_solver_settings"] = {
        "study_type": "time_dependent",
        "time_settings": {"time_range": "range(0, 15, 600)", "time_unit": "s"},
    }
    script, errors, _ = generate_script(s)
    assert errors == []
    _assert_compiles(script)
    assert 'feature().create("time", "Time")' in script
    assert 'set("tlist", "range(0, 15, 600)")' in script


def test_solver_frequency_transient_two_studies():
    s = _minimal_temp_schema()
    s["global_solver_settings"] = {
        "study_type": "frequency_transient",
        "time_settings": {"time_range": "range(0, 15, 600)"},
        "frequency_settings": {"frequency": "2.45[GHz]"},
        "solver_sequence_hints": [
            {"step_type": "frequency_domain", "physics_tags": ["em"], "description": "先频域"},
            {"step_type": "time_dependent", "physics_tags": ["ht"], "description": "再瞬态"},
        ],
    }
    script, errors, _ = generate_script(s)
    assert errors == []
    _assert_compiles(script)
    assert 'feature().create("freq", "Frequency")' in script
    assert 'set("freq", "2.45[GHz]")' in script
    assert 'feature().create("time", "Time")' in script
    assert 'sol("sol1")' in script and 'sol("sol2")' in script
    assert "先频域" in script  # solver_sequence_hints 注释


def test_solver_frequency_stationary_second_study_is_stationary():
    s = _minimal_temp_schema()
    s["global_solver_settings"] = {
        "study_type": "frequency_stationary",
        "frequency_settings": {"frequency": "35[GHz]"},
    }
    script, errors, _ = generate_script(s)
    assert errors == []
    _assert_compiles(script)
    # 第一研究: 频域; 第二研究: 稳态（而非 Time）
    assert 'feature().create("freq", "Frequency")' in script
    assert 'set("freq", "35[GHz]")' in script
    assert 'study("std2").feature().create("stat", "Stationary")' in script
    assert 'study("std2").feature().create("time", "Time")' not in script


# ── 7) 纯函数保证 ──────────────────────────────────────

def test_module_is_pure_generator():
    """command_engine_b 顶层不 import mph —— 生成器本身不连 COMSOL。

    用 ast 检查模块顶层 import（生成器源码里含 "from mph import start" 字样
    只是被生成的脚本字符串, 不能误判为真实 import）。
    """
    import ast

    module_path = os.path.join(os.path.dirname(__file__), "..", "command_engine_b.py")
    with open(module_path, "r", encoding="utf-8") as fp:
        tree = ast.parse(fp.read())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names]
            assert "mph" not in names, f"模块不应顶层 import mph: {node.lineno}"
    # 生成的脚本里才出现 COMSOL_ROOT / start()
    script, _, _ = generate_script(_minimal_temp_schema())
    assert "from mph import start" in script


def test_generate_missing_param_still_returns_error_and_warning():
    """缺必填参数: errors 非空（退回 Agent A）, 但仍尽力生成脚本。"""
    s = _minimal_temp_schema()
    s["physics_interfaces"][0]["boundary_conditions"][0]["parameters"] = {}
    script, errors, warnings = generate_script(s)
    assert errors  # 退回机制
    _assert_compiles(script)  # 生成结果仍是合法 Python
    assert isinstance(script, str) and len(script) > 500


def test_generated_script_uses_java_api_with_units():
    script, _, _ = generate_script(_minimal_temp_schema())
    # 符合 COMSOL_PYTHON_HANDOFF.md 模式: java() 底层 API + 带单位
    assert 'model.java.component("comp1").geom().create("geom1", 3)' in script
    assert 'blk1.set("size", "10[mm] 10[mm] 10[mm]")' in script
    assert 'mesh.autoMeshSize(4)' in script
    assert 'model.java.save(OUTPUT_PATH)' in script


# ── 8) save_script ─────────────────────────────────────

def test_save_script_writes_utf8(tmp_path):
    script, _, _ = generate_script(_minimal_temp_schema())
    out = os.path.join(str(tmp_path), "gen_model.py")
    save_script(script, out)
    assert os.path.exists(out)
    with open(out, "r", encoding="utf-8") as fp:
        content = fp.read()
    assert content == script
    assert "温度边界测试" in content  # 中文 UTF-8 保留


def test_main_cli(tmp_path):
    """命令行入口: 读 JSON 文件 → 生成脚本文件。"""
    import subprocess
    s = _minimal_temp_schema()
    in_file = os.path.join(str(tmp_path), "input.json")
    with open(in_file, "w", encoding="utf-8") as fp:
        json.dump(s, fp, ensure_ascii=False)
    out_dir = os.path.join(str(tmp_path), "out")
    code = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "src.command_engine_b", in_file, out_dir],
        capture_output=True, text=True,
    )
    assert code.returncode == 0, code.stderr
    py_files = [f for f in os.listdir(out_dir) if f.endswith(".py")]
    assert py_files, f"未生成 .py 文件: {os.listdir(out_dir)}"
