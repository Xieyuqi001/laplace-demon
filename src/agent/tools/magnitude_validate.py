"""
工具: 物理量级验证 (validate_magnitude)
========================================
内置常见物理参数的典型量级范围,帮助 Agent 判断用户提供的参数值是否合理。

验证规则涵盖传热、流体、生物传热、电磁等领域。
"""

from typing import Any

from ..tool_base import tool


# ── 内置参数规则库 ──────────────────────────────────────

PARAMETER_RULES: dict[str, dict[str, Any]] = {
    # ── 对流换热系数 (W/(m^2*K)) ────────────────────
    "convection_coefficient": {
        "unit": "W/(m^2*K)",
        "description": "对流换热系数 h, 表示流体与固体边界的换热强度",
        "ranges": {
            "natural_air": (2, 25),
            "forced_air": (25, 250),
            "forced_water": (100, 1500),
            "boiling_water": (1000, 100000),
            "oil": (50, 500),
        },
        "default_scale": "natural_air",
        "reference": "Incropera, Fundamentals of Heat and Mass Transfer, Table 1.1",
        "tips": "自然对流一般 2-25 W/(m^2*K); 强迫空气 25-250; 水冷 100-1500; 沸腾可达 10^5",
    },

    # ── 热流密度 (W/m^2) ─────────────────────────────
    "heat_flux": {
        "unit": "W/m^2",
        "description": "热流密度 q'', 单位面积上的热功率",
        "ranges": {
            "solar_earth_surface": (0, 1360),
            "skin_heating_patch": (1000, 10000),
            "industrial_furnace": (10000, 1000000),
            "electronic_chip": (5000, 500000),
            "laser_spot": (100000, 1000000000),
        },
        "default_scale": "skin_heating_patch",
        "reference": "Standard solar constant ~1361 W/m^2; COMSOL案例库芯片热流参考",
        "tips": "太阳直射~1000 W/m^2; 热敷贴~1k-10k; 工业炉壁~10k-1M; 激光可达 GW/m^2",
    },

    # ── 温度 (°C) ────────────────────────────────────
    "temperature": {
        "unit": "°C",
        "description": "温度值, COMSOL 中生物传热推荐使用摄氏度",
        "ranges": {
            "human_body_safe": (0, 100),
            "human_tissue": (10, 60),
            "industrial_cryogenic": (-273, -50),
            "industrial_ambient": (-50, 200),
            "industrial_high": (200, 2000),
        },
        "default_scale": "human_tissue",
        "reference": "人体组织安全范围 ~0-60°C; 100°C 以上水沸腾,组织炭化",
        "tips": "体温 37°C; 热敷安全 40-45°C; 皮肤痛阈 ~45°C; 组织坏死 >50°C; 水沸腾 100°C",
    },

    # ── 组织血液灌注率 (1/s) ─────────────────────────
    "perfusion_rate": {
        "unit": "1/s",
        "description": "Pennes 生物传热方程中的血液灌注率 ωb, 单位体积血流率",
        "ranges": {
            "liver": (0.001, 0.01),
            "skin": (0.0001, 0.0005),
            "fat": (0.0001, 0.0003),
            "muscle": (0.0003, 0.001),
            "kidney": (0.01, 0.1),
            "tumor": (0.0003, 0.008),
            "bone_cortical": (0.0, 0.0001),
        },
        "default_scale": "skin",
        "reference": "Pennes bioheat eq.; 肝 ~6.4e-3/s, 皮肤 ~2e-4/s, 脂肪 ~1e-4/s",
        "tips": "肝脏高度血管化 ~6.4e-3/s; 皮肤 ~2e-4/s; 脂肪 ~1e-4/s; 肿瘤视类型而定",
    },

    # ── 导热系数 (W/(m*K)) ───────────────────────────
    "thermal_conductivity": {
        "unit": "W/(m*K)",
        "description": "导热系数 k, 材料传导热能的能力",
        "ranges": {
            "bio_tissue": (0.1, 0.6),
            "water_liquid": (0.56, 0.68),
            "air": (0.024, 0.03),
            "insulation": (0.01, 0.1),
            "plastic_polymer": (0.1, 0.5),
            "ceramic_glass": (0.5, 5),
            "metal": (10, 400),
            "diamond": (1000, 2200),
        },
        "default_scale": "bio_tissue",
        "reference": "组织~0.2-0.5 W/(m*K); 水~0.6; 空气~0.026; 铜~400; 金刚石~2200",
        "tips": "生物组织 ~0.2-0.5; 水 ~0.6; 空气 ~0.026; 金属 10-400",
    },

    # ── 比热容 (J/(kg*K)) ────────────────────────────
    "specific_heat": {
        "unit": "J/(kg*K)",
        "description": "比热容 Cp, 单位质量物质温升 1K 所需热量",
        "ranges": {
            "bio_tissue": (2000, 4000),
            "water": (3800, 4200),
            "metal": (100, 1000),
            "ceramic": (500, 1500),
            "plastic": (1000, 2500),
        },
        "default_scale": "bio_tissue",
        "reference": "水 4180 J/(kg*K); 组织 ~3000-3800; 铜 ~385; 铝 ~900",
        "tips": "生物组织 ~3000-3800; 水 4180; 金属 ~100-900",
    },

    # ── 血流速度 (m/s) ───────────────────────────────
    "blood_velocity": {
        "unit": "m/s",
        "description": "血液流动的速度, 影响血管传热",
        "ranges": {
            "capillary": (0.0001, 0.001),
            "venule": (0.001, 0.01),
            "artery_small": (0.01, 0.1),
            "artery_large": (0.1, 1.0),
            "vein_large": (0.05, 0.5),
        },
        "default_scale": "capillary",
        "reference": "人体生理学: 毛细血管~0.5 mm/s, 小动脉~3 cm/s, 大动脉~30-50 cm/s",
        "tips": "毛细血管 ~0.5 mm/s; 小动脉 ~3 cm/s; 大动脉 ~30-50 cm/s",
    },

    # ── 电导率 (S/m) ─────────────────────────────────
    "electrical_conductivity": {
        "unit": "S/m",
        "description": "电导率 σ, 材料导电能力",
        "ranges": {
            "bio_tissue_low": (0.01, 0.3),
            "bio_tissue_high": (0.3, 2.0),
            "saline": (1, 5),
            "metal": (1000000, 100000000),
            "insulator": (1e-16, 1e-6),
        },
        "default_scale": "bio_tissue_low",
        "reference": "脂肪~0.02 S/m; 肌肉~0.4; 血液~0.7; 铜~5.8e7; 铝~3.5e7",
        "tips": "脂肪 ~0.02; 肌肉 ~0.4-0.7; 铜 ~5.8e7 S/m",
    },

    # ── 热源功率 (W) ─────────────────────────────────
    "heat_source_power": {
        "unit": "W",
        "description": "热源总功率, 用于 Heat Source / Heat Rate 设置",
        "ranges": {
            "wearable_patch": (0.1, 10),
            "chip_single": (1, 150),
            "induction_heater": (100, 100000),
            "ablation_rf": (5, 60),
            "microwave_therapy": (10, 200),
        },
        "default_scale": "wearable_patch",
        "reference": "电子芯片 5-150W; 射频消融 5-60W; 微波治疗 10-200W; 工业感应加热 kW-MW",
        "tips": "发热贴 ~1-5W; 芯片 ~5-150W; 射频消融 ~10-50W",
    },

    # ── 传热系数 (整体) (W/K) ────────────────────────
    "heat_transfer_coefficient_ua": {
        "unit": "W/K",
        "description": "总传热系数 UA, 用于集中参数热模型",
        "ranges": {
            "small_electronics": (0.01, 1),
            "heatsink_desktop": (1, 10),
            "heatsink_server": (10, 100),
            "heat_exchanger": (100, 10000),
        },
        "default_scale": "small_electronics",
        "reference": "COMSOL 案例: 芯片散热器 ~3-30 W/K",
        "tips": "小型电子器件 ~0.01-1 W/K; 散热器 ~1-100; 换热器 ~100-10000",
    },
}


def _find_best_range(rule: dict[str, Any], scene: str) -> tuple[str, tuple[float, float]]:
    """
    根据场景描述选择最匹配的量级范围。
    返回 (range_key, (low, high))。
    """
    ranges = rule.get("ranges", {})
    scene_lower = scene.lower()

    # 尝试在场景关键词中匹配 range key
    best_key = rule.get("default_scale", "")
    best_score = 0

    for key in ranges:
        score = 0
        key_parts = key.lower().replace("_", " ")
        for word in key_parts.split():
            if word in scene_lower:
                score += 2
        # 额外: 如果场景包含关键组织名
        if best_key == "" and "liver" in scene_lower and "liver" in key:
            score += 5
        if "skin" in scene_lower and "skin" in key:
            score += 5
        if "fat" in scene_lower and "fat" in key:
            score += 5
        if "chip" in scene_lower and ("chip" in key or "electronic" in key):
            score += 5
        if "水" in scene_lower and "water" in key:
            score += 5
        if "air" in scene_lower and "air" in key:
            score += 5

        if score > best_score:
            best_score = score
            best_key = key

    return best_key, ranges.get(best_key, (0, float("inf")))


# ── 工具注册 ─────────────────────────────────────────────

@tool(
    name="validate_magnitude",
    description=(
        "验证物理参数的量级是否在合理范围内。"
        "当你需要判断用户提供的换热系数、热流密度、温度、灌注率等参数值是否合理时使用。"
        "内置常见物理参数的典型范围 (来自教材和 COMSOL 案例库)。"
        "返回验证状态、建议范围和参考来源。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "param_name": {
                "type": "string",
                "description": "参数名称。可选: "
                              + ", ".join(PARAMETER_RULES.keys()),
            },
            "value": {
                "type": "number",
                "description": "参数数值 (纯数字)",
            },
            "unit": {
                "type": "string",
                "description": "参数单位, 如 'W/(m^2*K)' 'W/m^2' 'degC' '1/s'",
            },
            "scene": {
                "type": "string",
                "description": "物理场景描述。如 '皮肤热敷' '肝脏消融' '芯片空气散热'",
            },
        },
        "required": ["param_name", "value", "unit", "scene"],
    },
)
def validate_magnitude(
    param_name: str,
    value: float,
    unit: str,
    scene: str,
) -> dict[str, Any]:
    """
    验证物理参数的合理性。

    返回格式:
      {
        "status": "ok" | "warning" | "error",
        "message": "描述性验证意见",
        "suggested_range": {"low": ..., "high": ..., "key": "..."},
        "reference": "参考来源",
        "unit": "..."
      }
    """
    # 查找规则
    rule = PARAMETER_RULES.get(param_name)
    if rule is None:
        # 尝试模糊匹配参数名
        candidates = [k for k in PARAMETER_RULES if param_name.lower() in k.lower()]
        if candidates:
            rule = PARAMETER_RULES.get(candidates[0])
        else:
            return {
                "param_name": param_name,
                "value": value,
                "status": "error",
                "message": f"未找到参数 '{param_name}' 的验证规则。支持的参数: {', '.join(PARAMETER_RULES.keys())}",
                "suggested_range": {},
                "reference": "",
                "unit": unit,
            }

    # 选择最佳范围
    range_key, (low, high) = _find_best_range(rule, scene)

    # 验证
    if low <= value <= high:
        status = "ok"
        message = (
            f"值 {value} {unit} 在 '{range_key}' 的合理范围内 [{low}, {high}]。"
        )
    elif value < low:
        status = "warning"
        message = (
            f"值 {value} {unit} 低于 '{range_key}' 的典型范围下限 {low}。"
            f"建议范围 [{low}, {high}]。如果确认是实际值,请检查单位是否匹配。"
        )
    else:  # value > high
        status = "warning"
        message = (
            f"值 {value} {unit} 高于 '{range_key}' 的典型范围上限 {high}。"
            f"建议范围 [{low}, {high}]。如果确认是实际值,请确认是否需要特殊条件。"
        )

    unit_expected = rule.get("unit", "")
    if unit.lower().replace(" ", "") != unit_expected.lower().replace(" ", ""):
        message += f" 注意: 期望单位 '{unit_expected}', 收到 '{unit}'。如果单位不匹配请修正。"

    return {
        "param_name": param_name,
        "value": value,
        "status": status,
        "message": message,
        "suggested_range": {
            "low": low,
            "high": high,
            "key": range_key,
            "all_ranges": rule.get("ranges", {}),
        },
        "reference": rule.get("reference", ""),
        "unit": unit_expected,
        "tips": rule.get("tips", ""),
    }
