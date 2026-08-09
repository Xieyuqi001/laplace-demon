"""
COMSQL 模型树枚举器 v2
利用 API 反射发现的正确方法：
  - physics().create(tag, name)  -> 创建物理接口
  - feature().create(tag, type)  -> 创建特征节点
  - feature.param()              -> 枚举参数名
  - feature.getString(name)      -> 读取参数值
  - feature.params()             -> 同 param()
  - feature.properties()         -> 枚举属性名
  - feature.featureInfo()        -> 可用特征信息
  - feature.getType()            -> 特征类型
"""

import os
import json
os.environ["COMSOL_ROOT"] = r"D:\COMSOL 6.3\COMSOL63\Multiphysics"

from mph import start

# ===== 确认存在的物理接口 =====
PHYSICS_INTERFACES = {
    "ht":       {"name": "HeatTransfer",   "category": "heat_transfer"},
    "solid":    {"name": "SolidMechanics",  "category": "structural_mechanics"},
    "spf":      {"name": "LaminarFlow",     "category": "fluid_dynamics"},
    "creep":    {"name": "CreepingFlow",    "category": "fluid_dynamics"},
    "es":       {"name": "Electrostatics",  "category": "electromagnetics"},
    "shell":    {"name": "Shell",           "category": "structural_mechanics"},
    "truss":    {"name": "Truss",           "category": "structural_mechanics"},
}

# ===== 针对各接口试探的特征类型 =====
# 从 COMSOL GUI 和已知文档中收集，失败不影响进度
FEATURE_TYPE_CANDIDATES = {
    "ht": [
        "Temperature", "FixedTemperature", "TemperatureBoundary",
        "HeatFlux", "HeatFluxBoundary",
        "ConvectiveHeatFlux", "Convection",
        "Radiation", "SurfaceToAmbientRadiation",
        "ThermalInsulation",
        "BoundaryHeatSource", "HeatSource",
        "Outflow", "ConvectiveOutflow",
        "ThinLayer", "ThinFilm",
        "ContactResistance", "ThermalContact",
        "InitialValues", "InitialTemperature",
        "PeriodicCondition",
        "Symmetry",
    ],
    "solid": [
        "FixedConstraint", "Fixed",
        "PrescribedDisplacement", "Displacement",
        "Free", "FreeConstraint",
        "BoundaryLoad", "Load",
        "Pressure", "PressureLoad",
        "Roller", "RollerSupport",
        "Symmetry", "SymmetricPlane",
        "SpringFoundation", "Spring",
        "Damper",
        "RigidConnector",
        "Contact", "ContactPair",
        "ThinElasticLayer",
        "InitialStress", "InitialStrain",
        "PredeformedConfiguration",
    ],
    "spf": [
        "Inlet", "VelocityInlet",
        "Outlet", "PressureOutlet",
        "Wall", "WallCondition",
        "Symmetry", "SymmetricPlane",
        "OpenBoundary",
        "PeriodicFlowCondition", "Periodic",
        "InitialValues", "InitialFlowField",
        "VolumeForce", "Force",
        "FluidFluidInterface", "FluidInterface",
        "SlipWall", "NoSlipWall",
    ],
    "es": [
        "ElectricPotential", "Potential",
        "Ground",
        "ElectricInsulation",
        "NormalCurrentDensity", "CurrentDensity",
        "ChargeSource", "SurfaceChargeDensity",
        "InitialValues", "InitialPotential",
        "PeriodicCondition",
        "Symmetry",
        "ContactResistance",
        "ThinLayer",
    ],
    "shell": [
        "FixedConstraint",
        "PrescribedDisplacement",
        "BoundaryLoad",
        "Pressure",
        "Roller",
        "Symmetry",
        "SpringFoundation",
        "InitialStress",
        "InitialStrain",
    ],
    "truss": [
        "FixedConstraint",
        "PrescribedDisplacement",
        "BoundaryLoad",
        "InitialStress",
    ],
    "creep": [
        "Inlet", "Outlet", "Wall", "Symmetry",
        "OpenBoundary", "InitialValues", "VolumeForce",
    ],
}


def read_parameters(feature):
    """读取特征的参数列表和当前值"""
    params_info = {}

    try:
        # 方式1: param() 返回 String[]
        param_names = feature.param()
        if param_names and hasattr(param_names, '__getitem__'):
            # JPype: param() returns Java String[]
            for i in range(len(param_names)):
                name = str(param_names[i])
                try:
                    val = str(feature.getString(name))
                    params_info[name] = {"value": val}
                except:
                    params_info[name] = {"value": "?"}
    except:
        pass

    # 方式2: params() 作为备选
    if not params_info:
        try:
            param_names = feature.params()
            if param_names and hasattr(param_names, '__getitem__'):
                for i in range(len(param_names)):
                    name = str(param_names[i])
                    try:
                        val = str(feature.getString(name))
                        params_info[name] = {"value": val}
                    except:
                        params_info[name] = {"value": "?"}
        except:
            pass

    # 读取 properties
    props = {}
    try:
        prop_names = feature.properties()
        if prop_names and hasattr(prop_names, '__getitem__'):
            for i in range(len(prop_names)):
                name = str(prop_names[i])
                try:
                    val = str(feature.getString(name))
                    props[name] = {"value": val}
                except:
                    props[name] = {"value": "?"}
    except:
        pass

    return {"parameters": params_info, "properties": props, "parameter_count": len(params_info)}


def enumerate_features(physics, tag, candidates):
    """对给定的物理接口，尝试所有候选特征类型"""
    results = {}

    # 先尝试通过 featureInfo() 获取可用类型
    try:
        info_list = physics.featureInfo()
        if info_list:
            print(f"  featureInfo() methods: {[str(m) for m in dir(info_list) if not m.startswith('_')]}")
    except Exception as e:
        pass

    for ft_name in candidates:
        try:
            # 创建特征
            f_tag = f"t{ft_name[:3].lower()}"
            feature = physics.feature().create(f_tag, ft_name)
            ft_type = str(feature.getType())

            # 读取参数
            params_info = read_parameters(feature)

            results[ft_name] = {
                "status": "ok",
                "type": ft_type,
                **params_info,
            }
            print(f"    [OK] {ft_name} ({params_info['parameter_count']} params)")
            if params_info["parameter_count"] > 0:
                for pn, pv in params_info["parameters"].items():
                    print(f"          - {pn} = {pv['value']}")

        except Exception as e:
            err = str(e)[:60]
            if "未知特征" not in err:  # 只打印非"未知特征"的错误
                print(f"    [?] {ft_name} - {err}")
            # 不输出未知特征的错误信息（太常见了）

    return results


def main():
    print("=" * 60)
    print("COMSOL Model Tree Enumerator v2")
    print("=" * 60)

    print("\n[1/4] Connecting to COMSOL...")
    client = start()
    print("  [OK] Connected")

    print("\n[2/4] Creating temporary model...")
    model = client.create("tree_enum_v2")
    model.java.component().create("comp1", True)
    model.java.component("comp1").geom().create("geom1", 3)
    geom = model.java.component("comp1").geom("geom1")
    blk = geom.feature().create("blk1", "Block")
    blk.set("size", "10[mm] 10[mm] 10[mm]")
    geom.run()
    comp = model.java.component("comp1")
    print("  [OK] Geometry")

    print("\n[3/4] Enumerating physics interfaces...")
    result = {}

    for tag, iface in PHYSICS_INTERFACES.items():
        print(f"\n  --- {iface['name']} ({iface['category']}) ---")
        try:
            comp.physics().create(tag, iface["name"], "geom1")
            physics = comp.physics(tag)

            candidates = FEATURE_TYPE_CANDIDATES.get(tag, [])
            features = enumerate_features(physics, tag, candidates)

            result[tag] = {
                "java_name": iface["name"],
                "category": iface["category"],
                "features": features,
                "feature_count": len(features),
                "working_count": sum(1 for f in features.values() if f["status"] == "ok"),
            }

        except Exception as e:
            print(f"  [ERROR] Cannot create physics interface: {e}")
            result[tag] = {
                "java_name": iface["name"],
                "category": iface["category"],
                "error": str(e)[:200],
            }

    print("\n[4/4] Saving results...")
    output_path = r"D:\pycharm\L2Comsol\knowledge_base\comsol_model_tree.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"  [OK] Saved to: {output_path}")

    # 汇总
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    for tag, data in result.items():
        if "error" in data:
            print(f"  {tag}: ERROR - {data['error']}")
        else:
            total = data.get("feature_count", 0)
            working = data.get("working_count", 0)
            print(f"  {tag} ({data['category']}): {total} tried, {working} working")

    client.clear()
    print("\nDone.")


if __name__ == "__main__":
    main()
