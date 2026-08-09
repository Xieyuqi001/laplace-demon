"""
COMSOL 模型树枚举器
连上 COMSOL 实例，枚举各物理接口下可用的特征（BC）节点及其参数。

输出: knowledge_base/comsol_model_tree.json
运行方式: D:\Python3.9\Python39\python.exe scripts/enumerate_model_tree.py

注意: 脚本运行时 COMSOL 会弹一个后台进程，完成后自动清理。
"""

import os
import json
import sys

# ====== 环境配置 ======
os.environ["COMSOL_ROOT"] = r"D:\COMSOL 6.3\COMSOL63\Multiphysics"

# ====== 待枚举的物理接口 ======
# (tag, Java名称, 分类)
# 从 COMSOL GUI "Add Physics" 树中的标准名称
PHYSICS_INTERFACES = [
    # ── 传热 ──
    ("ht",        "HeatTransferInSolids",     "heat_transfer"),
    ("bioheat",   "BioheatTransfer",          "heat_transfer"),
    ("ht_fluid",  "HeatTransferInFluids",     "heat_transfer"),

    # ── 固体力学 ──
    ("solid",     "SolidMechanics",           "structural_mechanics"),

    # ── 流体 ──
    ("spf",       "LaminarFlow",              "fluid_dynamics"),
    ("spf_turb",  "TurbulentFlow",            "fluid_dynamics"),

    # ── 电磁 ──
    ("ec",        "ElectricCurrents",         "electromagnetics"),
    ("acdc",      "MagneticFields",           "electromagnetics"),
    ("emw",       "ElectromagneticWaves",     "electromagnetics"),

    # ── 数学/其他 ──
    ("pde_g",     "CoefficientFormPDE",       "mathematics"),
]

# ====== 已知特征类型清单（供逐项尝试） ======
# 每个物理接口下常见的 BC/特征节点类型
# 来源于 COMSOL GUI 的 "Physics -> Boundaries" 上下文菜单
KNOWN_FEATURE_TYPES = {
    "ht": [
        "Temperature",          # 固定温度 T0
        "HeatFlux",             # 热通量 q0 / h-Text
        "ConvectiveHeatFlux",  # 对流换热 h, Text
        "Radiation",            # 辐射
        "ThermalInsulation",   # 热绝缘 (默认)
        "BoundaryHeatSource",  # 边界热源
        "Outflow",             # 流出
        "ThinLayer",           # 薄层
        "ContactResistance",   # 接触热阻
        "PeriodicCondition",   # 周期性条件
        "Symmetry",            # 对称
        "InitialValues",       # 初始值
    ],
    "bioheat": [
        "Temperature",
        "HeatFlux",
        "ConvectiveHeatFlux",
        "Radiation",
        "ThermalInsulation",
        "BoundaryHeatSource",
        "Outflow",
        "BiologicalTissue",    # 生物组织节点（含灌注、代谢）
        "ArterialInlet",       # 动脉入口
        "VenousOutlet",        # 静脉出口
        "InitialValues",
    ],
    "solid": [
        "FixedConstraint",         # 固定约束
        "PrescribedDisplacement",   # 指定位移 u0/v0/w0
        "Free",                    # 自由 (默认)
        "BoundaryLoad",            # 边界载荷
        "Pressure",                # 压力
        "Roller",                  # 滚动支撑
        "Symmetry",                # 对称
        "SpringFoundation",        # 弹簧基础
        "Damper",                  # 阻尼器
        "RigidConnector",          # 刚性连接器
        "InitialStress",           # 初始应力
        "InitialStrain",           # 初始应变
        "ThinElasticLayer",        # 薄弹性层
        "ThinLowReflectingLayer",  # 薄低反射层
        "Contact",                 # 接触
        "PredeformedConfiguration",# 预变形配置
    ],
    "spf": [
        "Inlet",            # 入口
        "Outlet",           # 出口
        "Wall",             # 壁面
        "Symmetry",         # 对称
        "OpenBoundary",     # 开放边界
        "PeriodicFlowCondition",  # 周期流条件
        "InitialValues",    # 初始值
        "VolumeForce",      # 体积力
        "FluidFluidInterface",  # 流-流界面
        "SlipWall",         # 滑移壁面
        "NoSlipWall",       # 无滑移壁面 (默认)
    ],
    "spf_turb": [
        "Inlet",
        "Outlet",
        "Wall",
        "Symmetry",
        "OpenBoundary",
        "PeriodicFlowCondition",
        "InitialValues",
        "VolumeForce",
        "SlipWall",
        "WallTreatment",    # 壁面处理
    ],
    "ec": [
        "ElectricPotential",     # 电势 V
        "Ground",               # 接地 (V=0)
        "ElectricInsulation",   # 电绝缘 (默认)
        "NormalCurrentDensity", # 法向电流密度
        "CurrentSource",        # 电流源
        "ContactResistance",    # 接触电阻
        "ThinLayer",            # 薄层
        "InitialValues",       # 初始值
        "PeriodicCondition",   # 周期性条件
        "Symmetry",            # 对称
    ],
    "acdc": [
        "MagneticInsulation",      # 磁绝缘 (默认)
        "InitialValues",           # 初始值
        "MagneticFluxDensity",     # 磁通密度
        "SurfaceCurrent",          # 表面电流
        "AmpèresLaw",              # 安培定律
        "CoilExcitation",          # 线圈激励
        "PeriodicCondition",       # 周期性条件
        "Symmetry",                # 对称
    ],
    "emw": [
        "PerfectElectricConductor",     # 理想导体 (默认)
        "ImpedanceBoundaryCondition",   # 阻抗边界
        "ScatteringBoundaryCondition",  # 散射边界
        "Port",                         # 端口激励
        "LumpedPort",                   # 集总端口
        "PerfectMagneticConductor",     # 理想磁导体
        "SurfaceCurrent",               # 表面电流
        "SurfaceMagneticCurrent",       # 表面磁流
        "PeriodicCondition",            # 周期性条件
        "InitialValues",               # 初始值
        "MatchedBoundary",             # 匹配边界
        "TransitionBoundaryConduction", # 过渡边界(传导)
    ],
}


def get_feature_parameters_java(feature, model):
    """
    通过多种方式尝试读取特征的参数列表。
    返回 {param_name: {type, default, description}, ...}
    """
    params = {}
    try:
        # ===== 方式1: 尝试 getParameterNames() =====
        try:
            param_names = feature.getParameterNames()
            if param_names and hasattr(param_names, 'toArray'):
                names = param_names.toArray()
            elif param_names and hasattr(param_names, '__getitem__'):
                names = list(param_names)
            elif isinstance(param_names, (list, tuple)):
                names = param_names
            elif param_names is None:
                names = []
            else:
                # 检查是否是 Java String[]
                from java.lang import String
                if hasattr(param_names, '__len__') and hasattr(param_names, '__getitem__'):
                    names = [str(param_names[i]) for i in range(len(param_names))]
                else:
                    names = []
        except Exception:
            names = []

        if not names:
            # ===== 方式2: 尝试 getParameters() =====
            try:
                params_obj = feature.getParameters()
                if params_obj and hasattr(params_obj, 'keySet'):
                    names_set = params_obj.keySet()
                    names = [str(n) for n in names_set.toArray()] if hasattr(names_set, 'toArray') else []
                elif params_obj and hasattr(params_obj, 'keys'):
                    names = list(params_obj.keys())
                else:
                    names = []
            except Exception:
                names = []

        if not names:
            # ===== 方式3: 尝试 getProperty("Parameters") 或 getProperty("param") =====
            try:
                prop = feature.getStringProperty("Parameters")
                if prop:
                    names = [n.strip() for n in prop.split(";") if n.strip()]
            except Exception:
                pass

        if not names:
            # ===== 方式4: 尝试 getStringProperty("ParameterNames") =====
            try:
                prop_names = feature.getStringArrayProperty("ParameterNames")
                names = list(prop_names) if prop_names else []
            except Exception:
                pass

        if not names:
            # ===== 方式5: 尝试 getDescriptor("param").getString("name") =====
            try:
                # 先尝试获取所有 descriptor
                descriptors = feature.getDescriptors()
                if descriptors:
                    for desc in descriptors:
                        try:
                            pname = desc.getString("name")
                            ptype = desc.getString("type")
                            pdefault = desc.getString("default")
                            if pname and pname not in params:
                                params[pname] = {
                                    "type": str(ptype) if ptype else "unknown",
                                    "default": str(pdefault) if pdefault else "",
                                }
                        except:
                            pass
            except Exception:
                pass

        # 对获取到的参数名，读取当前值
        for name in names:
            if name in params:
                continue
            try:
                value = feature.getStringProperty("param", name)
                params[name] = {
                    "type": "string",  # COMSOL 参数统一为字符串表达式
                    "default": str(value) if value else "",
                    "description": name,  # 占位，实际描述可以从 resource bundle 获取
                }
            except Exception:
                try:
                    value = feature.getParam(name)
                    params[name] = {
                        "type": "string",
                        "default": str(value) if value else "",
                    }
                except Exception:
                    params[name] = {
                        "type": "unknown",
                        "default": "",
                    }

    except Exception as e:
        params["_error"] = str(e)

    return params


def enumerate_physics(model):
    """主枚举逻辑"""
    result = {}
    comp = model.java.component("comp1")
    geom = comp.geom("geom1")

    for tag, java_name, category in PHYSICS_INTERFACES:
        print(f"  处理: {tag} ({java_name})")
        interface_data = {
            "java_name": java_name,
            "category": category,
            "available_features": {},
        }

        try:
            # 创建物理接口
            model.java.component("comp1").physics().create(tag, java_name, "geom1")
            physics = comp.physics(tag)

            # 尝试遍历已知特征类型
            known_feats = KNOWN_FEATURE_TYPES.get(tag, [])

            for feat_type in known_feats:
                try:
                    # 创建特征节点
                    feat_name = f"test_{feat_type.lower()}"
                    feature = physics.feature().create(feat_name, feat_type)

                    # 读取参数
                    params = get_feature_parameters_java(feature, model)

                    interface_data["available_features"][feat_type] = {
                        "status": "created_successfully",
                        "parameters": params,
                        "parameter_count": len(params),
                    }
                    print(f"    [OK] {feat_type} ({len(params)} params)")

                except Exception as e:
                    err_msg = str(e)
                    interface_data["available_features"][feat_type] = {
                        "status": f"failed: {err_msg[:120]}",
                        "parameters": {},
                        "parameter_count": 0,
                    }
                    print(f"    [X] {feat_type} - {err_msg[:80]}")

            result[tag] = interface_data

        except Exception as e:
            result[tag] = {
                "java_name": java_name,
                "category": category,
                "error": str(e)[:200],
            }
            print(f"    ❌ 接口创建失败: {e}")

    return result


def main():
    print("=" * 60)
    print("COMSOL Model Tree Enumerator")
    print("=" * 60)

    try:
        print("\n[1/4] Connecting to COMSOL...")
        from mph import start
        client = start()
        print("  [OK] Connected")

        print("\n[2/4] Creating temporary model...")
        model = client.create("tree_enumeration")
        model.java.component().create("comp1", True)
        model.java.component("comp1").geom().create("geom1", 3)

        # 建一个简单的方块，使部分 BC 能引用边界
        geom = model.java.component("comp1").geom("geom1")
        block = geom.feature().create("blk1", "Block")
        block.set("size", "10[mm] 10[mm] 10[mm]")
        geom.run()
        print("  [OK] Geometry: 10mm cube")

        print("\n[3/4] Enumerating physics interfaces...")
        result = enumerate_physics(model)

        print("\n[4/4] Saving results...")
        output_path = r"D:\pycharm\L2Comsol\knowledge_base\comsol_model_tree.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"  [OK] Saved to: {output_path}")

        # 打印汇总
        print("\n" + "=" * 60)
        print("Summary")
        print("=" * 60)
        for tag, data in result.items():
            if "error" in data:
                print(f"  {tag}: ERROR - {data['error']}")
            else:
                features = data.get("available_features", {})
                succeeded = sum(1 for f in features.values() if f["status"] == "created_successfully")
                failed = sum(1 for f in features.values() if f["status"].startswith("failed"))
                total = len(features)
                print(f"  {tag} ({data['category']}): {total} features ({succeeded} OK, {failed} failed)")

    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        try:
            client.clear()
            print("\n[OK] COMSOL connection cleaned up")
        except Exception:
            pass


if __name__ == "__main__":
    main()
