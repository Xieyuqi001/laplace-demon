"""
枚举新物理接口的特征和参数
目标: BioHeat, ConductiveMedia, TurbulentFlowkeps, ElectromagneticWaves
"""
import os, json
os.environ["COMSOL_ROOT"] = r"D:\COMSOL 6.3\COMSOL63\Multiphysics"
from mph import start

client = start()
model = client.create("enum_new")
model.java.component().create("comp1", True)
comp = model.java.component("comp1")
comp.geom().create("geom1", 3)
geom = comp.geom("geom1")
blk = geom.feature().create("blk1", "Block")
blk.set("size", "10[mm] 10[mm] 10[mm]")
geom.run()

# 各接口的候选特征类型
FEATURE_CANDIDATES = {
    "BioHeat": [
        "TemperatureBoundary", "HeatFluxBoundary", "SurfaceToAmbientRadiation",
        "ThermalInsulation", "BoundaryHeatSource", "ConvectiveOutflow",
        "ThinLayer", "Symmetry",
        "BioHeatSource",
        "InitialValues",
    ],
    "ConductiveMedia": [
        "ElectricPotential", "Ground", "ElectricInsulation",
        "NormalCurrentDensity", "CurrentSource",
        "InitialValues", "PeriodicCondition", "ThinLayer",
        "ContactResistance", "EquationView",
    ],
    "TurbulentFlowkeps": [
        "Inlet", "Outlet", "Wall", "Symmetry",
        "OpenBoundary", "PeriodicFlowCondition",
        "VolumeForce", "InitialValues",
        "WallTreatment", "TurbulenceModel",
        "FluidFluidInterface",
    ],
    "ElectromagneticWaves": [
        "PerfectElectricConductor", "PerfectMagneticConductor",
        "Port", "LumpedPort",
        "ScatteringBoundaryCondition", "SurfaceCurrent",
        "TransitionBoundaryCondition", "ImpedanceBoundaryCondition",
        "InitialValues", "EquationView",
        "MagneticField", "ElectricField",
    ],
    "ElectromagneticWavesFrequencyDomain": [
        "PerfectElectricConductor", "PerfectMagneticConductor",
        "Port", "LumpedPort",
        "ScatteringBoundaryCondition", "SurfaceCurrent",
        "TransitionBoundaryCondition", "ImpedanceBoundaryCondition",
        "InitialValues",
    ],
}

def read_parameters(feature):
    """读取特征的参数列表和当前值（与 v2 枚举器相同的方法）"""
    params_info = {}
    try:
        param_names = feature.param()
        if param_names:
            for i in range(len(param_names)):
                name = str(param_names[i])
                try:
                    val = str(feature.getString(name))
                    params_info[name] = val[:200] if len(val) > 200 else val
                except:
                    params_info[name] = "?"
    except:
        try:
            param_names = feature.params()
            if param_names:
                for i in range(len(param_names)):
                    name = str(param_names[i])
                    try:
                        val = str(feature.getString(name))
                        params_info[name] = val[:200] if len(val) > 200 else val
                    except:
                        params_info[name] = "?"
        except:
            pass
    return params_info

results = {}

for iface_name, candidates in FEATURE_CANDIDATES.items():
    tag = iface_name[:4].lower()
    print(f"\n=== {iface_name} ===")
    try:
        comp.physics().create(tag, iface_name, "geom1")
        physics = comp.physics(tag)
        features = {}
        for ft_name in candidates:
            try:
                f_tag = f"f{ft_name[:3].lower()}"
                feature = physics.feature().create(f_tag, ft_name)
                params = read_parameters(feature)
                ftype = str(feature.getType())
                features[ft_name] = {
                    "status": "ok",
                    "type": ftype,
                    "parameters": params,
                    "param_count": len(params),
                }
                print(f"  [OK] {ft_name} ({len(params)} params)")
                if params:
                    for pn, pv in list(params.items())[:8]:
                        print(f"        - {pn} = {pv}")
                    if len(params) > 8:
                        print(f"        ... and {len(params)-8} more")
            except Exception as e:
                err = str(e).split('\n')[0][:70]
                if "未知特征" not in err and "unknown" not in err.lower():
                    print(f"  [?] {ft_name} - {err}")
        results[iface_name] = {
            "features": features,
            "feature_count": len(features),
        }
    except Exception as e:
        print(f"  [X] Cannot create interface: {str(e)[:80]}")
        results[iface_name] = {"error": str(e)[:200]}

# 保存
out_path = r"D:\pycharm\L2Comsol\knowledge_base\new_interfaces_enum.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"\nResults saved to: {out_path}")

client.clear()
print("Done.")
