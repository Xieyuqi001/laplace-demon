"""
枚举 ElectromagneticWaves 的 BC 类型
"""
import os
os.environ["COMSOL_ROOT"] = r"D:\COMSOL 6.3\COMSOL63\Multiphysics"
from mph import start

client = start()
model = client.create("rf_enum")
model.java.component().create("comp1", True)
model.java.component("comp1").geom().create("geom1", 3)
geom = model.java.component("comp1").geom("geom1")
blk = geom.feature().create("blk1", "Block")
blk.set("size", "10[mm] 10[mm] 10[mm]")
geom.run()
comp = model.java.component("comp1")

# 创建 RF 接口
physics = comp.physics()
emw = physics.create("emw1", "ElectromagneticWaves", "geom1")

# 试探 BC 特征类型
features = [
    "PerfectElectricConductor",
    "ImpedanceBoundaryCondition",
    "ScatteringBoundaryCondition",
    "Port",
    "LumpedPort",
    "PerfectMagneticConductor",
    "SurfaceCurrent",
    "SurfaceMagneticCurrent",
    "PeriodicCondition",
    "MatchedBoundary",
    "TransitionBoundaryCondition",
    "InitialValues",
    "ElectricField",
    "MagneticField",
    "WaveEquation",
    "SParameter",
    "AbsorbingBoundary",
    "PML",
    "DiffractionOrder",
    "EdgeScattering",
    "TransitionCondition",
    "ElectricPointDipole",
    "MagneticPointDipole",
    "ThinLayer",
    "ContactImpedance",
]

for ft in features:
    try:
        tag = f"f{ft[:3]}"
        feat = emw.feature().create(tag, ft)
        ft_type = feat.getType()
        # 读取参数
        params = {}
        try:
            pnames = feat.param()
            for i in range(len(pnames)):
                try:
                    name = str(pnames[i])
                    val = str(feat.getString(name))
                    params[name] = val
                except:
                    pass
        except:
            pass
        print(f"[OK]  {ft} ({len(params)} params)")
        for pn, pv in params.items():
            print(f"      - {pn} = {pv}")
    except Exception as e:
        err = str(e)[:60]
        if "未知特征" not in err:
            print(f"[?]   {ft} - {err}")

client.clear()
print("\nDone.")
