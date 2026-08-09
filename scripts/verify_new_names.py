"""
使用 tags.json 中的正确名字验证所有物理接口
"""
import os
os.environ["COMSOL_ROOT"] = r"D:\COMSOL 6.3\COMSOL63\Multiphysics"
from mph import start

client = start()
model = client.create("name_check")
model.java.component().create("comp1", True)
model.java.component("comp1").geom().create("geom1", 3)
geom = model.java.component("comp1").geom("geom1")
blk = geom.feature().create("blk1", "Block")
blk.set("size", "10[mm] 10[mm] 10[mm]")
geom.run()

# 从 tags.json 获取的被认为之前缺失的接口名
# 来自 tags.json 的完整接口列表
to_check = [
    # 之前说缺失的
    "BioHeat",                              # 生物传热
    "ElectricCurrentsShell",                # 电流壳（已有）
    "ConductiveMedia",                      # 导电介质（可能是 ec 的体形式）
    "MagneticFieldsCurrentsOnly",           # 仅电流磁场
    "CurrentDistributionBEM",               # 电流分布 BEM
    "InductionCurrents",                    # 感应电流
    "MagnetostaticsNoCurrents",             # 无电流静磁
    "MagneticFieldFormulation",             # 磁场公式
    "ElectrostaticsBoundaryElements",       # 静电边界元
    "LaminarBubblyFlow",                    # 层流泡状流
    "TurbulentFlowkeps",                    # k-eps 湍流
    "TurbulentFlowSST",                     # SST 湍流
    "TurbulentFlowkomega",                  # k-omega 湍流
    "ReactionEng",                          # 反应工程
    "DilutedSpecies",                       # 稀物质传递
    "HeatTransferInFluids",                 # 流体传热
    "HeatTransferInSolidsAndFluids",        # 固体流体传热
    "MovingMesh",                           # 动网格
    "MultibodyDynamics",                    # 多体动力学
    "StructuralMembrane",                   # 结构膜
    "RotatingMachineryMagnetic",            # 旋转机械磁
    "SurfaceToSurfaceRadiation",            # 表面对表面辐射
    "ParticipatingMediaRadiation",          # 参与介质辐射
    "PorousMediaHeatTransfer",              # 多孔介质传热
    "NonisothermalPipeFlow",                # 非等温管流
    "FluidParticleTracing",                 # 流体粒子追踪
    "ChargedParticleTracing",               # 带电粒子追踪
    "ElectromagneticWavesBeamEnvelopes",    # 电磁波束包络
    "ElectromagneticWavesTransient",        # 瞬态电磁波
    "ThermoacousticsSinglePhysics",         # 热声学
    "TransmissionLine",                     # 传输线
    # 之前验证过的
    "HeatTransfer",
    "SolidMechanics",
    "LaminarFlow",
    "CreepingFlow",
    "Electrostatics",
    "ElectromagneticWaves",
    "ElectromagneticWavesFrequencyDomain",
    "Shell",
    "Truss",
    "PressureAcoustics",
    "Plasma",
]

i = 0
for name in to_check:
    tag = f"v{i:03d}"
    i += 1
    try:
        phys = comp.physics().create(tag, name, "geom1")
        ptype = str(phys.getType())
        print(f"[OK]  {name} -> {ptype}")
        try:
            comp.physics(tag).remove()
        except:
            pass
    except Exception as e:
        err = str(e).replace('\n', ' | ')[:80]
        print(f"[X]   {name} -> {err}")

client.clear()
print("\nDone.")
