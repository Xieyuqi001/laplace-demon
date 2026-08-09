"""
清洁检查：每个接口用唯一标签名，确认到底哪些模块可用
"""
import os
os.environ["COMSOL_ROOT"] = r"D:\COMSOL 6.3\COMSOL63\Multiphysics"
from mph import start

client = start()
model = client.create("clean_check")
model.java.component().create("comp1", True)
comp = model.java.component("comp1")
comp.geom().create("geom1", 3)
geom = comp.geom("geom1")
blk = geom.feature().create("blk1", "Block")
blk.set("size", "10[mm] 10[mm] 10[mm]")
geom.run()

physics = comp.physics()

interfaces_to_check = [
    # 传热
    "HeatTransfer",
    "BioheatTransfer",
    # RF/电磁波
    "ElectromagneticWaves",
    "ElectromagneticWavesFrequencyDomain",
    "RadioFrequency",
    # AC/DC
    "ElectricCurrents",
    "MagneticFields",
    "RotatingMachinery",
    "Magnetostatics",
    # 结构力学
    "SolidMechanics",
    "Shell",
    "Membrane",
    "Beam",
    "Truss",
    # 流体
    "LaminarFlow",
    "TurbulentFlow",
    "CreepingFlow",
    "TwoPhaseFlow",
    # 声学
    "PressureAcoustics",
    "Acoustics",
    # 等离子体
    "Plasma",
    # MEMS
    "MEMS",  # MEMS 可能只是一个 License 标签，不是独立接口
    # 化学
    "TransportOfDilutedSpecies",
    "ChemicalReactionEngineering",
    # 数学
    "CoefficientFormPDE",
    "DomainODE",
]

i = 0
for name in interfaces_to_check:
    tag = f"chk{i:02d}"
    i += 1
    try:
        phys_obj = physics.create(tag, name, "geom1")
        ptype = phys_obj.getType()
        print(f"[OK]  {tag:6s} {name:40s} -> {ptype}")
    except Exception as e:
        err = str(e).replace('\n', ' | ')[:80]
        print(f"[X]   {tag:6s} {name:40s} -> {err}")

client.clear()
print("\nDone.")
