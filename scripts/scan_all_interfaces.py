"""
暴力扫描所有可能的 COMSOL 接口名
从应用程序目录看，ACDC_Module 已安装，说明接口存在
"""
import os
os.environ["COMSOL_ROOT"] = r"D:\COMSOL 6.3\COMSOL63\Multiphysics"
from mph import start

client = start()
model = client.create("final_scan")
model.java.component().create("comp1", True)
comp = model.java.component("comp1")
comp.geom().create("geom1", 3)
geom = comp.geom("geom1")
blk = geom.feature().create("blk1", "Block")
blk.set("size", "10[mm] 10[mm] 10[mm]")
geom.run()

# 完整的可能接口名列表（来自 COMSOL 文档中的 Java API）
# 注意：COMSOL 6.3 可能有多层命名规则
all_names = [
    # === AC/DC: Electric Currents ===
    "ElectricCurrents", "ElectricCurrentsInterface", "ec", "EC",
    "Currents", "Electric_currents",
    # === AC/DC: Magnetic Fields ===
    "MagneticFields", "MagneticFieldsInterface", "mf", "MF",
    "Magnetic", "ACDC", "acdc",
    # === AC/DC: Rotating Machinery ===
    "RotatingMachinery", "RotatingMachineryInterface", "rmm", "RMM",
    # === AC/DC: 更多 ===
    "Magnetostatics", "Electrostatics",
    "ElectricalCircuit", "ElectricalCircuitInterface",
    "ElectricCurrentsShell", "ElectricCurrentsInShells",
    "MagneticFieldsCurrentsOnly",
    "ElectricalConduction", "DCConduction",
    # === RF: 已确认 ===
    # === Heat Transfer: 已确认 ===
    # === MEMS ===
    "MEMS", "mems_interface",
    # === 流体 ===
    "TurbulentFlow", "TurbulentFlowInterface", "tpf",
    "TwoPhaseFlow", "TwoPhaseFlowInterface", "tpf",
    "TwoPhaseFlowPhaseField", "TwoPhaseFlowLevelSet",
    # === 化学 ===
    "TransportOfDilutedSpecies", "tds",
    "TransportOfConcentratedSpecies",
    "ChemicalReactionEngineering", "cre",
    "ReactionEngineering", "ReactingFlow",
    # === 生物传热 ===
    "BioheatTransfer", "BioHeatTransfer",
    # === 声学 ===
    "Acoustics", "AcousticsInterface",
    "PressureAcousticsFrequencyDomain",
    # === 结构 ===
    "Membrane", "mbrn",
    "Beam", "BeamInterface",
    # === 多物理场 ===
    "ThermalStress", "ThermalStressInterface",
    "JouleHeating", "JouleHeatingInterface",
    "ElectromagneticHeating", "EMHeating",
    "ConjugateHeatTransfer", "CHT",
    "FluidStructureInteraction", "FSI",
    # === 更多 AC/DC 命名风格 ===
    "ACDCInterface", "ACDC_ElectricCurrents", "ACDC_MagneticFields",
    "em", "Em", "EM",
    "ElectricCurrents(ec/em)",  # 可能是这种格式？
    # === 案例中用到的 ===
    "ElectricCurrents(em)",  # COMSOL 案例中常见格式
    "MagneticFields(mf)",
    # 试试带标点
    "Electric Currents",
    "Magnetic Fields",
    # Tag形式
    "em/ElectricCurrents",
    "mf/MagneticFields",
]

already_done = {"ElectromagneticWaves", "HeatTransfer", "SolidMechanics",
                "LaminarFlow", "CreepingFlow", "Electrostatics",
                "Shell", "Truss", "PressureAcoustics", "Plasma",
                "CoefficientFormPDE", "DomainODE"}

i = 0
for name in all_names:
    if name in already_done:
        continue
    tag = f"na{i:03d}"
    i += 1
    try:
        phys = comp.physics().create(tag, name, "geom1")
        ptype = str(phys.getType())
        print(f"[OK]  {tag} '{name}' -> {ptype}")
        comp.physics(tag).remove()
    except Exception as e:
        err = str(e).replace('\n', ' | ')[:80]
        if "未知物理场" not in err and "Unknown" not in err and "存在" not in err:
            print(f"[??]  {tag} '{name}' -> {err}")

print("\n--- Also trying with different creation syntax ---")
# 有些接口可能需要特定的参数
for name in ["ElectricCurrents", "MagneticFields", "TurbulentFlow", "TwoPhaseFlow"]:
    try:
        # 尝试不带 geom 参数
        phys = comp.physics().create(f"alt_{name[:4]}", name)
        ptype = str(phys.getType())
        print(f"[OK]  '{name}' (no geom arg) -> {ptype}")
        comp.physics(f"alt_{name[:4]}").remove()
    except Exception as e:
        err = str(e)[:60]
        print(f"[X]   '{name}' (no geom) -> {err}")

# 最后检查安装目录中是否有 jar 文件提示
print("\n--- Checking mph library for registered interfaces ---")
try:
    import mph
    mph_dir = os.path.dirname(mph.__file__)
    print(f"  mph lib: {mph_dir}")
    if os.path.exists(mph_dir):
        for f in sorted(os.listdir(mph_dir)):
            if f.endswith('.py'):
                print(f"  {f}")
except:
    pass

client.clear()
print("\nDone.")
