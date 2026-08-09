"""
检查 COMSOL 实际安装的模块：尝试更多命名方式
"""
import os
import sys
os.environ["COMSOL_ROOT"] = r"D:\COMSOL 6.3\COMSOL63\Multiphysics"

from mph import start
client = start()
model = client.create("module_check")

try:
    model.java.component().create("comp1", True)
    model.java.component("comp1").geom().create("geom1", 3)
    geom = model.java.component("comp1").geom("geom1")
    blk = geom.feature().create("blk1", "Block")
    blk.set("size", "10[mm] 10[mm] 10[mm]")
    geom.run()
    comp = model.java.component("comp1")
    physics = comp.physics()

    # 通过不同的命名方式来试探
    # 注意：COMSOL 6.3 可能用不同的命名约定
    test_names = [
        # === RF / 电磁波 ===
        "ElectromagneticWaves", "emw", "EMW",
        "ElectromagneticWavesFrequencyDomain",
        "RadioFrequency", "rf", "RF",
        "WaveOptics",
        # === AC/DC ===
        "ACDC", "acdc", "AC/DC",
        "ElectricCurrents", "ec", "EC",
        "MagneticFields", "mf", "MF",
        "RotatingMachinery", "rmm",
        "Magnetostatics",
        # === 传热 ===
        "HeatTransfer", "Heat Transfer",
        "BioheatTransfer", "bioheat",
        # === MEMS ===
        "MEMS", "mems",
        # === 声学 ===
        "Acoustics", "PressureAcoustics",
        # === 化学 ===
        "TransportOfDilutedSpecies", "tds", "Transport",
        "ChemicalReactionEngineering",
        # === 优化 ===
        "Optimization", "opt",
        # === 等离子体 ===
        "Plasma",
        # === 结构力学 ===
        "SolidMechanics", "Shell", "Membrane", "Beam", "Truss",
        # === 流体 ===
        "LaminarFlow", "TurbulentFlow", "CreepingFlow",
        # === 数学 ===
        "CoefficientFormPDE", "DomainODE",
    ]

    print("Trying to create physics interfaces...")
    print()

    for name in test_names:
        try:
            tag = f"t{name[:4]}"[:6]
            physics.create(tag, name, "geom1")
            # 看 getType 返回什么
            phys_obj = comp.physics(tag)
            try:
                ptype = phys_obj.getType()
                print(f"[OK]    '{name}' -> type={ptype}")
            except:
                print(f"[OK]    '{name}' (getType failed)")
            # 删除以便下次
            try:
                phys_obj.remove()
            except:
                pass
        except Exception as e:
            err = str(e)[:100]
            if "未知物理场" not in err and "Unknown" not in err:
                print(f"[??]    '{name}' - {err}")

    # 列出所有已安装模块
    print("\n--- Trying to list modules via product info ---")
    try:
        # 看 mph client 有没提供方法
        print(f"  client.models() = {client.models()}")
    except:
        pass

    # 尝试通过模型对象获取一些信息
    try:
        versions = model.java.version()
        print(f"  model.java.version() = {versions}")
    except:
        pass

    # 检查 COMSOL 安装目录下的 modules 文件夹
    print("\n--- Checking installation directory modules ---")
    modules_dir = r"D:\COMSOL 6.3\COMSOL63\Multiphysics\modules"
    if os.path.exists(modules_dir):
        for f in sorted(os.listdir(modules_dir)):
            print(f"  {f}")
    else:
        print(f"  {modules_dir} not found")

    # 检查 licenses 目录
    print("\n--- Checking license files ---")
    for root, dirs, files in os.walk(r"D:\COMSOL 6.3"):
        for f in files:
            if f.endswith(".lic") or f.endswith(".dat"):
                print(f"  {os.path.join(root, f)}")

except Exception as e:
    print(f"\nERROR: {e}")
    import traceback
    traceback.print_exc()

finally:
    try:
        client.clear()
    except:
        pass
    print("\nDone.")
