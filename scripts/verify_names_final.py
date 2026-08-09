import os
os.environ["COMSOL_ROOT"] = r"D:\COMSOL 6.3\COMSOL63\Multiphysics"
from mph import start

client = start()
model = client.create("n")
model.java.component().create("c1", True)
model.java.component("c1").geom().create("g1", 3)
g = model.java.component("c1").geom("g1")
b = g.feature().create("b1", "Block")
b.set("size", "10[mm] 10[mm] 10[mm]")
g.run()
c = model.java.component("c1")

check = [
    "BioHeat", "ElectricCurrentsShell", "ConductiveMedia",
    "MagneticFieldsCurrentsOnly", "TurbulentFlowkeps", "TurbulentFlowSST",
    "ReactionEng", "DilutedSpecies", "MultibodyDynamics",
    "RotatingMachineryMagnetic", "MovingMesh", "SurfaceToSurfaceRadiation",
    "ElectromagneticWavesBeamEnvelopes", "ElectromagneticWavesTransient",
    "TransmissionLine", "InductionCurrents", "MagneticFieldFormulation",
    "LaminarBubblyFlow", "NonisothermalPipeFlow",
    # 已确认
    "HeatTransfer", "SolidMechanics", "LaminarFlow", "Electrostatics",
]
for i, name in enumerate(check):
    try:
        p = c.physics().create(f"z{i:03d}", name, "g1")
        print(f"[OK]  {name}")
    except Exception as e:
        err = str(e).split('\n')[0][:70]
        print(f"[X]   {name} - {err}")

client.clear()
print("\nDone.")
