# -*- coding: utf-8 -*-
"""真实 COMSOL 验收：验证 LaminarInflow 边界（修复点）在 COMSOL 6.3 中被接受并持久化。"""
import os

os.environ["COMSOL_ROOT"] = r"D:\COMSOL 6.3\COMSOL63\Multiphysics"

from mph import Client

client = Client(port=2036, host="localhost")
print("standalone:", client.standalone, "| port:", client.port, flush=True)

model = client.create("accept_laminar_inflow")

comp = model.java.component().create("comp1", True)
geom = comp.geom().create("geom1", 3)
blk1 = geom.feature().create("blk1", "Block")
blk1.set("size", "10[mm] 10[mm] 10[mm]")
geom.run()

spf = comp.physics().create("spf", "LaminarFlow", "geom1")

# ---- 核心修复点：Inlet = LaminarInflow (BoundaryCondition) + LaminarInflowOption=Uav + Uav ----
inlet = spf.feature().create("inlet", "Inlet")
inlet.set("BoundaryCondition", "LaminarInflow")
print("set BoundaryCondition=LaminarInflow            -> accepted (no exception)", flush=True)
inlet.set("LaminarInflowOption", "Uav")
print("set LaminarInflowOption=Uav                    -> accepted (no exception)", flush=True)
inlet.set("Uav", "1.5[m/s]")
print("set Uav=1.5[m/s]                               -> accepted (no exception)", flush=True)

# ---- 对照：同一 property 的非法值必须被拒绝，证明 set 在做真实枚举校验 ----
inlet_bad = spf.feature().create("inlet_bad", "Inlet")
rejected = False
try:
    inlet_bad.set("BoundaryCondition", "ThisIsNotARealBC")
except Exception as e:
    rejected = True
    print("set BoundaryCondition=ThisIsNotARealBC       -> REJECTED (validation real):", type(e).__name__, flush=True)
if not rejected:
    raise SystemExit("FAIL: invalid enum value was silently accepted -> validation not real")

# 其余 BC 确认不受影响
spf.feature().create("outlet", "Outlet").set("p0", "0[Pa]")
spf.feature().create("wall", "Wall").set("BoundaryCondition", "NoSlip")
print("Outlet p0=0[Pa] / Wall NoSlip set OK", flush=True)

OUT = r"D:\pycharm\L2Comsol\mph\accept_laminar_inflow.mph"
model.java.save(OUT)
print("saved:", OUT, "exists:", os.path.exists(OUT), flush=True)
client.clear()
print("REAL COMSOL SET-ACCEPTANCE: PASS", flush=True)
