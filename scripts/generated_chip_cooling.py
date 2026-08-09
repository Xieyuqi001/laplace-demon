# -*- coding: utf-8 -*-
"""
COMSOL Livelink 脚本 — 由 Command Engine B 自动生成
生成时间: 2026-08-09T07:39:44+00:00
模型标题: 电子芯片冷却

注意: 本脚本由 BC Schema 确定性翻译, 几何为占位块, 命名选择/材料/多物理场耦合
需在 COMSOL 中人工完善后再求解。
运行: D:/Python3.9/Python39/python.exe -u this_script.py
"""
import os

os.environ["COMSOL_ROOT"] = "D:\\COMSOL 6.3\\COMSOL63\\Multiphysics"

from mph import start

MODEL_NAME = "model"
OUTPUT_PATH = "D:\\pycharm\\L2Comsol\\mph\\model.mph"


def build_model():
    """构建 COMSOL 模型并保存为 .mph 文件。"""
    client = start()
    model = client.create(MODEL_NAME)

    # ── 1. 几何 (占位: 默认立方体, 请按实际几何替换) ──
    model.java.component().create("comp1", True)
    model.java.component("comp1").geom().create("geom1", 3)
    geom = model.java.component("comp1").geom("geom1")
    blk1 = geom.feature().create("blk1", "Block")
    blk1.set("size", "10[mm] 10[mm] 10[mm]")
    geom.run()

    # ── 2. 物理接口 ht: HeatTransfer (传热接口) ──
    ht = model.java.component("comp1").physics().create("ht", "HeatTransfer", "geom1")
    # 边界条件: HeatSource
    ht.feature().create("hsrc", "HeatSource")
    hsrc = ht.feature("hsrc")
    hsrc.set("P0", "5[W]")  # source=user_specified (high)
    # 边界选择: ['sel_auto']
    # 需先在几何中定义命名选择后启用: hsrc.selection().named("sel_auto")
    # 边界条件: ConvectiveHeatFlux
    ht.feature().create("hflux", "HeatFluxBoundary")
    hflux = ht.feature("hflux")
    hflux.set("HeatFluxType", "ConvectiveHeatFlux")
    hflux.set("h", "10[W/(m^2*K)]")  # source=agent_inferred (medium)
    hflux.set("Text", "293.15[K]")  # source=default
    # 边界选择: ['sel_auto']
    # 需先在几何中定义命名选择后启用: hflux.selection().named("sel_auto")
    # 边界条件: ThermalContact
    ht.feature().create("tcontact", "ThermalContact")
    tcontact = ht.feature("tcontact")
    tcontact.set("ds", "50[um]")  # source=user_specified (high)
    # 边界选择: ['sel_auto']
    # 需先在几何中定义命名选择后启用: tcontact.selection().named("sel_auto")
    # 边界条件: Inflow
    ht.feature().create("inflow", "Inflow")
    inflow = ht.feature("inflow")
    inflow.set("Tustr", "293.15[K]")  # source=default
    # 边界选择: ['sel_auto']
    # 需先在几何中定义命名选择后启用: inflow.selection().named("sel_auto")
    # 边界条件: Outflow
    ht.feature().create("outflow", "ConvectiveOutflow")
    outflow = ht.feature("outflow")
    # 边界选择: ['sel_auto']
    # 需先在几何中定义命名选择后启用: outflow.selection().named("sel_auto")

    # ── 2. 物理接口 spf: LaminarFlow (层流接口) ──
    spf = model.java.component("comp1").physics().create("spf", "LaminarFlow", "geom1")
    # 边界条件: Inlet
    spf.feature().create("inlet", "Inlet")
    inlet = spf.feature("inlet")
    inlet.set("BoundaryCondition", "LaminarInflow")
    inlet.set("LaminarInflowOption", "Uav")  # source=default
    inlet.set("Uav", "1.5[m/s]")  # source=user_specified (high)
    # 边界选择: ['sel_auto']
    # 需先在几何中定义命名选择后启用: inlet.selection().named("sel_auto")
    # 边界条件: Outlet
    spf.feature().create("outlet", "Outlet")
    outlet = spf.feature("outlet")
    outlet.set("p0", "0[Pa]")  # source=default
    # 边界选择: ['sel_auto']
    # 需先在几何中定义命名选择后启用: outlet.selection().named("sel_auto")
    # 边界条件: Wall
    spf.feature().create("wall", "Wall")
    wall = spf.feature("wall")
    wall.set("BoundaryCondition", "NoSlip")
    # 边界选择: ['sel_auto']
    # 需先在几何中定义命名选择后启用: wall.selection().named("sel_auto")

    # ── 2. 物理接口 rad: SurfaceToSurfaceRadiation (表面对表面辐射接口) ──
    rad = model.java.component("comp1").physics().create("rad", "SurfaceToSurfaceRadiation", "geom1")
    # 边界条件: DiffuseSurface
    rad.feature().create("dsurf", "DiffuseSurface")
    dsurf = rad.feature("dsurf")
    dsurf.set("epsilon_rad", "0.9")  # source=user_specified (high)
    # 边界选择: ['sel_auto']
    # 需先在几何中定义命名选择后启用: dsurf.selection().named("sel_auto")
    # 边界条件: DiffuseSurface
    rad.feature().create("dsurf2", "DiffuseSurface")
    dsurf2 = rad.feature("dsurf2")
    dsurf2.set("epsilon_rad", "0.85")  # source=user_specified (high)
    # 边界选择: ['sel_auto']
    # 需先在几何中定义命名选择后启用: dsurf2.selection().named("sel_auto")

    # 未定义初始条件（瞬态问题需人工补充 InitialValues 节点）

    # 未定义材料指派（求解需先在 COMSOL 中添加材料）

    # ── 多物理场耦合（需在 COMSOL 中人工添加耦合节点） ──
    # 耦合: spf → ht  [conjugate_heat_transfer, two_way]
    #   理由: 流体速度场影响传热，温度影响流体物性（密度、黏度、导热系数），双向耦合
    # 耦合: rad → ht  [surface_to_surface_radiation_ht, two_way]
    #   理由: 辐射热通量作为传热边界条件，温度场影响辐射功率

    # ── 3. 网格 ──
    mesh = model.java.component("comp1").mesh().create("mesh1")
    mesh.autoMeshSize(4)   # 1=极粗 ... 5=细
    mesh.run()

    # ── 4. 求解 ──
    model.java.study().create("std1")
    model.java.study("std1").feature().create("stat", "Stationary")
    model.java.sol().create("sol1")
    model.java.sol("sol1").study("std1")
    model.java.sol("sol1").attach("std1")
    model.java.sol("sol1").runAll()
    # 求解顺序提示:
    #   stationary (ht, spf): 不含辐射的共轭传热求解
    #   stationary (ht, spf, rad): 含辐射的共轭传热求解

    # ── 6. 保存 ──
    model.java.save(OUTPUT_PATH)
    print(f"模型已保存: {OUTPUT_PATH}", flush=True)
    client.clear()
    return OUTPUT_PATH


if __name__ == "__main__":
    print(build_model(), flush=True)
