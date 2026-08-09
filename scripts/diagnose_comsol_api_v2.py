"""
COMSQL API 诊断 v2 - 正确使用 Java 反射
"""

import os
os.environ["COMSOL_ROOT"] = r"D:\COMSOL 6.3\COMSOL63\Multiphysics"

from mph import start
client = start()
model = client.create("diag2")

try:
    model.java.component().create("comp1", True)
    model.java.component("comp1").geom().create("geom1", 3)
    geom = model.java.component("comp1").geom("geom1")
    blk = geom.feature().create("blk1", "Block")
    blk.set("size", "10[mm] 10[mm] 10[mm]")
    geom.run()
    comp = model.java.component("comp1")

    # ===== 1. 正确使用 Java 反射看 PhysicsFeatureClient 的方法 =====
    print("=" * 60)
    print("DIAG 1: PhysicsFeatureClient methods (via Java reflection)")
    print("=" * 60)

    physics = comp.physics()
    # 先创建 LaminarFlow 和 Inlet
    physics.create("sf", "LaminarFlow", "geom1")
    spf_phys = comp.physics("sf")
    inlet = spf_phys.feature().create("inl", "Inlet")

    # 用 Java 反射获取所有方法名
    cls = inlet.getClass()
    methods = cls.getMethods()
    method_names = []
    for m in methods:
        try:
            name = str(m.getName())
            return_type = str(m.getReturnType().getName())
            param_types = [str(p.getName()) for p in m.getParameterTypes()]
            method_names.append((name, return_type, param_types))
        except:
            pass

    # 过滤出有用的方法
    interesting = [m for m in method_names
                   if any(k in m[0].lower() for k in ['param', 'prop', 'get', 'set', 'creat', 'featur', 'descrip'])
                   and m[0].lower() not in ['getclass', 'hashcode', 'notify', 'wait']]

    for name, ret, params in sorted(interesting, key=lambda x: x[0]):
        print(f"  {name}({', '.join(params)}) -> {ret}")

    # ===== 2. 尝试更多物理接口名称 =====
    print("\n" + "=" * 60)
    print("DIAG 2: More physics interface names")
    print("=" * 60)

    more_names = [
        # 传热变体
        "HeatTransfer",
        "HeatTransferInSolids",
        # 生物传热 - 可能是带 tag 的
        "BioheatTransfer",
        "HeatTransferWithBioheat",
        # 电磁变体
        "ElectricCurrents",
        "Electrostatics",
        "ElectromagneticWaves",
        "MagneticFields",
        "ACDC",
        # 固体力学 - 已验证
        "SolidMechanics",
        # 流体变体
        "LaminarFlow",
        "TurbulentFlow",
        "CreepingFlow",
        # 结构力学更多
        "Shell",
        "Membrane",
        "Beam",
        "Truss",
    ]

    for name in more_names:
        try:
            tag = f"t_{name[:3]}"
            physics.create(tag, name, "geom1")
            print(f"  [OK] '{name}'")
        except Exception as e:
            print(f"  [X] '{name}'")

    # ===== 3. 测试 HeatTransfer 的 features =====
    print("\n" + "=" * 60)
    print("DIAG 3: HeatTransfer features")
    print("=" * 60)

    try:
        ht = comp.physics("t_Hea")
        print(f"  HeatTransfer physics tag: t_Hea")
        print(f"  Attempting to enumerate feature types...")

        # 先看 PhysicsInterfaceClient 的方法
        ht_cls = ht.getClass()
        ht_methods = ht_cls.getMethods()
        ht_interesting = []
        for m in ht_methods:
            try:
                name = str(m.getName())
                ret = str(m.getReturnType().getName())
                params = [str(p.getName()) for p in m.getParameterTypes()]
                if any(k in name.lower() for k in ['featur', 'creat', 'node', 'avail', 'descr', 'list']):
                    ht_interesting.append((name, params, ret))
            except:
                pass

        for name, params, ret in sorted(ht_interesting, key=lambda x: x[0]):
            print(f"  {name}({', '.join(params)}) -> {ret}")

        # Try to create features
        test_features_ht = [
            "Temperature", "HeatFlux", "ConvectiveHeatFlux", "Radiation",
            "ThermalInsulation", "BoundaryHeatSource", "Outflow",
            "ThinLayer", "ContactResistance", "InitialValues",
        ]
        for ft in test_features_ht:
            try:
                feat = ht.feature().create(f"f_{ft[:3]}", ft)
                print(f"  [OK] {ft}")
            except Exception as e:
                print(f"  [X] {ft}")

    except Exception as e:
        print(f"  ERROR: {e}")

    # ===== 4. 测试 interface 的 feature().create 返回值 =====
    print("\n" + "=" * 60)
    print("DIAG 4: Inspecting an Inlet feature's set/get methods")
    print("=" * 60)

    # 看 set 方法
    inlet_1 = spf_phys.feature().create("inl2", "Inlet")

    # 尝试各种 set/get
    attempts = [
        ("set('BoundaryConditionType', 'FullyDevelopedFlow')",
         lambda: inlet_1.set("BoundaryConditionType", "FullyDevelopedFlow")),
        ("set('FlowDirection', 'NormalFlow')",
         lambda: inlet_1.set("FlowDirection", "NormalFlow")),
    ]
    for desc, fn in attempts:
        try:
            fn()
            print(f"  [OK] {desc}")
        except Exception as e:
            print(f"  [X] {desc}: {str(e)[:100]}")

    # Let's try to check what the model document object can tell us
    print("\n" + "=" * 60)
    print("DIAG 5: Feature descriptor inspection")
    print("=" * 60)

    # Try to get feature descriptors
    try:
        descriptors = inlet_1.getDescriptors()
        print(f"  getDescriptors() returned: {descriptors}")
        if descriptors:
            print(f"  type: {type(descriptors)}")
    except Exception as e:
        print(f"  getDescriptors() failed: {str(e)[:100]}")

    # Try getType()
    try:
        ftype = inlet_1.getType()
        print(f"  getType() = {ftype}")
    except Exception as e:
        print(f"  getType() failed: {str(e)[:100]}")

    # Try getPropertyNames()
    for prop_name in ["userSelection", "expr", "lengthUnit", "ParameterNames", "Parameters"]:
        try:
            val = inlet_1.getProperty(prop_name)
            print(f"  getProperty('{prop_name}') = {val}")
        except Exception as e:
            print(f"  getProperty('{prop_name}') failed: {str(e)[:80]}")

    # Check if feature has string array property
    for prop_name in ["ParameterNames", "Parameters", "userSelection"]:
        try:
            arr = inlet_1.getStringArrayProperty(prop_name)
            print(f"  getStringArrayProperty('{prop_name}') = {arr}")
            if arr and hasattr(arr, 'toArray'):
                vals = arr.toArray()
                print(f"    toArray: {[str(v) for v in vals]}")
        except Exception as e:
            print(f"  getStringArrayProperty('{prop_name}') failed: {str(e)[:80]}")

    # Try parameter enumeration via a different method
    # Iterate over common parameter names
    common_inlet_params = [
        "T", "T0", "Tin", "u0", "v0", "w0", "U0", "Uin", "Vavg",
        "velocity", "p0", "pin", "Pressure", "P0",
        "BoundaryConditionType", "FlowDirection", "FlowRate",
        "u_avg", "size", "L", "D", "R", "volume",
        "Type", "ConditionType", "Selection",
    ]

    print("\n  Probing common parameter names on Inlet:")
    for p in common_inlet_params:
        try:
            val = str(inlet_1.getString(p))
            print(f"    {p} = {val}")
        except:
            pass

finally:
    client.clear()
    print("\nDone.")
