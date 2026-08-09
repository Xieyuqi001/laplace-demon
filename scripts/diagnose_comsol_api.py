"""
COMSOL 接口诊断脚本
目标: 找出正确的物理接口 Java 名称 + 参数读取方法
"""

import os
import sys
os.environ["COMSOL_ROOT"] = r"D:\COMSOL 6.3\COMSOL63\Multiphysics"

from mph import start
client = start()
model = client.create("diagnostic")

try:
    # 创建组件和几何
    model.java.component().create("comp1", True)
    model.java.component("comp1").geom().create("geom1", 3)
    geom = model.java.component("comp1").geom("geom1")
    blk = geom.feature().create("blk1", "Block")
    blk.set("size", "10[mm] 10[mm] 10[mm]")
    geom.run()

    comp = model.java.component("comp1")

    # ===== 诊断 1: 获取 physics() 返回对象的类型和方法 =====
    print("=" * 60)
    print("DIAG 1: PhysicsInterfaceCollection methods")
    print("=" * 60)
    physics_collection = comp.physics()
    try:
        # 尝试获取可用接口
        available = physics_collection.available()
        print(f"  .available() = {available}")
    except Exception as e:
        print(f"  .available() failed: {e}")

    try:
        names = physics_collection.names()
        print(f"  .names() = {names}")
        if hasattr(names, 'toArray'):
            names_arr = names.toArray()
            print(f"  .names().toArray() = {names_arr}")
    except Exception as e:
        print(f"  .names() failed: {e}")

    # 反射获取公开方法
    print("\n  PhysicsCollection methods with 'available'/'list'/'get'/'name':")
    try:
        cls = physics_collection.getClass()
        all_methods = cls.getMethods()
        for m in all_methods:
            name = m.getName()
            if any(k in name.lower() for k in ['avail', 'list', 'name', 'get', 'creat', 'supported']):
                if 'param' not in name.lower() and 'class' not in name.lower():
                    print(f"    {name}()")
    except Exception as e:
        print(f"  Reflection failed: {e}")

    # ===== 诊断 2: 试探更多接口名称 =====
    print("\n" + "=" * 60)
    print("DIAG 2: Trying different physics interface names")
    print("=" * 60)

    # 各种可能的命名方式
    try_names = [
        # 传热
        "HeatTransfer", "HeatTransferInSolids", "ht", "heattransferinsolids",
        "Heat Transfer in Solids", "HeatTransferInSolids(ht)",
        # 生物传热
        "BioheatTransfer", "BioheatTransfer(bioheat)", "bioheat",
        # 电磁
        "ElectricCurrents", "ec", "electriccurrents",
        "MagneticFields", "magneticfields", "acdc",
        # 流体
        "TurbulentFlow", "turbulentflow", "spf",
        # 试试模块前缀
        "ht/HeatTransferInSolids", "HT/HeatTransferInSolids",
    ]

    for iface_name in try_names:
        try:
            comp.physics().create(f"test_{iface_name}", iface_name, "geom1")
            print(f"  [OK] '{iface_name}' - created successfully")
            # 删除再试下一个
            comp.physics(f"test_{iface_name}").remove()
        except Exception as e:
            err = str(e)[:80].replace('\n', ' ')
            print(f"  [X] '{iface_name}' - {err}")

    # ===== 诊断 3: 创建已知成功的接口，尝试读取参数 =====
    print("\n" + "=" * 60)
    print("DIAG 3: Parameter reading methods on features")
    print("=" * 60)

    # 用 LaminarFlow 的 Inlet 来测试
    comp.physics().create("spf_test", "LaminarFlow", "geom1")
    spf = comp.physics("spf_test")
    inlet = spf.feature().create("inlet_test", "Inlet")

    print("\n  Feature object type:", type(inlet))
    print("  Feature class:", inlet.getClass().getName())

    # 尝试各种参数读取方法
    approaches = [
        ("getParamNames()", lambda f: f.getParamNames()),
        ("getParameters()", lambda f: f.getParameters()),
        ("getParameterNames()", lambda f: f.getParameterNames()),
        ("getPropertyNames()", lambda f: f.getPropertyNames()),
        ("getStringProperty('param', 'T')", lambda f: f.getStringProperty("param", "T")),
        ("getStringProperty('Parameters', 'names')", lambda f: f.getStringProperty("Parameters", "names")),
        ("getStringArrayProperty('Parameters')", lambda f: f.getStringArrayProperty("Parameters")),
        ("settings()", lambda f: f.settings()),
        ("getProperties()", lambda f: f.getProperties()),
    ]

    for name, func in approaches:
        try:
            result = func(inlet)
            print(f"\n  [{name}] = {result}")
            if result and hasattr(result, 'toArray'):
                arr = result.toArray()
                print(f"    toArray: {arr}")
        except Exception as e:
            print(f"\n  [{name}] = ERROR: {str(e)[:100]}")

    # 反射查看 Inlet feature 的所有方法
    print("\n  Feature methods containing 'param'/'prop'/'set'/'get':")
    try:
        feat_cls = inlet.getClass()
        methods = feat_cls.getMethods()
        for m in methods:
            name = m.getName()
            if any(k in name.lower() for k in ['param', 'prop', 'set', 'get']):
                if name.lower() not in ['getclass', 'hashcode', 'notify', 'wait']:
                    params = [str(p) for p in m.getParameterTypes()]
                    print(f"    {name}({', '.join(params)})")
    except Exception as e:
        print(f"    Reflection failed: {e}")

finally:
    client.clear()
    print("\nDone.")
