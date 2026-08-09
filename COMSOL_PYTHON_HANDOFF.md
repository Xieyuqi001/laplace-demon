# COMSOL 6.3 Python Livelink 完整配置手册（Agent 接手文档）

> 创建日期：2026-07-16
> 目的：记录从零搭建 Python 控制 COMSOL 6.3 的全部细节，供其他 Agent/工作区接手使用。

---

## 一、环境总览

| 项目 | 值 |
|---|---|
| **COMSOL 版本** | 6.3（开发版 build 290） |
| **COMSOL 安装路径** | `D:\COMSOL 6.3\COMSOL63\Multiphysics\` |
| **Python 解释器** | `D:\Python3.9\Python39\python.exe`（**必须用 3.9，不能用 3.12**） |
| **pip 包** | `mph==1.2.4`, `JPype1==1.7.1`（安装在 Python 3.9 的 site-packages 下） |
| **模型输出目录** | `D:\pycharm\L2Comsol\mph\`（**所有 .mph 文件统一存这里**） |
| **脚本工作目录** | `D:\pycharm\html_skill\`（临时脚本放这里，正式脚本应放 L2Comsol 下） |

---

## 二、为什么用 Python 3.9 而不是 3.12

系统上存在多个 Python：

| 路径 | 版本 | 能否用于 mph |
|---|---|---|
| `D:\python3.12\python.exe` | 3.12.7 | **不能** — JPype1 没有预编译 wheel，源码编译需要 CMake + nmake + C/C++ 编译器，环境缺失 |
| `D:\Python3.9\Python39\python.exe` | 3.9.x | **能** — JPype1 有 `cp39-cp39-win_amd64.whl` 预编译包 |
| `C:\Users\XYyydsQ\AppData\Local\Programs\Python\Python37\python.exe` | 3.7 | 未测试，理论上也可行但版本偏旧 |

**结论：所有 COMSOL 相关脚本统一用 `D:\Python3.9\Python39\python.exe` 运行。**

---

## 三、安装步骤（如果需要在新机器上复现）

### 3.1 安装 JPype1

```bash
"D:\Python3.9\Python39\python.exe" -m pip install JPype1==1.7.1 --only-binary=:all:
```

> 注意：必须加 `--only-binary=:all:` 强制下载预编译 wheel，否则会尝试源码编译并失败。
>
> 包名是 `JPype1`（大写），但 import 时用的是 `import jpype`（小写）。这是已知的不一致。

### 3.2 安装 mph

```bash
"D:\Python3.9\Python39\python.exe" -m pip install mph==1.2.4
```

> mph 1.2.4 的依赖声明里写的是 `jpype1`，但实际 import 用的是 `import jpype`。如果遇到 `ModuleNotFoundError: No module named 'jpype1'` 错误，说明安装的是新版 JPype1（模块名改了），降级到 1.5.1 或在代码中加 shim：
> ```python
> import jpype
> import sys; sys.modules['jpype1'] = jpype
> ```

### 3.3 验证安装

```bash
"D:\Python3.9\Python39\python.exe" -c "import mph; print('mph', mph.__version__); import jpype; print('jpype', jpype.__version__)"
```

预期输出：
```
mph 1.2.4
jpype 1.7.1
```

---

## 四、连接方式（两种模式）

### 模式 A：独立后台服务器（默认，已验证可用）

Python 自动启动 `comsolmphserver.exe` 作为后台进程，**不依赖 GUI**。适合批量跑参数、自动化流水线。

```python
import os
os.environ["COMSOL_ROOT"] = r"D:\COMSOL 6.3\COMSOL63\Multiphysics"
from mph import start
client = start()          # 自动启动 comsolmphserver
model = client.create("my_model")
# ... 构建操作 ...
model.java.save(r"D:\pycharm\L2Comsol\mph\output.mph")
client.clear()
```

特点：
- 返回 `Client(stand-alone)`
- 不需要手动启动任何东西
- GUI 里看不到实时操作
- 构建完成后保存 .mph 文件，再在 GUI 中打开查看

### 模式 B：连接外部 Server（已验证可用，含 GUI 导入功能）

先手动启动 `comsolmphserver.exe`，Python 通过 `Client(port=2036)` 连接。**GUI 可以连接到同一 Server 并导入模型查看，但非实时同步——需要手动重新导入才能看到更新。**

#### ⚠️ 重要：必须用 Client() 而不是 start()

```python
# ❌ 错误方式 — Windows 上 start() 会忽略 port 参数，始终走独立模式
from mph import start
client = start(port=2036)        # 返回 Client(stand-alone)，没有连上外部 Server！

# ✅ 正确方式 — 直接用 Client 类
from mph import Client
client = Client(port=2036, host='localhost')   # 返回 Client(port=2036, host='localhost')
# client.standalone == False    ← 确认是服务器连接模式
```

**原因**：`mph.start()` 内部对 Windows 硬编码了 `session = 'stand-alone'`（见 session.py 第 94 行），即使传了 `port` 参数也会被忽略。只有直接实例化 `Client(port=2036)` 才能走服务器连接路径。

#### 步骤 1：启动 COMSOL MPH Server

在 cmd 中执行：
```cmd
"D:\COMSOL 6.3\COMSOL63\Multiphysics\bin\win64\comsolmphserver.exe"
```

首次运行需输入认证信息：
- **Username**: `laptop-4p7tmqsd\xyyydsq`（即 `whoami` 输出，格式为 `计算机名\用户名`）
- **Password**: 直接回车（留空）
- **Confirm password**: 直接回车（留空）

> 后续再启动时如果之前勾选了"记住用户名和密码"，可能不再提示输入。

成功后显示：
```
COMSOL Multiphysics server 6.3 (开发版本：290) 开始在端口 2036 上监听
使用控制台命令 'close' 以退出程序
```

> **注意**：
> - 用户名必须是完整格式 `hostname\username`，不能只填 username，否则会陷入密码循环。
> - **Server 进程会在 COMSOL GUI 关闭时一起退出**（除非用 `multi=on` 启动）。如果发现端口 2036 无监听，大概率是 GUI 关闭带走了 Server。
> - cmd 窗口不能关，关了 Server 就停。

#### 步骤 2：Python 连接（使用 Client 类）

```python
import os
os.environ["COMSOL_ROOT"] = r"D:\COMSOL 6.3\COMSOL63\Multiphysics"
from mph import Client

client = Client(port=2036, host='localhost')
print(client.standalone)     # False → 确认是服务器模式
print(client.port)           # 2036

model = client.create("my_model")
# ... 构建操作 ...
model.java.save(r"D:\pycharm\L2Comsol\mph\output.mph")
```

#### 步骤 3：GUI 连接到同一 Server 并导入模型

在 COMSOL GUI 中：

**第一步 — 连接 Server：**
- 菜单：**File > 连接到 COMSOL Multiphysics Server...**
- 服务器：`localhost`
- 端口：`默认`（即 2036）
- 用户名：`laptop-4p7tmqsd\xyyydsq`
- 密码：留空
- 勾选"记住用户名和密码"

连接成功后，GUI 底部状态栏显示：`localhost : 2036    客户端: xxx MB    服务器: xxx MB | xxx MB`

**第二步 — 从 Server 导入 Python 创建的模型：**
- 菜单：**File > 从服务器导入 App...**
- 选择 Python 创建的模型名称（如 `gui_test`、`live_demo3` 等）
- 点击确定，模型出现在 Model Builder 树中

> **⚠️ 不是实时同步！** Python 在 Server 上修改/创建模型后，GUI 需要手动重新执行"从服务器导入"才能看到最新状态。这是 COMSOL Server 架构的限制，不是 bug。

#### Server 模式 vs 独立模式对比

| 特性 | 模式 A（独立） | 模式 B（Server） |
|---|---|---|
| 启动方式 | `mph.start()` | 先启 server + `Client(port=2036)` |
| 返回值 | `Client(stand-alone)` | `Client(port=2036)` |
| 需要 GUI | 不需要 | 可选 |
| GUI 能否看到操作 | 不能（存盘后打开 .mph） | 能（通过"从服务器导入"） |
| 实时性 | 无 | 非实时，需手动刷新 |
| 适用场景 | 批量自动化、后台跑参 | 调试、教学、多人协作 |
| Server 生命周期 | Python 管理 | 手动管理（cmd 窗口） |

---

## 五、关键环境变量

### 必须设置（每次运行脚本前）

```python
os.environ["COMSOL_ROOT"] = r"D:\COMSOL 6.3\COMSOL63\Multiphysics"
```

**原因**：COMSOL 安装在 D 盘非标准路径，Windows 注册表中无 COMSOL63 记录，mph 库无法自动定位 COMSOL 安装目录。不设置此变量会导致 `start()` 找不到 comsolmphserver.exe。

### 其他可能需要的变量（暂未用到）

| 变量 | 用途 | 当前状态 |
|---|---|---|
| `COMSOL_LICENSE_FILE` | License 文件路径 | 未设置，COMSOL 自身能找到 license |
| `JAVA_HOME` | Java 运行时 | 未设置，COMSOL 自带 JRE 11.0.24+8 |
| `PATH` 添加 COMSOL bin | 命令行直接调用 comsol | 未设置，通过绝对路径调用 |

---

## 六、API 使用规范（踩坑记录）

### 6.1 mph 高级 API vs 底层 Java API

`mph` 库只封装了少量高级操作（create/load/save/clear），大部分功能需要调用底层 Java API：

```python
# mph 封装的（直接可用）
client = start()
model = client.create("name")
model = client.load("path.mph")
client.models()
client.clear()

# 需要通过 model.java.xxx() 调用的（底层 Java API）
model.java.component().create("comp1", True)           # 创建组件
model.java.component("comp1").geom().create("g1", 3)   # 创建几何
model.java.study().create("std1")                       # 创建研究
model.java.sol().create("sol1")                         # 创建求解器
model.java.save(r"path.mph")                            # 保存
```

### 6.2 已验证可用的 API 调用

| 操作 | 代码 | 状态 |
|---|---|---|
| 创建 3D 组件 | `model.java.component().create("comp1", True)` | 通过 |
| 创建 3D 几何 | `model.java.component("comp1").geom().create("geom1", 3)` | 通过 |
| 创建长方体 | `geom.feature().create("blk1", "Block"); blk1.set("size", "10 10 10")` | 通过 |
| 运行几何构建 | `geom.run()` | 通过 |
| 添加固体力学 | `model.java.component("comp1").physics().create("solid", "SolidMechanics", "geom1")` | 通过 |
| 添加固定约束 | `solid.feature().create("fix1", "Fixed")` | 通过 |
| 划分网格 | `mesh.create("mesh1"); mesh.autoMeshSize(4); mesh.run()` | 通过 |
| 创建稳态研究 | `study.create("std1"); study.feature().create("stat", "Stationary")` | 通过 |
| 配置求解器 | `sol.create("sol1"); sol.study("std1"); sol.attach("std1")` | 通过 |
| 执行求解 | `sol.runAll()` | 通过 |
| 保存模型 | `model.java.save(r"D:\pycharm\L2Comsol\mph\xxx.mph")` | 通过 |

### 6.3 已知失败/需修正的 API 调用

| 操作 | 错误代码 | 原因 | 修正方式 |
|---|---|---|---|
| `blk1.set("size", ["10","mm","10","mm","10","mm"])` | `Internal error in geometry` | 参数格式错误 | 改为字符串 `"10 10 10"` 或 `"10[mm] 10[mm] 10[mm]"` |
| `material().create("mat1", "built-in")` | `该场景中不能创建内置材料` | API 路径错误 | 使用 `material().create("mat1", "Common")` 或跳过材料设置 |
| `mph.start(console=False)` | `TypeError: unexpected keyword argument` | mph 1.2.4 无此参数 | 去掉 console 参数，直接 `mph.start()` |
| `mph.start(port=2036)` | 返回 `Client(stand-alone)` | Windows 上 start() 忽略 port 参数 | 改用 `Client(port=2036, host='localhost')` |
| `model.java.version()` | 返回 `None` | 此 API 在独立模式下不可靠 | 不依赖此方法获取版本 |
| Python 3.12 下 `pip install mph` | JPype1 编译失败 | 缺少 CMake/nmake/C 编译器 | 改用 Python 3.9 |
| 后台运行脚本输出为空 | Bash 工具缓冲输出 | Windows Python 默认缓冲 stdout | 用 `-u` 标志或 `print(..., flush=True)` |
| Server 端口 2036 连接被拒 | comsolmphserver 未运行或已退出 | GUI 关闭时会带停 Server 进程 | 重新在 cmd 启动 server，保持 cmd 不关 |

### 6.4 单位注意事项

COMSOL 默认使用 SI 单位制（米 m）。设置几何尺寸时：

```python
# 方式 1：不带单位 → 默认米（m）
blk1.set("size", "10 10 10")        # 结果：10m x 10m x 10m 的立方体

# 方式 2：带单位 → 明确指定毫米（mm）
blk1.set("size", "10[mm] 10[mm] 10[mm]")  # 结果：10mm 立方体
```

**建议始终带单位**，避免意外。

---

## 七、文件位置约定

| 类型 | 路径 | 说明 |
|---|---|---|
| **模型输出 (.mph)** | `D:\pycharm\L2Comsol\mph\` | 所有 COMSOL 模型文件统一存放 |
| **正式脚本** | `D:\pycharm\L2Comsol\` | 应放在 L2Comsol 项目目录下 |
| **临时/测试脚本** | `D:\pycharm\html_skill\` | 当前工作区，调试用 |
| **COMSOL 安装** | `D:\COMSOL 6.3\COMSOL63\Multiphysics\` | 只读，不要修改 |
| **COMSOL 安装包** | `D:\COMSOL 6.3\COMSOL6.3 2\Setup\setup.exe` | 备份安装介质 |
| **COMSOL 压缩包** | `D:\COMSOL.zip` (~10.9 GB) | 完整安装包备份 |

---

## 八、当前项目进度

### 已完成（2026-07-16）

**环境搭建：**
- [x] 确认 COMSOL 6.3 安装位置和结构（`D:\COMSOL 6.3\COMSOL63\Multiphysics\`）
- [x] 确认 `comsolmphserver.exe` 存在（Livelink 服务器端已有）
- [x] 确认 Python 3.9 是唯一可用版本（3.12 因 JPype 编译失败不可用）
- [x] 安装 `JPype1==1.7.1` 到 Python 3.9（预编译 wheel）
- [x] 安装 `mph==1.2.4` 到 Python 3.9

**独立模式验证：**
- [x] `mph.start()` 独立模式连接成功，返回 `Client(stand-alone)`
- [x] `client.create()` / `client.models()` / `client.clear()` 正常工作
- [x] 完整建模流程验证通过：几何(立方体) → 物理场(固体力学) → 网格 → 研究(稳态) → 求解 → 保存
- [x] 生成的 `.mph` 文件可在 COMSOL GUI 中正常打开查看
- [x] 示例模型 `live_demo.mph` 生成并验证

**Server 模式验证：**
- [x] `comsolmphserver.exe` 手动启动成功，端口 2036 监听正常
- [x] 认证方式确认：用户名格式 `laptop-4p7tmqsd\xyyydsq`，密码留空
- [x] **关键发现**：`mph.start(port=2036)` 在 Windows 上无效，必须用 `Client(port=2036, host='localhost')`
- [x] `Client(port=2036)` 连接成功，`standalone=False`，`port=2036` — 真正的服务器连接模式
- [x] COMSOL GUI 通过 File > Connect to Server 成功连上同一 Server（状态栏显示 localhost:2036）
- [x] GUI 通过 File > "从服务器导入 App..." 成功导入 Python 创建的模型（如 gui_test）
- [x] Server 模式完整建模流程验证通过（创建/构建/求解均在 Server 上执行成功）
- [x] 输出目录 `D:\pycharm\L2Comsol\mph\` 创建完成

**结论性发现：**
- [x] **GUI 不能实时同步显示 Python 操作**——需手动"从服务器导入"才能看到更新。这是 COMSOL Server 架构限制。
- [x] **Server 进程生命周期**：随 COMSOL GUI 关闭而退出；cmd 窗口关闭也会终止 Server
- [x] **推荐工作流**：独立模式（Python 自动管理）用于批量任务；Server 模式用于调试/教学时手动导入查看

### 待探索

- [ ] 参数扫描批量运行脚本
- [ ] 后处理数据提取（截面、点、体数据导出到 CSV/Numpy）
- [ ] COMSOL 结果与用户已有的 Python 可视化脚本（matplotlib）对接
- [ ] 针对实际课题模型（二维材料/皮肤管理方向）的仿真脚本
- [ ] 每步自动截图/导出图像的可视化方案

### 已有示例文件

| 文件 | 路径 | 用途 |
|---|---|---|
| test_comsol.py | `D:\pycharm\html_skill\test_comsol.py` | 基础连接测试（独立模式） |
| comsol_demo.py | `D:\pycharm\html_skill\comsol_demo.py` | 从零建模型示例（独立模式） |
| comsol_live.py | `D:\pycharm\html_skill\comsol_live.py` | Server 模式演示（保持连接版） |
| test_connect.py | `D:\pycharm\html_skill\test_connect.py` | 最小化 Server 连接测试 |
| live_demo.mph | `D:\pycharm\L2Comsol\mph\live_demo.mph` | 独立模式输出模型（已验证） |
| live_demo2.mph | `D:\pycharm\L2Comsol\mph\live_demo2.mph` | Server 模式输出模型 |
| live_demo3.mph | `D:\pycharm\L2Comsol\mph\live_demo3.mph` | Server 持久连接模式输出 |

---

## 九、用户背景（供 Agent 参考）

- **用户**：谢淯琪（XYyydsQ），清华大学深圳国际研究生院丘陵课题组，材料专业研究生
- **研究方向**：二维材料用于皮肤管理
- **编程能力**：熟练 Python，已有 SEM/XRD/FTIR/UV-Vis 可视化脚本
- **COMSOL 使用场景**：待定（可能是传热/力学/多物理场耦合，与二维材料皮肤管理相关）
- **协作偏好**：先发散再收敛；诚实评估；追问可证伪性；中文讨论
- **详细档案**：见 `C:\Users\XYyydsQ\.claude\CLAUDE.md`

---

## 十、快速上手模板（复制即用）

### 模板 A：独立模式（推荐，最简单）

```python
"""
COMSOL 6.3 Python 控制模板 — 独立模式
运行方式: D:\Python3.9\Python39\python.exe -u this_script.py
（-u 关键：禁用输出缓冲，否则 print 不实时显示）
"""
import os
os.environ["COMSOL_ROOT"] = r"D:\COMSOL 6.3\COMSOL63\Multiphysics"

from mph import start
client = start()  # 自动启动后台 comsolmphserver

model = client.create("my_model")
# 或加载已有模型: model = client.load(r"D:\pycharm\L2Comsol\mph\xxx.mph")

# 几何
model.java.component().create("comp1", True)
model.java.component("comp1").geom().create("geom1", 3)
geom = model.java.component("comp1").geom("geom1")
block = geom.feature().create("blk1", "Block")
block.set("size", "10[mm] 10[mm] 10[mm]")  # 始终带单位!
geom.run()

# 物理场
solid = model.java.component("comp1").physics().create("solid", "SolidMechanics", "geom1")

# 网格
mesh = model.java.component("comp1").mesh().create("mesh1")
mesh.autoMeshSize(4)  # 1=极粗 ... 5=细
mesh.run()

# 求解
model.java.study().create("std1")
model.java.study("std1").feature().create("stat", "Stationary")
model.java.sol().create("sol1")
model.java.sol("sol1").study("std1")
model.java.sol("sol1").attach("std1")
model.java.sol("sol1").runAll()

# 保存
output_path = r"D:\pycharm\L2Comsol\mph\my_model.mph"
model.java.save(output_path)
print(f"模型已保存: {output_path}", flush=True)

client.clear()
```

### 模板 B：Server 模式（可从 GUI 导入查看）

```python
"""
COMSOL 6.3 Python 控制模板 — Server 连接模式
前提: 已在 cmd 中启动 comsolmphserver.exe（端口 2036）
运行: D:\Python3.9\Python39\python.exe -u this_script.py
GUI 查看: COMSOL → File → 从服务器导入 App... → 选择模型名
"""
import os
os.environ["COMSOL_ROOT"] = r"D:\COMSOL 6.3\COMSOL63\Multiphysics"

from mph import Client          # 注意：用 Client 不是 start！
client = Client(port=2036, host='localhost')
print(f"连接模式: {'服务器' if not client.standalone else '独立'}", flush=True)

model = client.create("server_model")
print(f"模型已创建: {client.names()}", flush=True)

# ... 同模板 A 的建模代码 ...

model.java.save(r"D:\pycharm\L2Comsol\mph\server_model.mph")
print("完成! 请在 GUI 中 File > 从服务器导入 App... 查看", flush=True)
```

---

## 十一、故障排查速查表

| 症状 | 可能原因 | 解决方案 |
|---|---|---|
| `ModuleNotFoundError: No module named 'mph'` | 未安装或用了错误的 Python | 用 `D:\Python3.9\Python39\python.exe` 运行 |
| `ModuleNotFoundError: No module named 'jpype1'` | JPype1 版本问题 | `pip install JPype1==1.5.1` 或加 sys.modules shim |
| `JPype1` 编译失败（wheel build error） | 用了 Python 3.12 | 改用 Python 3.9 |
| `start()` 找不到 COMSOL | 未设置 COMSOL_ROOT | 加 `os.environ["COMSOL_ROOT"] = r"D:\..."` |
| `TypeError: unexpected keyword argument` | API 版本不匹配 | 检查 mph 版本，去掉不支持的参数 |
| `Internal error in geometry` | 几何参数格式错误 | size 用 `"10 10 10"` 字符串而非 list |
| 端口 2036 连接失败（目标计算机积极拒绝） | comsolmphserver 未运行或已退出 | 在 cmd 重新启动 server；检查是否 GUI 关闭带停了 Server |
| 密码循环提示 | 用户名格式不对 | 用 `whoami` 输出完整格式：`hostname\username` |
| 模型单位异常大（m 而非 mm） | set("size") 未带单位 | 改为 `"10[mm] 10[mm] 10[mm]"` |
| `mph.start(port=2036)` 返回 stand-alone | Windows 上 start() 忽略 port | **改用 `Client(port=2036, host='localhost')`** |
| 后台运行脚本输出为空/不显示 | stdout 被缓冲 | 加 `-u` 标志运行：`python -u script.py`，或 `print(..., flush=True)` |
| GUI 连上 Server 但看不到模型 | Server 上模型未导入到 GUI | File > "从服务器导入 App..." 选择模型名 |
| GUI 导入后看不到 Python 新建的模型 | 非实时同步 | 重新执行"从服务器导入"即可看到最新状态 |
| comsolmphserver 启动后立刻退出 | 端口被占用或 license 问题 | 检查 2036 端口是否被旧进程占用：`netstat -ano \| grep 2036` |
