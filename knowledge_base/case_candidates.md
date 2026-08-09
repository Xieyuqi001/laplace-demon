# COMSOL 案例候选清单

> 筛选自 COMSOL Application Library，用于 COMSOL BC Agent 训练
>
> 筛选日期：2026-07-17
> 总计 20 例，覆盖热传递、结构力学、流体动力学、电磁场四个物理域
> 多物理场耦合案例：16 例（>= 8 要求）
> 电子器件方向优先

---

## 训练/测试集划分

| 集合 | 案例编号 | 数量 |
|------|----------|------|
| **训练集** | 1, 2, 4, 5, 6, 7, 8, 11, 12, 13, 16, 17, 18, 20 | **14** |
| **测试集** | 3, 9, 10, 14, 15, 19 | **6** |

**划分原则：**
- 每域至少 1 例在测试集（传热→3, 结构→9/10, 流体→14/15, 电磁→19）
- 训练集覆盖更广 BC 类型，测试集侧重未组合的耦合方式和复杂场景
- 多物理场耦合 16 例中训练集 11 例 + 测试集 5 例，比例一致

---

## 热传递域（5 例）

### 1. Electronic Chip Cooling 【训练集】
- **Application Library 路径**: `Heat_Transfer_Module/Tutorials,_Forced_and_Natural_Convection/chip_cooling`
- **物理场**: Heat Transfer in Solids and Fluids (Conjugate Heat Transfer)
- **耦合**: 全耦合（固体传热 + 流体对流 + 辐射可选）
- **模块需求**: Heat Transfer Module
- **PDF 可用**: 是
  - https://doc.comsol.com/5.6/doc/com.comsol.help.models.heat.chip_cooling/models.heat.chip_cooling.pdf
  - https://cn.comsol.com/model/download/1376001/models.heat.chip_cooling.pdf
- **场景简述**: 铝散热器冷却 5W 电子芯片，对比三种热接触条件（理想/空气间隙/导热脂）和辐射效应
- **推荐理由**: 最经典的电子散热入门案例，覆盖共轭传热、热接触、辐射三种核心建模技术，适合 BC Agent 的 heat_transfer 基础训练

### 2. Convection Cooling of Circuit Boards — 3D Forced Convection 【训练集】
- **Application Library 路径**: `Heat_Transfer_Module/Power_Electronics_and_Electronic_Cooling/circuit_board_forced_3d`
- **物理场**: Conjugate Heat Transfer（Heat Transfer + Laminar Flow）
- **耦合**: 全耦合（流-热）
- **模块需求**: Heat Transfer Module + CFD Module（或 COMSOL Multiphysics 内置）
- **PDF 可用**: 是
  - https://doc.comsol.com/6.0/doc/com.comsol.help.models.heat.circuit_board_forced_3d/models.heat.circuit_board_forced_3d.pdf
- **场景简述**: 3D 强制对流冷却 PCB 板上的多个 IC 芯片，使用弱可压缩 Navier-Stokes 方程
- **推荐理由**: 直接针对 PCB 板级散热场景，包含多热源、芯片排布效应，与用户电子器件方向高度匹配

### 3. Convection Cooling of Circuit Boards — 2D Natural Convection 【测试集】
- **Application Library 路径**: `Heat_Transfer_Module/Power_Electronics_and_Electronic_Cooling/circuit_board_nat_2d`
- **物理场**: Conjugate Heat Transfer（Heat Transfer + Laminar Flow）
- **耦合**: 全耦合（流-热）
- **模块需求**: Heat Transfer Module
- **PDF 可用**: 是
  - https://doc.comsol.com/5.4/doc/com.comsol.help.models.heat.circuit_board_nat_2d/models.heat.circuit_board_nat_2d.pdf
- **场景简述**: 2D 自然对流冷却 PCB 板，无风扇条件，空气自然循环散热
- **推荐理由**: 自然对流是电子设备无风扇设计的常见场景，与 3D 强制对流案例形成对比，覆盖不同对流机制

### 4. Microchannel Heat Sink 【训练集】
- **Application Library 路径**: `Heat_Transfer_Module/Power_Electronics_and_Electronic_Cooling/microchannel_heat_sink`
- **物理场**: Conjugate Heat Transfer + Nonisothermal Flow
- **耦合**: 全耦合（流-热）
- **模块需求**: Heat Transfer Module
- **PDF 可用**: 是
  - https://doc.comsol.com/6.1/doc/com.comsol.help.models.heat.microchannel_heat_sink/models.heat.microchannel_heat_sink.pdf
  - https://www.comsol.com/model/download/35679/microchannel_heatsink_sbs.pdf
- **场景简述**: 铝制微通道散热器冷却陶瓷热源（5 W/cm^3），包含热接触电阻（Cooper-Mikic-Yovanovich 关联式）
- **推荐理由**: 微通道散热是先进电子封装的关键技术，包含非等温流动和热接触建模，训练价值高

### 5. Thermal Contact — Electronic Package Heat Sink 【训练集】
- **Application Library 路径**: `Heat_Transfer_Module/Thermal_Contact_and_Friction/thermal_contact_electronic_package_heat_sink`
- **物理场**: Heat Transfer in Solids + Thermal Contact
- **耦合**: 单向/无（热接触为域内边界条件）
- **模块需求**: Heat Transfer Module
- **PDF 可用**: 是
  - http://cn.comsol.com/model/download/1213041/models.heat.thermal_contact_electronic_package_heat_sink.pdf
- **场景简述**: 圆柱形铝散热器与电子封装的接触热阻研究，8.5 m/s 强制风冷，参数扫描接触压力、表面粗糙度
- **推荐理由**: 专注于热接触电阻建模，这是芯片封装仿真中的关键难点，参数化扫描能力有利于 BC Agent 的参数化训练

---

## 结构力学域（5 例）

### 6. Bracket — Thermal Stress（Thermal Expansion of a Bracket）【训练集】
- **Application Library 路径**: `Structural_Mechanics_Module/Tutorials/bracket_thermal`
- **物理场**: Heat Transfer in Solids + Solid Mechanics（Thermal Stress, Solid）
- **耦合**: 单向耦合（热->结构）
- **模块需求**: Structural Mechanics Module
- **PDF 可用**: 是
  - https://www.comsol.com/model/download/1255021/models.sme.bracket_thermal.pdf
  - https://www.comsol.com/model/download/1106141/models.sme.bracket_thermal.pdf
- **场景简述**: 钢制支架和螺栓装配体的热应力分析，热流 10 kW/m^2，计算热膨胀引起的 von Mises 应力
- **推荐理由**: 经典的热-结构耦合入门案例，三种建模方式（预定义耦合/手动添加/子节点），适合教授热应力建模的不同路径

### 7. Thermal Actuator — Joule Heating and Thermal Expansion（MEMS）【训练集】
- **Application Library 路径**: `MEMS_Module/Actuators/thermal_actuator_tem` 或 `Structural_Mechanics_Module/Thermal-Structure_Interaction/thermal_actuator_tem_parameterized`
- **物理场**: Electric Currents + Heat Transfer in Solids + Solid Mechanics（Joule Heating + Thermal Expansion）
- **耦合**: 全耦合（电-热-结构三场耦合）
- **模块需求**: MEMS Module 或 Structural Mechanics Module + AC/DC Module
- **PDF 可用**: 是
  - https://cds.comsol.com/model/download/1072341/models.mems.thermal_actuator_tem.pdf
  - https://cn.comsol.com/model/download/1378471/models.sme.thermal_actuator_tem_parameterized.pdf
- **场景简述**: 双热臂多晶硅热执行器，5V 电压驱动焦耳热使热臂膨胀弯曲，产生位移
- **推荐理由**: 典型的三场强耦合 MEMS 器件，包含温度依赖电导率，是 BC Agent 训练多物理场耦合推理的极佳案例

### 8. Electrostatically Actuated Cantilever 【训练集】
- **Application Library 路径**: `MEMS_Module/Actuators/electrostatically_actuated_cantilever`
- **物理场**: Electrostatics + Solid Mechanics + Moving Mesh (ALE)
- **耦合**: 全耦合（静电力-结构变形，含动网格）
- **模块需求**: MEMS Module
- **PDF 可用**: 是
  - https://cds.comsol.com/model/download/177331/models.mems.electrostatically_actuated_cantilever.pdf
- **场景简述**: 静电驱动的悬臂梁，电压差引起静电吸引力使梁弯曲，计算 pull-in 电压
- **推荐理由**: MEMS 静电驱动的基础案例，涉及强耦合和动网格（ALE），对 BC Agent 的 electromechanics 耦合建模能力训练至关重要

### 9. Permanent Magnet Motor 2D — Magnetic-Structure Interaction 【测试集】
- **Application Library 路径**: `ACDC_Module/Devices_,_Motors_and_Generators/pm_motor_2d_structure_interaction`
- **物理场**: Rotating Machinery, Magnetic + Multibody Dynamics + Moving Mesh
- **耦合**: 全耦合（电磁力-结构变形）
- **模块需求**: AC/DC Module + Multibody Dynamics Module
- **PDF 可用**: 是
  - https://www.comsol.com/model/download/1170861/models.acdc.pm_motor_2d_structure_interaction.pdf
- **场景简述**: 10 极 12 槽永磁电机，700 rpm 旋转，计算磁通密度和结构位移
- **推荐理由**: 电磁-结构耦合的工程级案例，涉及旋转机械和瞬态分析，覆盖多体动力学与电磁场耦合

### 10. Piezoelectric MEMS Speaker 【测试集】
- **Application Library 路径**: `Acoustics_Module/Electroacoustic_Transducers/piezo_mems_speaker` 或 `MEMS_Module/Actuators/piezo_mems_speaker`
- **物理场**: Piezoelectric Effect + Solid Mechanics + Electrostatics + Acoustics
- **耦合**: 全耦合（压电-结构-声学）
- **模块需求**: MEMS Module 或 Acoustics Module
- **PDF 可用**: 是（可通过 COMSOL Application Gallery 获取）
- **场景简述**: 四个三角形 PZT 压电膜驱动的 MEMS 扬声器，计算频域声压响应
- **推荐理由**: 多物理场强耦合案例（压电+结构+声学），代表 MEMS 器件仿真的高级场景，拓展 BC Agent 的耦合建模能力

---

## 流体动力学域（5 例）

### 11. Heat Sink（Conjugate Heat Transfer）【训练集】
- **Application Library 路径**: `CFD_Module/Nonisothermal_Flow/heat_sink` 或 `Heat_Transfer_Module/Tutorials,_Forced_and_Natural_Convection/heat_sink`
- **物理场**: Laminar Flow + Heat Transfer in Solids and Fluids
- **耦合**: 全耦合（流-热）
- **模块需求**: CFD Module 或 Heat Transfer Module
- **PDF 可用**: 是
  - https://doc.comsol.com/5.3/doc/com.comsol.help.models.heat.heat_sink/models.heat.heat_sink.pdf
  - https://cds.comsol.com/model/download/227311/models.heat.heat_sink.pdf
- **场景简述**: 散热器-电子封装共轭传热模型，空气 5 cm/s 入口速度，芯片总功率 1W，计算散热器基座最高温度约 380 K
- **推荐理由**: 典型的共轭传热案例，涵盖层流、传导、对流的全耦合，散热器基础建模的标准教学案例

### 12. Backstep（Laminar Flow）【训练集】
- **Application Library 路径**: `CFD_Module/Single-Phase_Flow/backstep`
- **物理场**: Laminar Flow (Incompressible Navier-Stokes)
- **耦合**: 无（单物理场）
- **模块需求**: CFD Module
- **PDF 可用**: 是
  - https://www.comsol.com/model/download/1051181/models.cfd.backstep.pdf
  - https://cds.comsol.com/model/download/172213/IntroductionToCFDModule.pdf
- **场景简述**: 经典后向台阶层流，模拟管道-方腔过渡处的回流区，计算速度分布
- **推荐理由**: 流体动力学的基础教学案例，验证层流分离和回流的基本物理，适合 BC Agent 流体物理场的入门训练

### 13. Fluid-Structure Interaction（MEMS Microchannel）【训练集】
- **Application Library 路径**: `MEMS_Module/Fluid-Structure_Interaction/fluid_structure_interaction`
- **物理场**: Laminar Flow + Solid Mechanics (Linear Elastic) + Moving Mesh (ALE)
- **耦合**: 全耦合（流-固）
- **模块需求**: MEMS Module 或 CFD Module + Structural Mechanics Module
- **PDF 可用**: 是
  - https://doc.comsol.com/6.0/doc/com.comsol.help.models.mems.fluid_structure_interaction/models.mems.fluid_structure_interaction.pdf
  - https://cds.comsol.com/model/download/155743/models.mems.fluid_structure_interaction.pdf
- **场景简述**: 100 um 高的微流道中柔性障碍物（5 um 宽）在流体作用下的变形，使用 ALE 动网格
- **推荐理由**: FSI 基础案例，涉及 ALE 动网格与双向耦合，对 BC Agent 训练流固耦合问题非常关键

### 14. Two-Phase Flow with Fluid-Structure Interaction 【测试集】
- **Application Library 路径**: `CFD_Module/Fluid-Structure_Interaction/twophase_flow_fsi`
- **物理场**: Two-Phase Flow (Phase Field) + Fluid-Shell Interaction + Moving Mesh
- **耦合**: 全耦合（两相流-结构）
- **模块需求**: CFD Module
- **PDF 可用**: 是
  - https://doc.comsol.com/6.0/doc/com.comsol.help.models.cfd.twophase_flow_fsi/models.cfd.twophase_flow_fsi.pdf
- **场景简述**: 3D 尼龙障碍物在水-气两相流通道中的 FSI 问题，使用相场法
- **推荐理由**: 高级流体耦合案例，涉及两相流与结构耦合，拓展 BC Agent 对多相流 FSI 的处理能力

### 15. Disk-Stack Heat Sink（Board-Level Thermal Analysis）【测试集】
- **Application Library 路径**: `Heat_Transfer_Module/Thermal_Contact_and_Friction/disk_stack_heat_sink`
- **物理场**: Heat Transfer in Solids + Thin Shell Conduction + Convective Cooling
- **耦合**: 部分耦合（热传导 + 薄壳导热 + 对流边界）
- **模块需求**: Heat Transfer Module
- **PDF 可用**: 是
  - https://doc.comsol.com/5.6/doc/com.comsol.help.models.heat.disk_stack_heat_sink/models.heat.disk_stack_heat_sink.pdf
  - https://www.comsol.de/model/download/1374941/models.heat.disk_stack_heat_sink.pdf
- **场景简述**: 板级热分析，中央芯片 20W + 多个小芯片，使用薄壳导热接口减少网格量
- **推荐理由**: 涉及薄壳导热、热接触、多 IC 布局等板级建模技术，技巧性强，适合训练 BC Agent 的工程简化建模思维

---

## 电磁场域（5 例）

### 16. Busbar Assembly — Electrical Heating（Joule Heating）【训练集】
- **Application Library 路径**: `COMSOL_Multiphysics/Multiphysics/busbar_assembly` 或 LiveLink CAD 版本
- **物理场**: Electric Currents + Heat Transfer in Solids（Joule Heating）
- **耦合**: 全耦合（电-热）
- **模块需求**: COMSOL Multiphysics 基础（或 AC/DC Module）
- **PDF 可用**: 是
  - https://doc.comsol.com/6.1/doc/com.comsol.help.models.mph.busbar_assembly/models.mph.busbar_assembly.pdf
- **场景简述**: 铜制汇流排通 DC 电流产生焦耳热，参数扫描宽度和长度以控制温升低于 30 K
- **推荐理由**: 焦耳热最标准的入门案例，含参数化扫描和设计优化，对 BC Agent 的电-热耦合训练非常基础且重要

### 17. Induction Heating of a Steel Billet 【训练集】
- **Application Library 路径**: `ACDC_Module/Electromagnetic_Heating/inductive_heating`（另有 Application 版本）
- **物理场**: Magnetic Fields + Heat Transfer in Solids（Induction Heating）
- **耦合**: 全耦合（电磁感应-热）
- **模块需求**: AC/DC Module + Heat Transfer Module
- **PDF 可用**: 是
  - https://cds.comsol.com/model/download/154233/models.acdc.inductive_heating.pdf
  - https://cds.comsol.com/model/download/34221/inductive_heating_sbs.pdf
  - https://www.comsol.de/model/download/1320051/applications.billet_induction_heating.pdf
- **场景简述**: 铜圆柱体在感应线圈中的涡流加热，温度从 293 K 升至 346 K（2 kA 线圈电流）
- **推荐理由**: 感应加热是典型的电磁-热耦合问题，涉及涡流、趋肤效应和温度依赖材料属性，与电子器件感应加热场景相关

### 18. Planar PCB Coil 【训练集】
- **Application Library 路径**: `ACDC_Module/Layered_Shell/planar_pcb_coil`
- **物理场**: Electric Currents in Shells + Magnetic Fields
- **耦合**: 全耦合（壳内电流 + 磁场）
- **模块需求**: AC/DC Module
- **PDF 可用**: 是
  - https://doc.comsol.com/5.5/doc/com.comsol.help.models.acdc.planar_pcb_coil/models.acdc.planar_pcb_coil.pdf
- **场景简述**: 计算 PCB 平面线圈的电阻（21.5 mOhm）和电感（0.06 uH），使用壳层传导接口
- **推荐理由**: PCB 线圈是无线充电/NFC 等电子产品的常见组件，使用壳层建模提高效率，与用户 PCB 方向直接相关

### 19. Helmholtz Coil 【测试集】
- **Application Library 路径**: `ACDC_Module/Inductive_Devices_and_Coils/helmholtz_coil`
- **物理场**: Magnetic Fields（mf）+ Magnetic Fields, Currents Only（mfco）
- **耦合**: 无（单物理场，两种方法对比）
- **模块需求**: AC/DC Module
- **PDF 可用**: 是
  - https://doc.comsol.com/5.5/doc/com.comsol.help.models.acdc.helmholtz_coil/models.acdc.helmholtz_coil.pdf
  - https://www.comsol.jp/model/download/1320581/models.acdc.helmholtz_coil.pdf
- **场景简述**: 亥姆霍兹线圈的磁场均匀性分析，两线圈间距 = 半径，0.25 mA 电流，10 匝
- **推荐理由**: 经典的磁场建模案例，学习多匝线圈建模、磁场均匀性评估，适用于电子器件中的磁场分析

### 20. Parallel-Plate Capacitor（Computing Capacitance）【训练集】
- **Application Library 路径**: `ACDC_Module/Capacitive_Devices/capacitor_dc` 或 `capacitor_fringing_fields`
- **物理场**: Electrostatics
- **耦合**: 无（单物理场）
- **模块需求**: AC/DC Module
- **PDF 可用**: 是
  - https://doc.comsol.com/5.6/doc/com.comsol.help.models.acdc.capacitor_dc/models.acdc.capacitor_dc.pdf
  - https://www.comsol.com/model/download/451441/models.acdc.capacitor_fringing_fields.pdf
- **场景简述**: 平行板电容器电场和电容计算，包含边缘场效应分析，电容约 43 pF
- **推荐理由**: 静电场的核心基础案例，学习 Terminal 边界条件、电容计算和边缘场分析，是电磁场仿真的必备训练内容

---

## 补充说明

### 物理域覆盖汇总

| 物理域 | 案例编号 | 数量 |
|--------|----------|------|
| 热传递 (heat_transfer) | 1, 2, 3, 4, 5 | 5 |
| 结构力学 (structural_mechanics) | 6, 7, 8, 9, 10 | 5 |
| 流体动力学 (fluid_dynamics) | 11, 12, 13, 14, 15 | 5 |
| 电磁场 (electromagnetics) | 16, 17, 18, 19, 20 | 5 |

### 多物理场耦合汇总（16 例 >= 8 要求）

| 耦合类型 | 案例编号 | 数量 |
|----------|----------|------|
| 流-热耦合（共轭传热） | 1, 2, 3, 4, 11 | 5 |
| 热-结构耦合（热应力） | 6, 7 | 2 |
| 电-热耦合（焦耳热/感应加热） | 7, 16, 17 | 3 |
| 电-结构耦合（静电/磁驱动） | 8, 9 | 2 |
| 流-固耦合 | 13, 14 | 2 |
| 压电多物理场 | 10, 18 | 2 |

### 电子器件方向相关性

| 应用场景 | 案例编号 |
|----------|----------|
| 芯片/PCB 散热 | 1, 2, 3, 4, 5, 11, 15 |
| 热应力与结构完整性 | 6, 7 |
| 焦耳热（电阻/汇流排） | 7, 16 |
| MEMS 器件 | 7, 8, 10, 13 |
| 电磁兼容/线圈 | 9, 17, 18, 19 |
| PCB 设计 | 2, 3, 15, 18 |
| 医疗/生物传热 | 无（本批次未选入，可在扩展批次中加入肿瘤消融案例） |

### PDF 可用性说明

以上所有案例均有对应的 PDF 教程文档，来源包括：
1. COMSOL Documentation Server（doc.comsol.com）
2. COMSOL Customer Download Site（cds.comsol.com）
3. COMSOL 中文站（cn.comsol.com）

PDF 文档包含完整的 Step-by-Step 建模指导，适合用于 BC Agent 的训练数据提取。

### 扩展建议

若需扩展至更多案例，推荐以下方向：
- **声学**：SAW Gas Sensor（声表面波气体传感器）- 已涉及压电
- **化学**：COMSOL Chemical Reaction Engineering Module 中的催化反应案例
- **生物传热**：Hepatic Tumor Ablation（射频消融）- Bioheat Transfer + Electric Currents
- **光学**：RF Module 中的波导/天线案例
