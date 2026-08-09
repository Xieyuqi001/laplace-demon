#	原则	含义
1	Agent 做判断，不是做调查	用户说出模糊场景，Agent 应能匹配案例库+物理理解后自主做出分支选择，而不是追问"你要对流换热系数多少？"
2	透明区分：推理 vs 默认	用户能看到：哪些值是 Agent 从案例推断的、哪些是 COMSOL 默认值。用户可审阅、质疑、修改
3	输出完整可执行的方案	BC Schema 实例必须完整到 Command Engine B 能直接翻译成 Python 脚本，不必再问任何问题


BC Schema 的实质性改进
核心变化：每个参数字段增加 source 标注，且反映 COMSOL 特征树的嵌套结构。

之前的 Schema（太浅了）

condition_type: "heat_flux"
parameters:
  q0: {value: 5000, unit: "W/m^2"}
# 不知道是对流还是热通量，不知道 h 为什么没填
改进后的 Schema（树形+来源标注）

physics_interfaces:
  - name: "ht"
    comsol_interface: "HeatTransfer"
    
    boundary_conditions:
      - condition_type: "temperature_boundary"
        comsol_feature: "TemperatureBoundary"
        selections: ["top_face"]       # 应用边界
        
        parameters:
          T0:
            value: "45[degC]"         # 这里的 value 是 COMSOL 表达式
            source: "agent_inferred"  # √ Agent 推断
            evidence: "用户说发热贴45°C，与皮肤接触面近似设为此温度"
            confidence: "high"
            
      - condition_type: "heat_flux"
        comsol_feature: "HeatFluxBoundary"
        selections: ["bottom_face"]
        
        # 第一层分支模式选择
        mode: "convective"            # Agent 自动选了对流模式
        mode_source: "default"        # 因为该场景热源在顶面，底面自然对流
        
        # 分支内参数
        convective:
          h:
            value: "10[W/(m^2*K)]"
            source: "agent_inferred"  # 从案例库类比推断
            evidence: "案例 tumor_ablation_001 中暴露皮肤自然对流 h=10"
          T_ext:
            value: "25[degC]"
            source: "agent_inferred"
            
        # 该分支下未涉及的参数保持默认
        # 用户看到"此处的 HeatFluxType=Convective 由 Agent 选定，h 值来自案例推断"
source 的三类取值

source: "user_specified"   → 用户在对话中明确说了
source: "agent_inferred"   → Agent 从案例库+物理判断推出来的
source: "default"          → Agent 认为不重要/无依据，留用 COMSOL 默认值
用户拿到的最终报告中：


HeatFluxBoundary (底面):
  ├── HeatFluxType: ConvectiveHeatFlux     [Agent 推断: 底面非热源面，与空气接触]
  │     └── (如果不是用户想要的，可以改成 GeneralInwardHeatFlux)
  ├── h:  10 W/(m²·K)                       [Agent 推断: 案例 tumor_ablation_001]
  │     └── (用户可换为自定义值)
  ├── Text: 25 °C                           [默认: 室温]
  └── 其余 72 个参数: 保持 COMSOL 默认值     [默认]