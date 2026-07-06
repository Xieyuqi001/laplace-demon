# 深度阅读补充：dielectric_probe 皮肤建模段落

## 原始文本

T0 = 34[degC] = 307.15K    "Initial skin temperature"  (参数表)

"Since the input power from the waveguide port is low, 1 mW, the temperature change is
within 0.06 K even after 10 minutes of millimeter wave exposure. ... The damaged tissue
ratio is visualized in Figure 5. It shows that the effect of the low-power millimeter wave
is negligible."

"The effect of millimeter wave radiation on a human body will be investigated using the
Bioheat Transfer physics interface."
Domain Selection: Domains 3 and 4 only (skin domains)
Thermal Damage 1 > Arrhenius kinetics
Initial Values: T = T0 (= 34°C)

"The electromagnetic material properties of skin and tumor at 35 GHz are approximated
to show the feasibility of the S-parameter method."

## LLM 深度阅读 — 隐含假设补充

### 隐含假设 1：T0=34°C 而非 37°C
【原文说】T0=34°C，标注为 "Initial skin temperature"
【作者隐含的假设】皮肤表面暴露于室温环境（~25°C），因热辐射和对流散热，
表皮温度低于核心体温 37°C。该值适用于裸露的、无强迫对流的皮肤表面。
在 COMSOL 多层皮肤模型中，只有表皮/真皮暴露于空气中的部分应该用 34°C，
而深层组织仍应使用 37°C——但这个模型把整个皮肤域（Domain 3-4）统一设为 34°C，
因为整个域只有 0.7mm 厚，是一个薄层近似。
【为什么会失效】如果建模的是 (a) 浸入水中的皮肤、(b) 贴附热源的皮肤、
(c) 处于 37°C 恒温箱中的皮肤，34°C 的初始条件就不再合理。
该值也从反面说明：深层组织（如肿瘤消融）必须用 37°C。
【证据链关联】tumor_ablation 案例中 T0=37°C，两个案例的条件差异
精确说明了"34°C 适用于皮肤暴露表面，37°C 适用于内部组织"这一规则。

### 隐含假设 2：为什么添加 Bioheat Transfer（当 ΔT<0.06K 时）
【原文说】"The effect of millimeter wave radiation on a human body will be investigated
using the Bioheat Transfer physics interface."
【作者隐含的假设】添加 Bioheat Transfer 的主要原因不是预测温度（因为温升可忽略），
而是满足医疗器械安全评估的规范性要求——任何涉及人体电磁暴露的仿真，
都应包含热安全分析作为标准流程。
即使预期结果"无损伤"，也需要用 Arrhenius 积分给出定量证明（θd≈0），
而不是停留在定性断言"ΔT很小"。
这本质上是一种"记录在案的无害性验证"（documented safety verification）。
【为什么会失效】如果应用场景是治疗性加热（如 tumor_ablation 的 22V 电热消融），
就不能仅做单向耦合——材料属性随温度大幅变化，必须全耦合或至少迭代耦合。
且治疗性场景不需要"证明无害性"这一层验证逻辑。
【横向对比】dielectric_probe → 安全验证 → ΔT<0.06K → 单向耦合 OK；
tumor_ablation → 治疗加热 → ΔT~60°C → 需要更复杂的耦合策略。

### 隐含假设 3：皮肤域唯一的外边界条件（默认 thermal insulation）
【原文说】在 Bioheat Transfer 设置中，只指定了域选择（Domain 3-4）和初始条件，
没有添加任何热边界条件。
【作者隐含的假设】皮肤域的外边界默认使用热绝缘（n·∇T=0）。
为什么可以这样？因为 (a) 温升极小（<0.06K），皮肤表面的自然对流散热
相对于电磁加热量级不可比；(b) 模型关注的是"最坏情况"温升，绝缘假设
给出的是保守估计（实际温升会更小）。
【为什么会失效】如果 (a) 温升显著（>5°C），皮肤表面与环境的对流就不能忽略；
(b) 加热时间极长（小时级），即使小功率也需考虑散热平衡；
(c) 模型需要精确温度绝对值而非保守估计。

### 隐含假设 4：为什么肿瘤病例 = 最坏情况
【原文说】"the temperature variation is less than the case with the tumor
because the resistive loss should be lower due to the smaller imaginary part
of the permittivity of the healthy skin"
【作者隐含的推理链】肿瘤含水量高
→ εr''（复介电常数虚部）更大
→ 等效电导率 σeff = ωε0εr'' 更高
→ 介电损耗 Q = σ|E|²/2 更大
→ 吸收更多电磁能量 → 温升更高
这条链解释了 S-parameter 检测的物理基础（含水量→介电常数→反射系数），
同时解释了为什么热分析只需做肿瘤病例（它是上界）。
【为什么会失效】如果肿瘤与健康组织的不只是含水量差异，还有血流灌注率差异
（肿瘤血管结构异常，灌注率可高可低），则单纯基于介电损耗的"肿瘤=最热"假设
就不一定成立——灌注散热可能抵消介电损耗差异。

### 隐含假设 5：案例文档本身的质量局限
【原文说】"The electromagnetic material properties of skin and tumor at 35 GHz
are approximated to show the feasibility of the S-parameter method."
【作者隐含的意思】这篇文档是 tutorial（教学案例），不是 research paper。
它的目的是演示方法可行性，不保证数值精度。
所以从该案例提取的"数值参数"（εr, σ, k 等）不应直接用于工程设计，
应从文献中重新获取准确值。
【对知识库的含义】从该案例提取的"参数数值"置信度 ≠ "方法逻辑"置信度。
方法逻辑（如何用 S11 区分组织类型）是 robust 的知识，
参数值（具体 εr 值）是 approximate 的。
