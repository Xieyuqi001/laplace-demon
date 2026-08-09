"""临时演示: schema_formatter.build_bc_schema 端到端输出示例。"""
import sys
import json

sys.path.insert(0, r"d:\pycharm\L2Comsol")

from src.agent.state import SessionState
from src.agent.schema_formatter import build_bc_schema, validate_schema

state = SessionState("肝肿瘤射频消融, 探针插入后加热, 想知道组织温度分布")
state.retrieved_judgments.append({"case_id": "tumor_ablation_001", "factor": "blood_perfusion"})
state.retrieved_judgments.append({"case_id": "microwave_therapy_001", "factor": "antenna"})
state.user_choices.append({
    "factor": "blood_perfusion_parameters", "choice": "5e-4[1/s]",
    "challenged": False, "confirmed": True,
})

text = """方案如下:

```json
{
  "physics_interfaces": [
    {
      "tag": "ht",
      "comsol_interface": "HeatTransfer",
      "domain": "heat_transfer",
      "boundary_conditions": [
        {
          "feature_name": "TemperatureBoundary",
          "selections": {"names": ["tissue_exterior"], "labels": ["组织外壁"]},
          "parameters": {"T0": {"expression": "37[degC]", "numeric_value": 37, "unit": "degC", "source": "agent_inferred", "evidence": "人体核心体温", "confidence": "high"}}
        }
      ]
    }
  ],
  "global_solver_settings": {"study_type": "time_dependent"}
}
```
"""

result, warnings = build_bc_schema(text, state)
print(json.dumps(result, ensure_ascii=False, indent=2))
print("--- WARNINGS ---")
print("\n".join(warnings) if warnings else "(none)")
valid, errors = validate_schema(result)
print("VALID:", valid, errors[:2] if errors else "")
