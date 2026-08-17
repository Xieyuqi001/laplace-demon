"""
验证 agent 驱动脚本：口语化/抽象用户输入，跑真实 LLM 分层引导对话
================================================================
初始描述完全口语化（无任何专业术语），后续回答以确认/委托/模糊为主，
验证 Agent 是否：每层给案例建议方案、用户委托时案例兜底、具体值正确采纳、
最终收敛出 FinalSchema。

用法: python -X utf8 scripts/verify_colloquial_dialog.py
  输出: 完整原始日志写 scripts/verify_colloquial_run.log；对话/调试/JSON 摘要打印到 stdout。
"""
import sys, os, io, re, json, contextlib
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from unittest.mock import patch
from src.agent.main import main

_RAW_LOG = os.path.join(os.path.dirname(__file__), "verify_colloquial_run.log")

# 口语化用户输入序列（第 1 个 = 初始场景，后续 = 分层回答）
USER_INPUTS = [
    "我的芯片总是过热，加了散热器还是烫，想看看怎么改进",
    # overall（整体层）
    "对，就是太烫，反正越凉快越好",
    "嗯可以",
    # geometry（几何层）
    "行，你看着办",
    "可以",
    # physics（物理场层）
    "物理场我不懂，你帮我定吧",
    "可以，就这样",
    # material（材料层）
    "材料也按你说的吧",
    "嗯可以",
    # boundary（边界层）：模糊委托风速 + 具体值 5W → 验证案例兜底 + 具体值采纳
    "风速我不知道，你定吧。发热功率就按 5W 来",
    "可以",
    # solver（求解层）
    "求解方式你看着办，就关心最高温度",
    "确认",
    # converging（收敛确认）
    "确认，方案没问题",
]

answer_iter = iter(USER_INPUTS)

def mock_input(prompt="", *args, **kwargs):
    try:
        ans = next(answer_iter)
    except StopIteration:
        ans = "确认"  # 队列耗尽 → 保守确认（层确认/收敛都不会因此死循环）
    print(f"  [用户回复] {ans}")
    return ans

buf = io.StringIO()
with patch("builtins.input", mock_input), contextlib.redirect_stdout(buf):
    main()
log = buf.getvalue()
with open(_RAW_LOG, "w", encoding="utf-8") as fp:
    fp.write(log)

# ── 对话轮次抽取（去重：scaffold 会把同一段文字打印两次） ──
turns = []
for line in log.splitlines():
    if line.startswith("[Agent] Agent:"):
        turns.append(("agent", []))
    elif line.startswith("  [用户回复]"):
        turns.append(("user", [line.split("]", 1)[1].strip()]))
    elif turns and turns[-1][0] == "agent" and line.strip() and not line.strip().startswith("──"):
        turns[-1][1].append(line)

def body(t): return "\n".join(t[1]).strip()
cleaned = []
for t in turns:
    if t[0] == "user":
        cleaned.append(t)
    else:
        b = body(t)
        if cleaned and cleaned[-1][0] == "agent" and cleaned[-1][1] == b:
            continue  # 连续重复文本去重
        cleaned.append((t[0], b))

print("=" * 72)
print(f"完整对话记录（口语化验证）| 原始日志: {_RAW_LOG}")
print("=" * 72)
for kind, payload in cleaned:
    if kind == "user":
        print(f"\n  ▶ 用户: {payload}")
    else:
        print(f"\n  ◀ Agent: {payload}\n  {'-' * 60}")

# ── 分层引导状态机关键点 ──
print("\n" + "=" * 72)
print("调试关键点（分层引导状态机）")
print("=" * 72)
for line in log.splitlines():
    if any(m in line for m in ("[引导]", "[边聊边检索]", "[Challenge]", "[自动验证]",
                               "已确认", "进入下一层", "进入 VERIFYING", "进入确认",
                               "强制补填", "卡死逃生", "CONVERGING", "方案已汇总",
                               "JSON 已通过", "JSON 生成警告")):
        print("  " + line.strip())

# ── 最终 BC Schema JSON（完整） ──
print("\n" + "=" * 72)
print("最终 BC Schema JSON（完整）")
print("=" * 72)
i = log.find("最终 BC Schema JSON")
if i >= 0:
    j = log.find("{", i)
    dec = json.JSONDecoder()
    try:
        schema, end = dec.raw_decode(log[j:])
        print(json.dumps(schema, ensure_ascii=False, indent=2))
        # 校验合法性 + 统计来源
        try:
            from src.agent.schema_formatter import validate_schema
            ok, errs = validate_schema(schema)
            print(f"\n[校验] bc_schema 校验: {'通过' if ok else '失败'}: {errs[:5]}")
        except Exception as e:
            print(f"\n[校验] 校验异常: {e}")
        # 用户显式值落位统计
        usr = []
        for pi in schema.get("physics_interfaces", []):
            for bc in pi.get("boundary_conditions", []):
                for k, v in (bc.get("parameters", {}) or {}).items():
                    if isinstance(v, dict) and v.get("source") == "user_specified":
                        usr.append(f"{pi.get('tag')}.{bc.get('feature_name')}.{k}={v.get('expression')}")
        print(f"[来源] user_specified 参数: {usr if usr else '无'}")
    except json.JSONDecodeError as e:
        print(f"[解析失败] JSON 截断/损坏: {e}")
        print(log[i:i + 3000])
else:
    print("(未生成 FinalSchema)")
