"""模拟用户完整使用 MVP Agent（真实 API）+ 后台输出监督。

覆盖场景：
  1. 知识库有覆盖（芯片散热）— 正常路径
  2. 知识库无覆盖（石墨烯叠层）— LLM 推理路径
  3. 边界场景（微波治疗）— 频域路径
  4. 模糊描述（极少信息）— 容错路径

每个场景模拟用户交互：描述 → 看建议 → 修改几项 → 问为什么 → 确认。
输出写入 scripts/mvp_user_sim.log，供复盘。

用法: python -X utf8 scripts/simulate_mvp_user.py
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.agent.brain import Brain
from src.agent.guidance import load_cases
from src.agent.mvp.pipeline import (run_pipeline, apply_modification,
                                    parse_modification, build_bc_schema)
from src.agent.mvp_main import format_suggestion
from src.command_engine_b import validate_schema_complete

LOG_PATH = os.path.join(os.path.dirname(__file__), "mvp_user_sim.log")
_log = open(LOG_PATH, "w", encoding="utf-8")


def log(msg=""):
    print(msg)
    _log.write(str(msg) + "\n")
    _log.flush()


def simulate_scenario(name, query, modifications=None, expect_study=None):
    log(f"\n{'='*70}")
    log(f"场景: {name}")
    log(f"用户描述: {query}")
    log(f"{'='*70}")

    brain = Brain(dry_run=False)
    cases = load_cases()
    result = run_pipeline(query, brain, cases=cases, verbose=True)
    log()
    log("──── 建议展示 ────")
    log(format_suggestion(result.suggestion))
    log()
    log("──── 交付检查 ────")
    log(f"意图: {json.dumps(result.intent.to_dict(), ensure_ascii=False)}")
    matched = [c.get('case_id','?') if isinstance(c,dict) else c.case_id for c in result.cases]
    log(f"匹配案例: {matched}")
    log(f"warning 数: {len(result.warnings)}  error 数: {len(result.errors)}")
    for w in result.warnings:
        log(f"  WARN: {w[:130]}")

    # 校验 study_type 是否符合预期
    if expect_study and result.intent.study_type != expect_study:
        log(f"  ⚠️  study_type 预期 {expect_study} 实际 {result.intent.study_type}")

    # 修改循环模拟
    for mod_text in (modifications or []):
        mod = parse_modification(mod_text)
        if not mod:
            log(f"  [用户输入不可解析] '{mod_text}'")
            continue
        target, value = mod
        log(f">>> 用户: {mod_text}")
        apply_modification(result, target, value, verbose=True)

    log(f">>> 用户: 确认")
    errs = validate_schema_complete(result.bc_schema)
    log(f"确认后 B 引擎 errors: {len(errs)}")
    for e in errs[:4]:
        log(f"  ERR: {e[:130]}")

    # 为什么
    log(f">>> 用户: 为什么 h 是 10")
    from src.agent.mvp_main import explain_fields
    explain_ctx = {"suggestion": result.suggestion}
    # 复用 explain 逻辑（不打印到 stdout，直接查）
    if result.suggestion and result.suggestion.layers:
        for layer_key in ("boundary",):
            layer = result.suggestion.layers.get(layer_key, {})
            for k, v in layer.items():
                if isinstance(v, dict) and "value" in v and ("h" in k or "h" in str(v.get("label",""))):
                    log(f"  [为什么] {layer_key}.{k} = {v.get('value')}")
                    log(f"    来源: {v.get('source')} / case: {v.get('source_case')} / conf: {v.get('confidence')}")
                    log(f"    依据: {v.get('evidence')}")
    return result


def main():
    scenarios = [
        ("芯片散热（知识库覆盖）",
         "5瓦芯片贴在铝散热器上，风扇强制对流冷却，想知道芯片最高温度会不会超过85度",
         ["风速改成0.8m/s", "环境温度改成30度"],
         "stationary"),
        ("石墨烯叠层（知识库无覆盖）",
         "石墨烯作为电极传热介质，硅片基底+聚合物芯层+石墨烯传热层+薄金属电极，电极处热源，查看垂直方向导热效率，热量从顶部传到底部的时间",
         ["石墨烯厚度改成0.1mm", "热源功率改成3W"],
         "time_dependent"),
        ("微波治疗（频域路径）",
         "2.45GHz 微波照射人体组织，想看温度升高多少，组织里有个同轴天线",
         [],
         "frequency_transient"),
        ("模糊描述（极少信息）",
         "帮我看看芯片散热怎么做",
         [],
         None),
    ]

    results = []
    for name, query, mods, expect in scenarios:
        r = simulate_scenario(name, query, mods, expect)
        results.append((name, r))
        log("\n" + "-" * 70)

    log(f"\n{'#'*70}")
    log("复盘摘要")
    log(f"{'#'*70}")
    for name, r in results:
        log(f"\n[{name}]")
        log(f"  意图: {r.intent.study_type} / {r.intent.physics_domain} / {r.intent.sub_domain or '—'}")
        log(f"  missing_info: {len(r.suggestion.missing_info)} 项 → {r.suggestion.missing_info}")
        log(f"  warnings: {len(r.warnings)}")
        log(f"  B 引擎 errors: {len(validate_schema_complete(r.bc_schema))}")
    log(f"\n日志已写入: {LOG_PATH}")

    _log.close()


if __name__ == "__main__":
    main()
