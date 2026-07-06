"""
配置 — 放 LLM API 的连接信息
============================
支持的 API: DeepSeek, Qwen, OpenAI, 或其他 OpenAI 兼容接口。
"""

# ─── 默认配置（用户可修改） ──────────────────────────────

LLM_CONFIG = {
    # 选用的模型。DeepSeek 国内直连快，推荐。
    "model": "deepseek-chat",
    # API 地址。DeepSeek: https://api.deepseek.com/v1
    # 通义千问: https://dashscope.aliyuncs.com/compatible-mode/v1
    # OpenAI:  https://api.openai.com/v1
    "base_url": "https://api.deepseek.com/v1",
    # API Key。建议从环境变量读取，不要写死在代码里
    "api_key": "",  # 已移除硬编码，请从环境变量读取
    # 生成参数
    "temperature": 0.3,   # 低温度 = 更确定性的回答
    "max_tokens": 4096,
}

# ─── 工具 — 从环境变量读取 API Key ──────────────────────

import os

def get_api_key():
    """优先读取环境变量，其次 fallback 到配置文件。"""
    key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    print("⚠️ 未设置 API Key。请执行: export DEEPSEEK_API_KEY='sk-...'")
    print("   或直接在 config.py 中填入 LLM_CONFIG['api_key']")
    return LLM_CONFIG.get("api_key", "")
