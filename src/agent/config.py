"""
配置 — 放 LLM API 的连接信息
============================
支持的 API: DeepSeek, Qwen, OpenAI, 或其他 OpenAI 兼容接口。

API Key 读取优先级（从高到低）：
  1. 环境变量  DEEPSEEK_API_KEY / OPENAI_API_KEY / DASHSCOPE_API_KEY
  2. .env 文件（复制 .env.example 为 .env 后填入）
  3. 本文件的 LLM_CONFIG["api_key"]（备选，硬编码不推荐）
"""

import os
from pathlib import Path

# ─── 默认配置（用户可修改） ──────────────────────────────

LLM_CONFIG = {
    # 选用的模型。DeepSeek 国内直连快，推荐。
    "model": os.environ.get("LLM_MODEL", "deepseek-chat"),
    # API 地址。DeepSeek: https://api.deepseek.com/v1
    # 通义千问: https://dashscope.aliyuncs.com/compatible-mode/v1
    # OpenAI:  https://api.openai.com/v1
    "base_url": os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1"),
    # API Key。建议从环境变量 / .env 读取，不要写死在代码里
    "api_key": "",  # 已移除硬编码，请从环境变量读取
    # 生成参数
    "temperature": 0.3,   # 低温度 = 更确定性的回答
    # 4096 会截断大型建模方案输出（MVP 整合决策、分层方案等），放宽到 16384
    "max_tokens": 16384,
}


# ─── 读取 .env 文件（纯标准库实现，无第三方依赖）────────

def _load_dotenv() -> None:
    """
    读取项目根目录下的 .env 文件，将其中的 KEY=VALUE 注入 os.environ。
    仅当变量未在环境变量中设置时才覆盖，避免优先级颠倒。
    """
    env_path = Path(__file__).resolve().parent.parent.parent / ".env"
    if not env_path.exists():
        return
    try:
        with open(env_path, "r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
    except (IOError, OSError):
        pass


# 模块加载时即读取 .env
_load_dotenv()


def get_api_key() -> str:
    """按优先级读取 API Key：环境变量 > .env > 配置文件。"""
    key = (
        os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("DASHSCOPE_API_KEY")
    )
    if key:
        return key
    if LLM_CONFIG.get("api_key"):
        return LLM_CONFIG["api_key"]
    return ""


def has_api_key() -> bool:
    """检查是否已配置可用 API Key。"""
    return bool(get_api_key())
