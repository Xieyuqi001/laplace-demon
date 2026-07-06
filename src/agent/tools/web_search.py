"""
工具：网络搜索
===============
当知识库里没有相关信息时，大脑可以用这个工具去网上找。

注意：这个工具需要集成实际的搜索 API（如 Bing Search API、SerpAPI 等）。
当前实现为占位符——它提示你需要接入什么服务。
"""

from ..tool_base import tool


@tool(
    name="search_web",
    description="搜索互联网获取信息。当你需要查找 COMSOL 案例库之外的资料（如特定物理公式、材料参数）时使用。",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索关键词，英文搜索效果更好。如 'COMSOL laser heat source Beer-Lambert skin'"
            },
            "max_results": {
                "type": "integer",
                "description": "返回结果数量",
                "default": 5
            }
        },
        "required": ["query"]
    }
)
def search_web(query: str, max_results: int = 5) -> list[dict]:
    """
    搜索网络。

    当前未接入真实搜索 API，返回提示信息。
    你可以接入以下服务之一：
      - Bing Web Search API (azure.microsoft.com)
      - SerpAPI (serpapi.com)
      - 内置 WebSearch tool（在 Claude Code 环境中可用）
    """
    return [
        {
            "title": f"（占位）'{query}' 的搜索结果",
            "snippet": "需要接入网络搜索 API 才能获取真实结果。支持：Bing Search API / SerpAPI / Google Custom Search。",
            "url": ""
        }
    ]
