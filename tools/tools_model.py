import os
from langchain_openai import ChatOpenAI
from pydantic import SecretStr
from .tools_env import load_env


def create_chat_model() -> ChatOpenAI:
    """创建聊天模型"""

    load_env()
    model = os.getenv("LLM_MODEL", "").strip()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip()

    if not model:
        raise ValueError("LLM_MODEL 不能为空")
    if not api_key:
        raise ValueError("LLM_API_KEY 不能为空")
    if not base_url:
        raise ValueError("LLM_BASE_URL 不能为空")

    print(f"create_chat_model model: {model}")
    print(f"create_chat_model base_url: {base_url}")

    return ChatOpenAI(
        model=model,
        api_key=SecretStr(api_key),
        base_url=base_url,
    )
