import os
from threading import Lock

from dotenv import load_dotenv


_env_loaded = False
_env_lock = Lock()


def load_env() -> None:
    """首次调用时加载 .env，支持并发调用"""
    global _env_loaded

    with _env_lock:
        if _env_loaded:
            return
        load_dotenv()
        _env_loaded = True


def query_env_value_positive_int(name: str) -> int:
    """读取并校验正整数环境变量：需要提前加载env"""
    try:
        value = int(os.environ[name])
    except (KeyError, ValueError) as error:
        raise ValueError(f"{name} 必须在环境变量或 .env 中设置为正整数") from error
    if value <= 0:
        raise ValueError(f"{name} 必须是正整数")
    return value
