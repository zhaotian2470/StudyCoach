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
