import hmac
import os

from langgraph_sdk import Auth

from utils.env import load_env


load_env()
api_keys = [key.strip() for key in os.getenv("GRAPH_API_KEY", "").split(",")]
api_keys = [key for key in api_keys if key]
if not api_keys:
    raise RuntimeError("GRAPH_API_KEY 未配置")

auth = Auth()


@auth.authenticate
async def authenticate(authorization: str | None) -> Auth.types.MinimalUserDict:
    scheme, separator, credential = (authorization or "").partition(" ")
    if (
        scheme.lower() != "bearer"
        or not separator
        or not any(hmac.compare_digest(credential, key) for key in api_keys)
    ):
        raise Auth.exceptions.HTTPException(status_code=401, detail="Unauthorized")
    return {"identity": "api-client"}
