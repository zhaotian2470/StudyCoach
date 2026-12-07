import hmac
import os

from langgraph_sdk import Auth

from tools.tools_env import load_env


load_env()
api_key = os.getenv("GRAPH_API_KEY", "").strip()
if not api_key:
    raise RuntimeError("GRAPH_API_KEY 未配置")

auth = Auth()


@auth.authenticate
async def authenticate(authorization: str | None) -> Auth.types.MinimalUserDict:
    scheme, separator, credential = (authorization or "").partition(" ")
    if (
        scheme.lower() != "bearer"
        or not separator
        or not hmac.compare_digest(credential, api_key)
    ):
        raise Auth.exceptions.HTTPException(status_code=401, detail="Unauthorized")
    return {"identity": "api-client"}
