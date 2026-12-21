import json

import httpx


class ModelError(Exception):
    def __init__(
        self,
        status: int,
        message: str,
        *,
        code: str | None = None,
        type: str | None = None,
        headers: httpx.Headers | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.type = type
        self.headers = headers if headers is not None else httpx.Headers()


def to_model_error(response: httpx.Response) -> ModelError:
    body = response.text
    detail = body.strip()[:300] or response.reason_phrase
    code: str | None = None
    error_type: str | None = None
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        data = None
    error = data.get("error") if isinstance(data, dict) else None
    if isinstance(error, str):
        detail = error
    elif isinstance(error, dict):
        if error.get("message"):
            detail = error["message"]
        if error.get("code") is not None:
            code = str(error["code"])
        error_type = error.get("type")
    return ModelError(
        response.status_code,
        f"模型调用失败（{response.status_code}）：{detail}",
        code=code,
        type=error_type,
        headers=response.headers,
    )


class NetworkError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.name = "NetworkError"
