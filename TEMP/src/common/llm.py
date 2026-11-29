"""Claude Haiku 에 물어 JSON 을 받는 공통 코드 (client.py, STT.py)."""

import json
import os
from pathlib import Path

import anthropic

from common.paths import ENV_FILE

MODEL = "claude-haiku-5-5"
# 생각(thinking) 토큰도 여기에 포함되므로 넉넉하게 둔다
MAX_TOKENS = 8000


class LLMError(RuntimeError):
    pass


def load_env(path: Path = ENV_FILE) -> None:
    """.env 의 KEY=값 을 환경변수로 올린다. 이미 있는 환경변수는 덮지 않는다."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def ask_json(api: anthropic.Anthropic, system: str, prompt: str, schema: dict, effort: str = "medium") -> dict:
    try:
        response = api.messages.create(
            model=MODEL, max_tokens=MAX_TOKENS, system=system, messages=[{"role": "user", "content": prompt}],
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}})
    except anthropic.AuthenticationError as e:
        raise LLMError("API 키가 올바르지 않습니다. ANTHROPIC_API_KEY 를 확인하세요.") from e
    except anthropic.PermissionDeniedError as e:
        raise LLMError(f"이 API 키로는 {MODEL} 을 쓸 수 없습니다: {e.message}") from e
    except anthropic.NotFoundError as e:
        raise LLMError(f"모델을 찾을 수 없습니다: {MODEL}") from e
    except anthropic.RateLimitError as e:
        raise LLMError("요청 한도를 넘었습니다. 잠시 뒤 다시 시도하세요.") from e
    except anthropic.APIStatusError as e:
        raise LLMError(f"API 오류 {e.status_code}: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise LLMError("API 서버에 연결하지 못했습니다. 네트워크를 확인하세요.") from e
    if response.stop_reason != "end_turn":
        raise LLMError(f"응답이 정상적으로 끝나지 않았습니다 (stop_reason: {response.stop_reason}).")
    # 앞에 thinking 블록이 올 수 있으므로 text 블록을 찾는다
    text = next((b.text for b in response.content if b.type == "text"), None)
    try:
        return json.loads(text)
    except (TypeError, json.JSONDecodeError) as e:
        raise LLMError(f"응답이 JSON 이 아닙니다: {text!r}") from e
