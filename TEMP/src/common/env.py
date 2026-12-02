""".env 읽기. anthropic 이 없는 컴퓨터(컴퓨터2 의 신호 수신기)에서도 쓰도록 따로 둔다."""

import os
from pathlib import Path

from common.paths import ENV_FILE


def load_env(path: Path = ENV_FILE) -> None:
    """.env 의 KEY=값 을 환경변수로 올린다. 이미 있는 환경변수는 덮지 않는다."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
