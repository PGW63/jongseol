"""ZMQ 포트와 주소. 포트를 바꿀 때는 여기만 고친다."""

HOST = "127.0.0.1"

ROBOT_PORT = 6000  # client PUSH -> 로봇(C) PULL: 지시문, stop        (C 가 bind)
FEATURE_PORT = 6001  # VLA 서버(A) PUB -> client SUB: 피처            (A 가 bind)
SIGNAL_PORT = 6002  # client PUSH -> 신호 수신측 PULL: 0 / 1 (임시)   (수신측이 bind)
TTS_PORT = 6010  # STT DEALER <-> TTS ROUTER                        (TTS 가 bind)


def addr(port: int | str, host: str = HOST) -> str:
    return f"tcp://{host}:{port}"


ROBOT_ADDR, FEATURE_ADDR, SIGNAL_ADDR, TTS_ADDR = map(addr, (ROBOT_PORT, FEATURE_PORT, SIGNAL_PORT, TTS_PORT))
