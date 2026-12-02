"""ZMQ 포트와 주소. 포트를 바꿀 때는 여기만 고친다.

컴퓨터 배치 (README 의 '여러 컴퓨터에서 실행')
    컴퓨터1  메인 팔로워, C(로봇 클라이언트), STT/TTS
    서버     A(VLA 서버), B(client.py --serve)
    컴퓨터2  follower2, 신호 수신기(follower2/signal_receiver.py)

connect 하는 쪽은 상대 컴퓨터의 IP 를 알아야 한다. 환경변수나 TEMP/.env 에 적는다 (없으면 127.0.0.1, 한 컴퓨터에서 시험):
    ROBOT_HOST=컴퓨터1 IP       B 가 C(6000)에 붙을 때
    SERVER_HOST=서버 IP         B 가 A(6001)에, STT 가 B(6003)에 붙을 때
    FOLLOWER2_HOST=컴퓨터2 IP   B 가 신호 수신기(6002)에 붙을 때
bind 하는 쪽은 다른 컴퓨터에서 오는 연결을 받도록 BIND_ALL(0.0.0.0) 에 bind 한다. 인증이 없으니 같은 내부망에서만 쓴다.
"""

import os

from common.env import load_env

load_env()

HOST = "127.0.0.1"
BIND_ALL = "0.0.0.0"

ROBOT_PORT = 6000  # B PUSH -> C PULL: 지시문, stop                         (C 가 bind, 컴퓨터1)
FEATURE_PORT = 6001  # A PUB -> B SUB: 피처                                 (A 가 bind, 서버)
SIGNAL_PORT = 6002  # B PUSH -> 신호 수신기 PULL: 0 / 1 / 2                (수신기가 bind, 컴퓨터2)
PLAN_PORT = 6003  # STT DEALER <-> B ROUTER: Subtask 리스트, 받았는지 답 (B 가 bind, 서버)
TTS_PORT = 6010  # STT DEALER <-> TTS ROUTER                              (TTS 가 bind, 컴퓨터1)


def addr(port: int | str, host: str = HOST) -> str:
    return f"tcp://{host}:{port}"


def host(name: str) -> str:
    return os.environ.get(name, "").strip() or HOST


ROBOT_ADDR = addr(ROBOT_PORT, host("ROBOT_HOST"))
FEATURE_ADDR = addr(FEATURE_PORT, host("SERVER_HOST"))
SIGNAL_ADDR = addr(SIGNAL_PORT, host("FOLLOWER2_HOST"))
PLAN_ADDR = addr(PLAN_PORT, host("SERVER_HOST"))
TTS_ADDR = addr(TTS_PORT)
