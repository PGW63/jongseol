"""client.py(B) 의 ZMQ 소켓과 메시지 형식. A(VLA 서버), C(로봇 클라이언트), 시험 서버도 같은 형식을 쓴다.

    ROBOT_PORT    PUSH -> PULL  B -> C   C 가 bind   JSON     {"type": "instruction" | "stop", "text": ...}
    FEATURE_PORT  PUB  -> SUB   A -> B   A 가 bind   msgpack  {"id", "instruction", "feat"} (메시지 1개에 전부)
    SIGNAL_PORT   PUSH -> PULL  B -> 신호 수신측      JSON     {"signal": 0 | 1}   (수신측과 포트가 미정이라 임시 값)
    (번호는 src/common/ports.py)

stop 의 text 는 멈춘 이유다: "done" (전부 완료), "timeout", "error".
"""

import msgpack
import numpy as np
import zmq

INSTRUCTION, STOP = "instruction", "stop"


def pack_feature(msg_id: int, instruction: str, feat: np.ndarray) -> bytes:
    return msgpack.packb({"id": int(msg_id), "instruction": instruction, "feat": np.asarray(feat, "<f4").reshape(-1).tobytes()})


def unpack_feature(data: bytes) -> tuple[int, str, np.ndarray]:
    """형식이 다르면 ValueError."""
    try:
        m = msgpack.unpackb(data)
        msg_id, instruction, feat = m["id"], m["instruction"], np.frombuffer(m["feat"], "<f4").copy()
    except Exception as e:
        raise ValueError(f"피처 메시지 형식이 다릅니다: {type(e).__name__} {e}") from e
    if type(msg_id) is not int or not isinstance(instruction, str):
        raise ValueError("피처 메시지의 id 나 instruction 형식이 다릅니다.")
    return msg_id, instruction, feat


class LinkError(RuntimeError):
    pass


class Link:
    def __init__(self, robot: str, feature: str, signal: str | None, connect_timeout: float = 3.0):
        self.ctx = zmq.Context()
        # 피처: 밀린 메시지를 쌓지 않고 최신 1개만 (CONFLATE 는 connect 전에 켜야 한다)
        self.sub = self.ctx.socket(zmq.SUB)
        self.sub.setsockopt(zmq.CONFLATE, 1)
        self.sub.setsockopt(zmq.SUBSCRIBE, b"")
        self.sub.connect(feature)
        self.push = self._push(robot)
        self.signal = self._push(signal) if signal else None
        # IMMEDIATE 라서 실제로 연결돼야 POLLOUT 이 된다. 로봇이 없는데 지시문이 큐에 남아 나중에 실행되는 일을 막는다
        if not self.push.poll(int(connect_timeout * 1000), zmq.POLLOUT):
            self.close()
            raise LinkError(f"로봇 클라이언트(C)에 연결하지 못했습니다: {robot}")
        if self.signal is not None and not self.signal.poll(1000, zmq.POLLOUT):
            print(f"주의: 신호 수신측이 없습니다 ({signal}). 신호는 건너뜁니다.")

    def _push(self, addr: str) -> zmq.Socket:
        s = self.ctx.socket(zmq.PUSH)
        s.setsockopt(zmq.IMMEDIATE, 1)
        s.connect(addr)
        return s

    def send_robot(self, kind: str, text: str) -> None:
        try:
            self.push.setsockopt(zmq.SNDTIMEO, 1000)
            self.push.send_json({"type": kind, "text": text})
        except zmq.Again as e:
            raise LinkError(f"로봇 클라이언트(C)와 연결이 끊겨 {kind} 를 보내지 못했습니다.") from e

    def send_signal(self, value: int) -> bool:
        """수신측이 없어도 로봇 루프는 멈추지 않는다."""
        if self.signal is None:
            return False
        try:
            self.signal.send_json({"signal": value}, zmq.NOBLOCK)
            return True
        except zmq.Again:
            return False

    def recv_feature(self, timeout: float) -> bytes | None:
        return self.sub.recv() if self.sub.poll(max(0, int(timeout * 1000))) else None

    def close(self) -> None:
        # 마지막 stop 이 실제로 나갈 시간을 준다
        self.ctx.destroy(linger=2000)
