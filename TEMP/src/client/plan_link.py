"""STT(컴퓨터1) -> B(서버) Subtask 리스트 전달. JSON 한 프레임. 포트는 common/ports.py 의 PLAN_PORT.

    STT -> B   {"type": "plan", "id": n, "person": "이름", "subtasks": ["Open the drawer.", ...]}
    B -> STT   {"type": "accepted" | "rejected", "id": n, "reason": "..."}    받자마자 바로 답한다 (실행 결과는 기다리지 않는다)

rejected 의 reason
    "busy"          다른 계획을 실행 중
    "no_robot"      C(로봇 클라이언트)에 연결되지 않음
    "bad_plan: ..." task.json 에 없는 Subtask, 빈 리스트 등
STT 쪽에서만 생기는 reason: "no_server" (B 에 연결 안 됨), "timeout" (답이 없음)
"""

import json
import time

import zmq

from common.ports import PLAN_ADDR

PLAN, ACCEPTED, REJECTED = "plan", "accepted", "rejected"
BUSY, NO_ROBOT, NO_SERVER, TIMEOUT = "busy", "no_robot", "no_server", "timeout"


def decode_plan(data: bytes) -> dict | None:
    """형식이 맞으면 dict, 아니면 None. subtasks 의 내용(task.json 에 있는지)은 B 가 따로 검사한다."""
    try:
        m = json.loads(data)
    except ValueError:
        return None
    if not (isinstance(m, dict) and m.get("type") == PLAN and type(m.get("id")) is int and isinstance(m.get("person", ""), str)
            and isinstance(m.get("subtasks"), list) and all(isinstance(s, str) for s in m["subtasks"])):
        return None
    return m


class PlanClient:
    """STT 쪽 DEALER. send() 는 B 가 받았다고 답할 때까지 기다린다."""

    def __init__(self, addr: str = PLAN_ADDR, timeout: float = 6.0):
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.DEALER)
        self.sock.setsockopt(zmq.IMMEDIATE, 1)  # B 가 꺼져 있으면 쌓아 두지 않는다 (나중에 켜졌을 때 엉뚱하게 실행되지 않게)
        self.sock.setsockopt(zmq.SNDTIMEO, 500)
        self.sock.connect(addr)
        self.addr, self.timeout, self.next_id = addr, timeout, int(time.time() * 1000)

    def send(self, person: str, subtasks: list[str]) -> tuple[bool, str]:
        """(받았는지, 이유)."""
        self.next_id += 1
        try:
            self.sock.send_json({"type": PLAN, "id": self.next_id, "person": person, "subtasks": subtasks})
        except zmq.Again:
            return False, NO_SERVER
        end = time.monotonic() + self.timeout
        while (left := end - time.monotonic()) > 0:
            if self.sock.poll(int(min(left, 0.2) * 1000)):
                try:
                    m = json.loads(self.sock.recv())
                except ValueError:
                    continue
                if isinstance(m, dict) and m.get("id") == self.next_id and m.get("type") in (ACCEPTED, REJECTED):  # 예전 요청의 답은 버린다
                    return m["type"] == ACCEPTED, str(m.get("reason", ""))
        return False, TIMEOUT

    def close(self) -> None:
        self.ctx.destroy(linger=0)


class PlanServer:
    """B 쪽 ROUTER (bind)."""

    def __init__(self, bind: str):
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.ROUTER)
        self.sock.bind(bind)
        self.addr = self.sock.getsockopt_string(zmq.LAST_ENDPOINT)

    def recv(self, timeout: float) -> tuple[bytes, dict] | None:
        """(보낸 쪽, 메시지). 형식이 틀린 메시지는 버린다 (id 를 알 수 없어 답도 못 한다)."""
        if not self.sock.poll(max(0, int(timeout * 1000))):
            return None
        frames = self.sock.recv_multipart()
        m = decode_plan(frames[-1]) if len(frames) == 2 else None
        if m is None:
            print(f"  계획 메시지 형식이 달라 버림: {frames[-1][:200]!r}", flush=True)
            return None
        return frames[0], m

    def reply(self, who: bytes, msg_id: int, accepted: bool, reason: str = "") -> None:
        try:
            self.sock.send_multipart([who, json.dumps({"type": ACCEPTED if accepted else REJECTED, "id": msg_id,
                                                       "reason": reason}).encode()], zmq.NOBLOCK)
        except zmq.ZMQError:
            pass  # STT 가 이미 끊겼다

    def reject_waiting(self, reason: str = BUSY) -> None:
        """실행 중에 들어온 계획은 쌓아 두지 않고 바로 거절한다 (끝난 뒤 뒤늦게 실행되지 않게)."""
        while (got := self.recv(0)) is not None:
            who, m = got
            print(f"  실행 중이라 거절: {m.get('person', '')} {m['subtasks']}", flush=True)
            self.reply(who, m["id"], False, reason)

    def close(self) -> None:
        self.ctx.destroy(linger=500)
