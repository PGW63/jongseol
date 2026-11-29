"""STT(DEALER) <-> TTS(ROUTER, 서버) 메시지. JSON 한 프레임.

    STT -> TTS   {"type": "start_trigger", "id": n}             정해진 인사말을 말한다
                 {"type": "speak", "id": n, "text": "..."}      글을 말한다
    TTS -> STT   {"type": "done", "id": n, "ok": true | false}  다 말했다 (ok 가 false 면 소리를 못 냈다)
"""

import json
import time

import zmq

from common.ports import TTS_ADDR

START_TRIGGER, SPEAK, DONE = "start_trigger", "speak", "done"


def decode(data: bytes) -> dict | None:
    try:
        m = json.loads(data)
    except ValueError:
        return None
    return m if isinstance(m, dict) and isinstance(m.get("type"), str) and type(m.get("id")) is int else None


class TTSClient:
    """STT 쪽 DEALER."""

    def __init__(self, addr: str = TTS_ADDR, timeout: float = 30.0):
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.DEALER)
        self.sock.setsockopt(zmq.IMMEDIATE, 1)  # TTS 가 꺼져 있으면 쌓아 두지 않는다 (나중에 켜졌을 때 엉뚱하게 말하지 않게)
        self.sock.setsockopt(zmq.SNDTIMEO, 500)
        self.sock.connect(addr)
        self.timeout, self.next_id = timeout, int(time.time() * 1000)

    def say(self, kind: str, text: str = "") -> bool:
        """보내고, 다 말했다는 답이 올 때까지 기다린다. 소리를 냈으면 True."""
        self.next_id += 1
        try:
            self.sock.send_json({"type": kind, "id": self.next_id, "text": text})
        except zmq.Again:
            print("주의: TTS 에 연결되지 않았습니다.", flush=True)
            return False
        end = time.monotonic() + self.timeout
        while (left := end - time.monotonic()) > 0:
            if self.sock.poll(int(min(left, 0.2) * 1000)):
                m = decode(self.sock.recv())
                if m and m["type"] == DONE and m["id"] == self.next_id:  # 예전 요청의 답은 버린다
                    return m.get("ok") is True
        print(f"주의: TTS 가 {self.timeout:.0f} 초 안에 답하지 않았습니다.", flush=True)
        return False

    def close(self) -> None:
        self.ctx.destroy(linger=0)
