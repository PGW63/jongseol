"""임시 시험 서버: A(VLA 서버), C(로봇 클라이언트), 신호 수신측을 한 프로세스로 흉내 낸다. 로봇도 GPU 도 필요 없다.

    ../.venv/bin/python src/completion/make_fake_features.py
    ../.venv/bin/python src/completion/train_mlp.py --data outputs/features_fake --out outputs/runs/fake
    ../.venv/bin/python src/client/fake_server.py                                        # 터미널 1
    ../.venv/bin/python src/client/client.py --plan outputs/plan.json --mlp outputs/runs/fake/mlp.pt     # 터미널 2

--keys 를 주면 시간 대신 키로 바꾼다 (Enter 없이 누르는 즉시):
    d  완료 피처 보내기      n  미완료 피처 보내기 (새 지시문을 받으면 자동으로 미완료)
    p  피처 전송 멈춤/다시   q  끝

지시문을 받으면 --work 초 동안 '미완료', 그 뒤로는 '완료' 피처를 --period 초마다 보낸다.
진짜 A, C 처럼 새 지시문은 다음 추론부터 반영한다. 피처는 make_fake_features.py 와 같은 가짜라서
그 피처로 학습한 MLP (runs/fake) 하고만 쓸 수 있다.
"""

import argparse
from pathlib import Path
import contextlib
import os
import select
import signal
import sys
import termios
import time
import tty

import numpy as np
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 이 파일을 바로 실행해도 다른 폴더를 찾게 한다
from common.ports import FEATURE_PORT, HOST, ROBOT_PORT, SIGNAL_PORT, addr  # noqa: E402
from completion.feature_data import load_tasks  # noqa: E402
from client.link import INSTRUCTION, STOP, pack_feature  # noqa: E402
from completion.make_fake_features import fake_basis  # noqa: E402
from completion.mlp import FEAT_DIM  # noqa: E402


class FakeServer:
    def __init__(self, host: str = HOST, ports: tuple[int, int, int] = (ROBOT_PORT, FEATURE_PORT, SIGNAL_PORT), period: float = 0.27,
                 work: float = 3.0, never_done: bool = False, manual: bool = False, seed: int = 0):
        self.period, self.work, self.never_done = period, work, never_done
        self.manual, self.manual_done, self.paused = manual, False, False
        self.tasks = load_tasks()
        self.done_dir, self.task_vecs = fake_basis(seed)
        self.rng = np.random.default_rng()
        self.ctx = zmq.Context()
        self.pull, self.pub, self.sig = (self.ctx.socket(t) for t in (zmq.PULL, zmq.PUB, zmq.PULL))
        for s, p in zip((self.pull, self.pub, self.sig), ports):
            s.bind(addr(p or "*", host))  # 0 이면 빈 포트 아무거나 (시험용)
        self.addrs = [s.getsockopt_string(zmq.LAST_ENDPOINT) for s in (self.pull, self.pub, self.sig)]
        self.instruction: str | None = None
        self.started, self.msg_id = 0.0, 0
        self.received: list[dict] = []
        self.signals: list[int] = []
        self.running = True

    def feature(self, now: float) -> np.ndarray:
        done = self.manual_done if self.manual else not self.never_done and now - self.started >= self.work
        return (self.task_vecs[self.tasks.index(self.instruction)] + self.episode_vec
                + self.rng.normal(size=FEAT_DIM) + done * self.done_dir)

    def handle(self, msg: dict) -> None:
        self.received.append(msg)
        print(f"C <- {msg}", flush=True)
        if msg["type"] == STOP:
            self.instruction = None
        elif msg["type"] == INSTRUCTION and msg["text"] in self.tasks:
            self.instruction, self.started = msg["text"], time.monotonic()
            self.manual_done = False
            self.episode_vec = self.rng.normal(size=FEAT_DIM)
        else:
            print("  모르는 메시지라 무시", flush=True)

    def step(self) -> None:
        """추론 1회: 밀린 지시문 반영 -> 피처 전송."""
        while self.pull.poll(0):
            self.handle(self.pull.recv_json())
        while self.sig.poll(0):
            self.signals.append(self.sig.recv_json()["signal"])
            print(f"신호 <- {self.signals[-1]}", flush=True)
        if self.instruction is not None and not self.paused:
            self.msg_id += 1
            self.pub.send(pack_feature(self.msg_id, self.instruction, self.feature(time.monotonic())))

    def key(self, k: str) -> None:
        if k in ("d", "n"):
            if self.instruction is None:
                print("  (실행 중인 지시문이 없음)", flush=True)
                return
            self.manual_done = k == "d"
            print(f"  키 {k}: {'완료' if self.manual_done else '미완료'} 피처   [{self.instruction}]", flush=True)
        elif k == "p":
            self.paused = not self.paused
            print(f"  키 p: 피처 전송 {'멈춤' if self.paused else '다시 시작'}", flush=True)
        elif k in ("q", ""):  # "" 은 입력이 닫힌 것
            self.running = False

    def wait(self) -> None:
        """다음 추론까지 기다린다. 키 모드면 그동안 키를 받는다."""
        end = time.monotonic() + self.period
        while self.manual and self.running and (left := end - time.monotonic()) > 0:
            if select.select([sys.stdin], [], [], left)[0]:
                self.key(os.read(sys.stdin.fileno(), 1).decode("ascii", "replace").lower())
        time.sleep(max(0.0, end - time.monotonic()) if self.running else 0)

    def run(self) -> None:
        try:
            while self.running:
                self.step()
                self.wait()
        except KeyboardInterrupt:
            pass
        finally:
            self.ctx.destroy(linger=0)


@contextlib.contextmanager
def instant_keys():
    """Enter 없이 키를 바로 받는다. 끝나면 터미널을 원래대로 돌려놓는다."""
    old = termios.tcgetattr(sys.stdin)
    try:
        tty.setcbreak(sys.stdin)
        yield
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default=HOST, help="bind 주소. 다른 컴퓨터에서 붙으려면 0.0.0.0 (인증이 없으니 주의)")
    ap.add_argument("--period", type=float, default=0.27, help="추론 주기 초")
    ap.add_argument("--work", type=float, default=3.0, help="Subtask 하나가 끝나는 데 걸리는 시간 초")
    ap.add_argument("--never-done", action="store_true", help="끝나지 않는 작업 (타임아웃 시험)")
    ap.add_argument("--keys", action="store_true", help="완료/미완료를 키로 바꾼다 (d, n, p, q)")
    a = ap.parse_args()
    if a.keys and not sys.stdin.isatty():
        raise SystemExit("--keys 는 터미널에서 직접 실행해야 합니다.")

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    server = FakeServer(a.host, period=a.period, work=a.work, never_done=a.never_done, manual=a.keys)
    print(f"대기 중 (C {ROBOT_PORT}, A 피처 {FEATURE_PORT}, 신호 {SIGNAL_PORT}). 끝내려면 Ctrl-C", flush=True)
    if a.keys:
        print("키: d 완료  n 미완료  p 전송 멈춤/다시  q 끝", flush=True)
    with instant_keys() if a.keys else contextlib.nullcontext():
        server.run()


if __name__ == "__main__":
    main()
