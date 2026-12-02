"""컴퓨터2: B(client.py)의 신호를 받아 follower2 의 ACT 를 시작한다. Windows 에서도 돈다 (pyzmq 만 필요).

    python src/follower2/signal_receiver.py                          # 신호 2 (전부 완료) 를 받으면 config/follower2_rollout.json 의 명령 실행
    python src/follower2/signal_receiver.py --on 1                   # 신호 1 (남은 Subtask 에 cup 없음) 에 시작
    python src/follower2/signal_receiver.py --dry-run                # 명령을 실행하지 않고 출력만 (연결 시험)

신호 (B -> 여기, PUSH -> PULL, JSON {"signal": 0 | 1 | 2}, 포트는 common/ports.py 의 SIGNAL_PORT)
    0  남은 Subtask 에 "light wood tray" 가 없다
    1  남은 Subtask 에 "cup" 이 없다
    2  마지막 Subtask 까지 완료됐다 (타임아웃, 오류로 끝나면 오지 않는다)
명령이 실행 중일 때 온 신호는 무시한다 (같은 신호가 두 번 와도 ACT 는 한 번만 돈다).
ACT 는 스스로 끝을 알지 못하므로 명령의 --duration 으로 끝낸다. Ctrl-C 로 끄면 실행 중인 명령도 끝날 때까지 기다린다.
"""

import argparse
import json
import shutil
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 이 파일을 바로 실행해도 다른 폴더를 찾게 한다
from common.paths import CONFIG  # noqa: E402
from common.ports import BIND_ALL, SIGNAL_PORT, addr  # noqa: E402

COMMAND_FILE = CONFIG / "follower2_rollout.json"


def log(text: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {text}", flush=True)


def load_command(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cmd = data.get("command") if isinstance(data, dict) else None
    if not isinstance(cmd, list) or not cmd or not all(isinstance(a, str) and a for a in cmd):
        raise ValueError(f'{path} 의 "command" 는 비어 있지 않은 문자열 리스트여야 합니다.')
    # Windows 에서 lerobot-rollout.exe 처럼 확장자가 붙은 실행 파일도 찾는다
    return [shutil.which(cmd[0]) or cmd[0], *cmd[1:]]


def decode_signal(data: bytes) -> int | None:
    try:
        m = json.loads(data)
    except ValueError:
        return None
    return m["signal"] if isinstance(m, dict) and type(m.get("signal")) is int else None


class SignalReceiver:
    def __init__(self, bind: str, command: list[str], on: set[int], dry_run: bool = False):
        self.command, self.on, self.dry_run = command, on, dry_run
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.PULL)
        self.sock.bind(bind)
        self.addr = self.sock.getsockopt_string(zmq.LAST_ENDPOINT)
        self.proc: subprocess.Popen | None = None
        self.runs = 0  # 시작한 횟수 (시험용)

    def running(self) -> bool:
        if self.proc is None:
            return False
        code = self.proc.poll()
        if code is None:
            return True
        log(f"ACT 끝남 (종료 코드 {code})")
        self.proc = None
        return False

    def handle(self, data: bytes) -> None:
        value = decode_signal(data)
        if value is None:
            log(f"형식이 다른 메시지라 버림: {data[:200]!r}")
            return
        if value not in self.on:
            log(f"신호 {value}: 시작 신호가 아님 (시작 신호 {sorted(self.on)})")
            return
        if self.running():
            log(f"신호 {value}: ACT 가 이미 실행 중이라 무시")
            return
        self.runs += 1
        if self.dry_run:
            log(f"신호 {value}: (dry-run) 실행할 명령 {self.command}")
            return
        log(f"신호 {value}: ACT 시작 {self.command}")
        try:
            self.proc = subprocess.Popen(self.command)
        except OSError as e:
            log(f"명령을 실행하지 못함: {e}")

    def step(self, timeout: float = 0.5) -> None:
        self.running()  # 끝난 것을 바로 알린다
        if self.sock.poll(int(timeout * 1000)):
            self.handle(self.sock.recv())

    def close(self, wait: float = 30.0) -> None:
        if self.proc is not None and self.proc.poll() is None:
            # Ctrl-C 는 같은 콘솔의 자식에게도 가서 lerobot 이 스스로 정리한다 (처음 자세로 돌아가기). 그래도 안 끝나면 끊는다
            log(f"ACT 가 끝나기를 {wait:.0f} 초까지 기다림")
            try:
                self.proc.wait(wait)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(5)
        self.ctx.destroy(linger=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bind", default=addr(SIGNAL_PORT, BIND_ALL), help="신호를 받을 bind 주소")
    ap.add_argument("--on", type=int, nargs="+", default=[2], help="ACT 를 시작할 신호 (기본 2: 전부 완료)")
    ap.add_argument("--command-file", type=Path, default=COMMAND_FILE, help="실행할 명령 (JSON)")
    ap.add_argument("--dry-run", action="store_true", help="명령을 실행하지 않고 출력만")
    args = ap.parse_args()

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        command = load_command(args.command_file)
    except (OSError, ValueError) as e:
        sys.exit(f"명령 파일을 읽을 수 없습니다: {e}")
    receiver = SignalReceiver(args.bind, command, set(args.on), args.dry_run)
    log(f"신호 대기 중: {receiver.addr}, 시작 신호 {sorted(receiver.on)}{' (dry-run)' if args.dry_run else ''}. 끝내려면 Ctrl-C")
    try:
        while True:
            receiver.step()
    except KeyboardInterrupt:
        pass
    finally:
        receiver.close()


if __name__ == "__main__":
    main()
