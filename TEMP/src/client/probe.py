"""서버 쪽 A-4, C 를 따로 확인하는 도구. B(client.py) 없이 쓴다.

    python src/client/probe.py watch                          # A 의 피처(6001)를 받아 형식을 검사하며 출력
    python src/client/probe.py send "Open the drawer."        # C(6000)에 지시문 1개
    python src/client/probe.py send --stop                    # C 에 stop

watch 는 B 와 같은 unpack_feature 로 읽으므로, 여기서 문제가 없으면 B 도 읽을 수 있다.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 이 파일을 바로 실행해도 다른 폴더를 찾게 한다
from client.link import INSTRUCTION, STOP, Link, LinkError, unpack_feature  # noqa: E402
from common.paths import TASK_FILE  # noqa: E402
from common.ports import FEATURE_ADDR, ROBOT_ADDR  # noqa: E402
from completion.feature_data import load_tasks  # noqa: E402
from completion.mlp import FEAT_DIM  # noqa: E402


def watch(addr: str, seconds: float) -> None:
    tasks = set(load_tasks(TASK_FILE))
    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.connect(addr)
    print(f"피처 대기 중: {addr}", flush=True)
    last_id, last_t, end = None, None, time.monotonic() + seconds if seconds else None
    try:
        while end is None or time.monotonic() < end:
            if not sub.poll(500):
                continue
            now = time.monotonic()
            problems = []
            try:
                msg_id, instruction, feat = unpack_feature(sub.recv())
            except ValueError as e:
                print(f"형식 오류: {e}", flush=True)
                continue
            if feat.size != FEAT_DIM:
                problems.append(f"크기 {feat.size} != {FEAT_DIM}")
            if not np.isfinite(feat).all():
                problems.append("NaN/inf")
            if instruction not in tasks:
                problems.append("task.json 에 없는 지시문")
            if last_id is not None and msg_id <= last_id:
                problems.append(f"id 가 늘지 않음 ({last_id} -> {msg_id})")
            gap = f"{now - last_t:.3f}s" if last_t is not None else "-"
            print(f"#{msg_id}  간격 {gap}  |feat| {np.linalg.norm(feat):.2f}  평균 {feat.mean():+.4f}  {instruction!r}"
                  + (f"  ** {', '.join(problems)}" if problems else ""), flush=True)
            last_id, last_t = msg_id, now
    except KeyboardInterrupt:
        pass
    finally:
        ctx.destroy(linger=0)


def send(addr: str, text: str | None) -> None:
    # 피처 주소는 쓰지 않지만 Link 가 요구하므로 아무 주소나 준다
    link = Link(addr, "tcp://127.0.0.1:1", None)
    try:
        if text is None:
            link.send_robot(STOP, "error")
            print("stop 전송")
        else:
            if text not in load_tasks(TASK_FILE):
                print(f"주의: task.json 에 없는 지시문입니다: {text!r}")
            link.send_robot(INSTRUCTION, text)
            print(f"instruction 전송: {text!r}")
    finally:
        link.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    w = sp.add_parser("watch", help="A 의 피처를 받아 출력")
    w.add_argument("--feature", default=FEATURE_ADDR)
    w.add_argument("--seconds", type=float, default=0, help="0 이면 Ctrl-C 까지")
    s = sp.add_parser("send", help="C 에 지시문이나 stop 보내기")
    s.add_argument("text", nargs="?")
    s.add_argument("--stop", action="store_true")
    s.add_argument("--robot", default=ROBOT_ADDR)
    a = ap.parse_args()
    if a.cmd == "watch":
        watch(a.feature, a.seconds)
    else:
        if not a.stop and not a.text:
            sys.exit("지시문이나 --stop 을 주세요.")
        try:
            send(a.robot, None if a.stop else a.text)
        except LinkError as e:
            sys.exit(str(e))


if __name__ == "__main__":
    main()
