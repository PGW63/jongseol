"""C: so101_gr00t_client_3cam.py + B 에서 지시문/stop 받기 (ZMQ PULL 6000). 새 파일, 기존 클라이언트는 import 만 한다.

--instruction-port 를 안 주면 so101_gr00t_client_3cam.py 와 완전히 같다 (그대로 넘긴다).

    python so101_gr00t_client_3cam_instr.py --port COM10 --robot-id follower2 --top-cam 2 --wrist-cam 1 --left-cam 3 \
        --host 127.0.0.1 --server-port 15556 --instruction-port 6000 [--instruction-bind 0.0.0.0] [--dry-run]

6000 메시지 (JSON 한 프레임):  {"type": "instruction", "text": "Open the drawer."}   {"type": "stop", "text": "done"|"timeout"|"error"}
동작
    시작: 현재 지시문 없음 (대기). 로봇은 시작 자세로 간 뒤 그 자세를 유지하고 get_action 을 부르지 않는다.
    매 청크 앞에서 쌓인 메시지를 블록하지 않고 전부 꺼내 순서대로 적용 (마지막이 이긴다):
        instruction -> 현재 지시문 = text (글자 그대로, 바꾸지 않고 서버에 보낸다). 대기 중이었으면 바로 실행 시작.
        stop        -> 현재 지시문 없음. 현재 자세 유지. 프로세스는 계속 산다 (다음 instruction 대기).
    새 지시문은 '다음 추론부터' 반영. 실행 중인 청크(앞 --n-steps 스텝)는 끊지 않는다.
    완료 판정은 B 가 한다: progress 게이트는 보고만 한다 (--on-done continue 로 고정).
    지시문 모드에서는 space(시작)·1~9(태스크 선택) 키를 무시한다. r(시작 자세), ESC/q(종료) 는 그대로.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import zmq

import so101_gr00t_client_3cam as base
from so101_contract import build_observation, parse_chunk, parse_progress, validate_chunk

INSTRUCTION, STOP = "instruction", "stop"


class InstructionInbox:
    """PULL bind. drain() 은 블록하지 않고 쌓인 메시지를 전부 꺼낸다. 형식이 틀린 것은 로그만 남기고 버린다."""

    def __init__(self, bind: str, port: int):
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.PULL)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.addr = f"tcp://{bind}:{port}"
        self.sock.bind(self.addr)
        print(f"[instr] PULL {self.addr} - 지시문 대기")

    def drain(self) -> list[tuple[str, str]]:
        out = []
        while True:
            try:
                raw = self.sock.recv(zmq.NOBLOCK)
            except zmq.Again:
                return out
            try:
                m = json.loads(raw.decode("utf-8"))
                kind, text = m["type"], m["text"]
                if kind not in (INSTRUCTION, STOP) or not isinstance(text, str) or (kind == INSTRUCTION and not text):
                    raise ValueError(f"type/text 가 맞지 않음: {m!r}")
            except Exception as e:
                print(f"[instr] 무시한 메시지 ({type(e).__name__}: {e}): {raw[:200]!r}")
                continue
            out.append((kind, text))

    def close(self):
        self.ctx.destroy(linger=0)


class InstructionClient(base.SO101Gr00tClient):
    inbox: InstructionInbox  # main() 에서 클래스 속성으로 넣는다

    def __init__(self, robot, cams, server, args):
        args.on_done = "continue"  # 완료는 B 가 판정한다. 로컬 progress 게이트가 로봇을 멈추지 않게
        super().__init__(robot, cams, server, args)
        self.instruction: str | None = None
        self.task = ""  # 지시문이 오기 전에는 아무 것도 실행하지 않는다

    # -- B 메시지
    def apply_messages(self) -> None:
        for kind, text in self.inbox.drain():
            if kind == INSTRUCTION:
                prev = self.instruction
                self.instruction, self.task, self.task_name = text, text, ""
                known = any(text in v for v in base.TASKS.values())
                print(f"[instr] instruction: {text!r}" + ("" if known else "  !! 학습 지시문이 아님")
                      + (" (같은 지시문 재수신)" if prev == text else ""))
                if not self._running:
                    self._start_episode()
            else:
                print(f"[instr] stop ({text}) - 현재 자세 유지, 다음 지시문 대기")
                self.instruction = None
                if self._running:
                    self._running = False
                    self.finish_episode(ask=False)

    def _start_episode(self) -> None:
        """space 와 같지만 시작 자세로 옮기지 않는다 (이전 Subtask 가 끝난 자세에서 이어서 한다)."""
        self.gate.reset()
        self.server.reset()
        if self.a.record_dir:
            self._rec = base.EpisodeRecorder(base.Path(self.a.record_dir), {
                "task": self.task, "task_name": "", "source": "instruction-port", "cameras": list(base.VIDEO_KEYS),
                "server": self.info, "n_steps_per_chunk": self.a.n_steps, "fps": base.FPS, "jpeg": self.a.jpeg,
                "max_relative_target": self.a.max_relative_target})
        self._running = True

    def handle_key(self, key: int) -> bool:
        k = key & 0xFF
        if k == 32 or ord("1") <= k <= ord("9"):
            print("[instr] 지시문 모드: space / 1-9 는 쓰지 않습니다 (B 가 지시문을 보냅니다). r=시작 자세, ESC=종료")
            return False
        return super().handle_key(key)

    def on_done(self):
        g = self.gate
        print(f"[gr00t] (참고) progress {g.value:.2f} >= {g.threshold} x{g.count} - 판정은 B 가 한다")
        g.count, g.done = 0, False

    # -- main loop: so101_gr00t_client_3cam.SO101Gr00tClient.run 과 같고, 청크마다 맨 앞에서 apply_messages()
    def run(self):
        print(f"[gr00t] 지시문 모드: {self.inbox.addr}. {base.FPS:.0f} Hz, {self.a.n_steps}/16 steps per chunk, jpeg={self.a.jpeg}")
        if self.a.dry_run:
            print("[gr00t] DRY RUN: actions are printed, never sent to the motors")
        self.move_to_start_pose()
        try:
            while True:
                self.apply_messages()  # 1) 청크 사이에서만 적용 -> 실행 중인 청크는 끊지 않는다
                frames, js, t_cams = self.capture()
                status = (f"RUNNING: {self.task[:60]}" if self._running else "IDLE - waiting for instruction")
                self.show(frames, ("DRY " if self.a.dry_run else "") + status)
                if self.handle_key(base.cv2.waitKey(1)):
                    break
                if self._drop_chunk:
                    self._drop_chunk = False
                    continue
                if not self._running or self.instruction is None:  # 2) 지시문 없음: get_action 안 부르고 자세 유지
                    time.sleep(0.02)
                    continue
                t_q = time.perf_counter()
                try:  # 3)-4) 현재 지시문 글자 그대로
                    action, _ = self.server.get_action(
                        build_observation(js, frames["top"], frames["wrist"], frames.get("left"), task=self.instruction),
                        jpeg=self.a.jpeg)
                    chunk = parse_chunk(action)
                    prog = parse_progress(action)
                except (TimeoutError, RuntimeError, KeyError) as e:
                    print(f"[gr00t] inference failed ({e}) - holding position, retrying")
                    continue
                latency = time.perf_counter() - t_q
                bad = validate_chunk(chunk, state=js)
                if bad:
                    print(f"[gr00t] chunk {self._chunk_id} discarded: {bad} - holding position")
                    self._chunk_id += 1
                    continue
                t0 = time.perf_counter()
                n_exec = 0
                for step in range(min(self.a.n_steps, len(chunk))):  # 5) 앞 n_steps 실행 (메시지로 끊지 않는다)
                    sent = self.send(chunk[step])
                    n_exec = step + 1
                    if self._rec is not None:
                        self._rec.add(time.time(), [js[k] for k in base.STATE_KEYS], chunk[step].tolist(), sent.tolist(),
                                      self._chunk_id, step, frames, t_cams)
                    if self.a.verbose or self.a.dry_run:
                        print(f"[gr00t] c{self._chunk_id} s{step} lat {latency * 1000:.0f}ms " +
                              " ".join(f"{v:7.2f}" for v in chunk[step]))
                    if self.handle_key(base.cv2.waitKey(1)):
                        return
                    if self._drop_chunk or not self._running:
                        break
                    time.sleep(max(0.0, t0 + (step + 1) * self.period - time.perf_counter()))
                    frames, js, t_cams = self.capture()
                    self.show(frames, f"RUNNING c{self._chunk_id} lat {latency * 1000:.0f}ms" +
                              ("" if prog is None else f" progress {self.gate.value:.2f}"))
                if n_exec and self._running and self.gate.update(prog, n_exec):
                    self.on_done()
                self._chunk_id += 1
        finally:
            self.finish_episode(ask=False)
            try:
                self.move_to_start_pose()
            except Exception as e:
                print(f"[gr00t] could not park the arm: {e}")


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--instruction-port", type=int, default=0, help="B 의 지시문을 받을 PULL 포트 (6000). 0 = 기존 동작")
    ap.add_argument("--instruction-bind", default="0.0.0.0", help="PULL bind 주소 (B 가 다른 컴퓨터에서 붙는다)")
    mine, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    if not mine.instruction_port:
        return base.main()  # 기존 고정 지시문 실행 방식 그대로
    InstructionClient.inbox = InstructionInbox(mine.instruction_bind, mine.instruction_port)
    base.SO101Gr00tClient = InstructionClient  # base.main() 이 이 이름으로 클라이언트를 만든다
    try:
        base.main()
    finally:
        InstructionClient.inbox.close()


if __name__ == "__main__":
    main()
