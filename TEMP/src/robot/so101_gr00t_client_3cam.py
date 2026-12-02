"""SO-101 robot client — drives the follower arm with the GR00T N1.6 policy server (ZMQ).

Runs on the robot PC (Windows laptop, lerobot 0.6.1 `so_follower`). Ported from the Stretch
deploy v2 ROS2 leader (2026-08-03): same contract check, key handling, chunk validation,
receding-horizon loop (run the first --n-steps of each 16-step chunk, then re-query with a
fresh observation; synchronous, no temporal ensembling), per-step fresh recording, and a
finally block that always leaves the arm in a safe state.

Keys (in the preview window):  space = start/stop episode   r = back to start pose (drops the
remaining chunk)   ESC/q = quit.   Before each episode the arm is interpolated to the training
start pose (median frame-0 state) over --pose-seconds.

  # laptop: open the tunnel first (server listens on 127.0.0.1:5555 on the GPU box)
  ssh -N -L 5555:127.0.0.1:5555 etri-gpu
  python smoke_so101.py                      # must pass before the robot is connected
  python so101_gr00t_client_3cam.py --port COM10 --robot-id follower2 --top-cam 2 --wrist-cam 1 --left-cam 3 \
      --task pick_the_stick [--jpeg] [--dry-run] [--record-dir runs]
  python so101_gr00t_client_3cam.py --list-tasks        # folder names and prompts (keys 1-9 in the window)

[12-02] 3-camera version (top, wrist, left) with task selection: cameras follow VIDEO_KEYS of so101_constants.json,
the prompt comes from --task / keys 1-9 (idle only), the start pose is the per-task median frame-0 pose.

Never open camera index 0 on the laptop (built-in camera facing the user).
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import threading
import time

import cv2
import numpy as np

from so101_contract import (
    ACTION_BOUNDS, ACTION_KEYS, CONSTANTS, FPS, MAX_RELATIVE_TARGET, START_POSE, STATE_KEYS, TASK, TASKS, VIDEO_KEYS,
    Gr00tZmqClient, ProgressGate, resolve_task,
    parse_progress,
    build_observation, check_contract, letterbox, parse_chunk, validate_chunk,
)


# ------------------------------------------------------------------ cameras
class Camera:
    """Background-thread OpenCV capture that always returns the latest RGB frame."""

    def __init__(self, index: int, width: int = 640, height: int = 480, fps: int = 30):
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # both cams share one USB hub
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # DSHOW queues frames; keep only the newest
        # exposure / white balance are left as the driver set them (same as during teleop recording)
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError(f"camera {index} did not deliver a frame")
        self.index, self._frame, self._t_frame = index, frame, time.time()
        self._lock, self._stop = threading.Lock(), False
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self):
        while not self._stop:  # grab continuously so read_rgb never returns a stale buffered frame
            ok, frame = self.cap.read()
            if ok:
                with self._lock:
                    self._frame, self._t_frame = frame, time.time()

    def read_rgb(self) -> np.ndarray:
        return self.read()[0]

    def read(self) -> tuple[np.ndarray, float]:
        """(RGB frame, capture wall time). Training videos are RGB, cv2 delivers BGR."""
        with self._lock:
            return cv2.cvtColor(self._frame, cv2.COLOR_BGR2RGB), self._t_frame

    def close(self):
        self._stop = True
        self._t.join(timeout=1.0)
        self.cap.release()


# ------------------------------------------------------------------ recording
class EpisodeRecorder:
    """Per executed step: fresh top/wrist frames (mp4), state, commanded action, chunk id, time."""

    def __init__(self, root: Path, meta: dict):
        self.dir = root / time.strftime("ep_%Y%m%d_%H%M%S")
        self.dir.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.w = {k: cv2.VideoWriter(str(self.dir / f"{k}.mp4"), fourcc, FPS, (640, 480)) for k in VIDEO_KEYS}
        self.rows, self.meta = [], meta

    def add(self, t, state, action, sent, chunk_id, step, frames, t_cams):
        for k, img in frames.items():
            self.w[k].write(cv2.cvtColor(cv2.resize(img, (640, 480)), cv2.COLOR_RGB2BGR))
        self.rows.append((t, state, action, sent, chunk_id, step, t_cams))

    def close(self, success: bool | None):
        for w in self.w.values():
            w.release()
        if self.rows:
            t, s, a, sent, c, k, tc = zip(*self.rows)
            np.savez(self.dir / "steps.npz", t=np.array(t), state=np.array(s), action=np.array(a),
                     sent=np.array(sent), chunk=np.array(c), step=np.array(k), keys=np.array(ACTION_KEYS),
                     t_cam=np.array(tc))  # capture times in VIDEO_KEYS order -> frame age = t - t_cam
        self.meta.update(success=success, n_steps=len(self.rows))
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"[rec] saved {len(self.rows)} steps -> {self.dir}")


# ------------------------------------------------------------------ client
class SO101Gr00tClient:
    def __init__(self, robot, cams: dict, server: Gr00tZmqClient, args):
        self.robot, self.cams, self.server, self.a = robot, cams, server, args  # cams: {video key: Camera} in VIDEO_KEYS order
        self.task_names = list(TASKS)  # dataset folder names; keys 1..9 pick one while idle
        self._auto_started, self._t_auto = False, 0.0
        self.set_task(args.task)
        self.period = 1.0 / FPS
        self._running = False
        self._drop_chunk = False
        self._rec: EpisodeRecorder | None = None
        self._chunk_id = 0
        self.gate = ProgressGate(args.done_threshold, args.done_chunks)  # [11-29] completion signal from the action-only "progress" dim
        if not server.ping():
            raise ConnectionError(f"GR00T server unreachable at {args.host}:{args.server_port} (tunnel open?)")
        check_contract(server.get_modality_config())
        self.info = server.get_server_info()
        print(f"[gr00t] contract OK, model={self.info.get('model_path')} mulaw={self.info.get('mulaw_keys')}")
        server.reset()

    # -- robot io
    def joints(self) -> dict:
        obs = self.robot.get_observation()
        return {k: float(obs[f"{k}.pos"]) for k in STATE_KEYS}

    def send(self, target: np.ndarray) -> np.ndarray:
        target = np.array([np.clip(v, *ACTION_BOUNDS[k]) for k, v in zip(ACTION_KEYS, target)])
        if self.a.dry_run:  # torque on, arm holds; only print what would be sent
            return target
        sent = self.robot.send_action({f"{k}.pos": float(v) for k, v in zip(ACTION_KEYS, target)})
        return np.array([sent[f"{k}.pos"] for k in ACTION_KEYS])

    def set_task(self, name: str | None):
        """name: dataset folder (e.g. pick_the_stick), "folder:i", a full prompt, or None (constants default)."""
        self.task_name = name or ""
        self.task = resolve_task(name)
        by = CONSTANTS.get("start_pose_by_dataset_deg", {})
        folder = (name or "").partition(":")[0]
        self.start_pose = by.get(folder, START_POSE)  # per-task median frame-0 pose when the task is a dataset folder
        known = any(self.task in v for v in TASKS.values()) or self.task == TASK
        print(f"[task] {self.task_name or '(default)'} -> \"{self.task}\"" + ("" if known else "  !! not a training prompt"))

    def capture(self):
        """({video key: RGB frame}, joints, capture times in VIDEO_KEYS order)."""
        frames, times = {}, []
        for k in VIDEO_KEYS:
            frames[k], t = self.cams[k].read()
            times.append(t)
        return frames, self.joints(), tuple(times)

    def move_to_start_pose(self):
        """Linear interpolation from the current pose to the training start pose (servos are fast)."""
        if self.a.dry_run:
            print("[pose] dry-run: start pose move skipped")
            return
        cur = np.array([self.joints()[k] for k in ACTION_KEYS])
        goal = np.array([self.start_pose[k] for k in ACTION_KEYS])
        n = max(1, int(self.a.pose_seconds * FPS))
        for i in range(1, n + 1):
            self.send(cur + (goal - cur) * i / n)
            time.sleep(self.period)
        print("[pose] at start pose " + " ".join(f"{v:.1f}" for v in goal))

    # -- ui
    def show(self, frames: dict, status: str):
        tiles = []
        for k in VIDEO_KEYS:
            t = cv2.resize(frames[k], (400, 300))
            cv2.putText(t, k, (8, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            tiles.append(t)
        view = cv2.cvtColor(np.concatenate(tiles, axis=1), cv2.COLOR_RGB2BGR)
        cv2.putText(view, status, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(view, f"task: {self.task[:90]}", (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imshow("SO-101 GR00T (space start/stop, r reset, 1-9 task, ESC quit)", view)

    def ask_success(self) -> bool | None:
        print("[rec] success? y / n (any other key = unknown)")
        k = cv2.waitKey(0) & 0xFF
        return True if k == ord("y") else False if k == ord("n") else None

    def handle_key(self, key: int) -> bool:
        """Returns True to quit."""
        key &= 0xFF
        if self.a.autostart:  # [12-02] unattended run: start once without a key press, quit when the episode ends or times out
            if not self._auto_started:
                self._auto_started, self._t_auto, key = True, time.time(), 32
            elif not self._running:
                print("[auto] episode ended - quitting")
                return True
            elif self.a.max_seconds and time.time() - self._t_auto > self.a.max_seconds:
                print(f"[auto] {self.a.max_seconds:.0f} s limit reached - stopping")
                self._running = False
                self.finish_episode(ask=False)
                return True
        if key == 32:  # space
            self._drop_chunk = True
            if not self._running:
                print("[gr00t] episode start: start pose + policy reset")
                self.gate.reset()
                self.move_to_start_pose()
                self.server.reset()
                if self.a.record_dir:
                    self._rec = EpisodeRecorder(Path(self.a.record_dir), {
                        "task": self.task, "task_name": self.task_name, "cameras": list(VIDEO_KEYS), "server": self.info, "n_steps_per_chunk": self.a.n_steps, "fps": FPS,
                        "jpeg": self.a.jpeg, "max_relative_target": self.a.max_relative_target})
                self._running = True
            else:
                print("[gr00t] stopped")
                self._running = False
                self.finish_episode(ask=True)
        elif key == ord("r"):
            print("[gr00t] reset pose - remaining chunk dropped")
            self._drop_chunk = True
            self.move_to_start_pose()
            self.server.reset()
        elif ord("1") <= key <= ord("9"):  # pick a task (dataset folder order in so101_constants.json); idle only
            i = key - ord("1")
            if self._running:
                print("[task] stop the episode (space) before changing the task")
            elif i < len(self.task_names):
                self.set_task(self.task_names[i])
                self._drop_chunk = True
        elif key in (27, ord("q")):
            return True
        return False

    def on_done(self):
        """[11-29] predicted progress stayed >= threshold: report it (hook for the task planner / LLM)."""
        g = self.gate
        print(f"[gr00t] TASK DONE: progress {g.value:.2f} >= {g.threshold} for {g.count} chunks (chunk {self._chunk_id})")
        if self.a.done_file:
            Path(self.a.done_file).write_text(json.dumps({"done": True, "task": self.task, "task_name": self.task_name, "progress": g.value,
                                                          "chunk": self._chunk_id, "time": time.time()}), encoding="utf-8")
        if self.a.on_done == "stop":  # hold the current pose; the planner starts the next task
            self._running = False
            self._drop_chunk = True
            self.finish_episode(ask=False)
        else:
            g.count, g.done = 0, False  # "continue": keep running, report again if it stays done

    def finish_episode(self, ask: bool):
        if self._rec is not None:
            self._rec.meta.update(progress_per_chunk=list(self.gate.history), done=self.gate.done, done_threshold=self.gate.threshold)
            self._rec.close(self.ask_success() if ask else None)
            self._rec = None

    # -- main loop
    def run(self):
        print(f"[gr00t] task: {self.task[:80]}  (keys 1-{len(self.task_names)} change it while idle)")
        for i, n in enumerate(self.task_names):
            print(f"   {i + 1}: {n}")
        print(f"[gr00t] {FPS:.0f} Hz, {self.a.n_steps}/16 steps per chunk, jpeg={self.a.jpeg}")
        if self.a.dry_run:
            print("[gr00t] DRY RUN: actions are printed, never sent to the motors")
        self.move_to_start_pose()
        try:
            while True:
                frames, js, t_cams = self.capture()
                self.show(frames, ("DRY " if self.a.dry_run else "") + ("RUNNING" if self._running else "IDLE - space to start"))
                if self.handle_key(cv2.waitKey(1)):
                    break
                if self._drop_chunk:  # space / r just moved the arm: this observation predates the move
                    self._drop_chunk = False
                    continue
                if not self._running:
                    time.sleep(0.02)
                    continue
                t_q = time.perf_counter()
                try:
                    action, _ = self.server.get_action(build_observation(js, frames["top"], frames["wrist"], frames.get("left"), task=self.task), jpeg=self.a.jpeg)
                    chunk = parse_chunk(action)
                    prog = parse_progress(action)  # None for checkpoints without the progress dim
                except (TimeoutError, RuntimeError, KeyError) as e:
                    print(f"[gr00t] inference failed ({e}) - holding position, retrying")
                    continue
                latency = time.perf_counter() - t_q
                bad = validate_chunk(chunk, state=js)  # joints only; progress never discards a chunk (user 11-29)
                if bad:
                    print(f"[gr00t] chunk {self._chunk_id} discarded: {bad} - holding position")
                    self._chunk_id += 1
                    continue
                self._drop_chunk = False
                t0 = time.perf_counter()
                n_exec = 0
                for step in range(min(self.a.n_steps, len(chunk))):
                    sent = self.send(chunk[step])  # 6 joints only; progress is never sent to the robot
                    n_exec = step + 1
                    if self._rec is not None:
                        self._rec.add(time.time(), [js[k] for k in STATE_KEYS], chunk[step].tolist(), sent.tolist(),
                                      self._chunk_id, step, frames, t_cams)
                    if self.a.verbose or self.a.dry_run:
                        print(f"[gr00t] c{self._chunk_id} s{step} lat {latency * 1000:.0f}ms " +
                              " ".join(f"{v:7.2f}" for v in chunk[step]))
                    if self.handle_key(cv2.waitKey(1)):
                        return
                    if self._drop_chunk or not self._running:
                        break
                    time.sleep(max(0.0, t0 + (step + 1) * self.period - time.perf_counter()))
                    frames, js, t_cams = self.capture()  # fresh obs for the record and the next query
                    self.show(frames, f"RUNNING c{self._chunk_id} lat {latency * 1000:.0f}ms" + ("" if prog is None else f" progress {self.gate.value:.2f}"))
                if n_exec and self._running and self.gate.update(prog, n_exec):
                    self.on_done()
                self._chunk_id += 1
        finally:
            self.finish_episode(ask=False)
            try:
                self.move_to_start_pose()  # park in a supported pose before torque handling
            except Exception as e:
                print(f"[gr00t] could not park the arm: {e}")


def save_letterbox_check(cams: dict, out: Path):
    """Side by side: live letterboxed frames (what the server gets) vs training ep0 frame 0."""
    s = np.load(Path(__file__).resolve().parent / "sample_ep0_t0.npz")
    time.sleep(1.0)  # let auto exposure settle like during recording
    live = np.concatenate([letterbox(cams[k].read_rgb()) for k in VIDEO_KEYS], axis=1)
    train = np.concatenate([s[k] for k in VIDEO_KEYS], axis=1)
    grid = np.concatenate([live, train], axis=0)
    cv2.putText(grid, "live (" + " | ".join(VIDEO_KEYS) + ")", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(grid, "training ep0 t=0", (8, 504), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print(f"[check] wrote {out} - compare framing, black bars, colour and brightness by eye")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="COM8", help="follower serial port (Windows COMx, Linux /dev/ttyACMx)")
    ap.add_argument("--robot-id", default="follower", help="lerobot calibration id")
    ap.add_argument("--calibration-dir", default=None)
    ap.add_argument("--top-cam", type=int, default=2)
    ap.add_argument("--wrist-cam", type=int, default=1)
    ap.add_argument("--left-cam", type=int, default=None, help="left camera index (required for a 3-camera checkpoint)")
    ap.add_argument("--task", default=None, help="dataset folder name (see so101_constants.json tasks), or a full prompt; keys 1-9 change it while idle")
    ap.add_argument("--list-tasks", action="store_true", help="print the task folders and prompts, then exit")
    ap.add_argument("--autostart", action="store_true", help="start the episode without a key press and quit when it ends (done / --max-seconds); ESC still quits")
    ap.add_argument("--max-seconds", type=float, default=0.0, help="with --autostart: stop and park after this many seconds (0 = no limit)")
    ap.add_argument("--host", default="127.0.0.1", help="GR00T server (127.0.0.1 through the ssh tunnel)")
    ap.add_argument("--server-port", type=int, default=5555)
    ap.add_argument("--jpeg", action="store_true", help="send JPEG frames (use if smoke latency is high)")
    ap.add_argument("--n-steps", type=int, default=8, help="steps of each 16-step chunk to execute before re-query")
    ap.add_argument("--max-relative-target", type=float, default=None,
                    help="lerobot cap on |goal - present| [deg], one value for all joints. Default: per joint from the "
                         "teleop data (q99.9 ~25-30 deg; smaller clips demonstrated speed). Use e.g. 3 for the first test.")
    ap.add_argument("--dry-run", action="store_true", help="query the policy and print actions, never move the arm")
    ap.add_argument("--save-letterbox-check", default="", help="write camera-vs-training letterbox comparison PNG and exit")
    ap.add_argument("--pose-seconds", type=float, default=3.0)
    ap.add_argument("--release-torque", action="store_true", help="disable torque on exit (the arm will drop)")
    ap.add_argument("--record-dir", default="", help="save every executed step (frames, state, action)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--done-threshold", type=float, default=None, help="progress >= this counts as done (default: constants, 0.93)")
    ap.add_argument("--done-chunks", type=int, default=None, help="consecutive chunks above the threshold (default: constants, 3)")
    ap.add_argument("--on-done", choices=["stop", "continue"], default="stop", help="stop: hold pose and end the episode; continue: only report")
    ap.add_argument("--done-file", default="", help="write a small JSON here when the task is done (for the task planner)")
    a = ap.parse_args()
    if a.list_tasks:
        for i, (n, p) in enumerate(TASKS.items()):
            print(f"{i + 1}: {n}\n     {p}")
        return
    idx = {"top": a.top_cam, "wrist": a.wrist_cam, "left": a.left_cam}
    need = {k: idx[k] for k in VIDEO_KEYS}  # only the cameras this checkpoint was trained with
    if None in need.values():
        raise SystemExit(f"this checkpoint needs cameras {VIDEO_KEYS}: give --{[k for k, v in need.items() if v is None][0]}-cam")
    if 0 in need.values():
        raise SystemExit("camera index 0 is the laptop's built-in camera - refusing to open it")
    if len(set(need.values())) != len(need):
        raise SystemExit(f"camera indices must differ: {need}")

    cams = {}
    for k in sorted(need, key=lambda k: k != "wrist"):  # wrist first: on the shared hub the other order fails
        cams[k] = Camera(need[k])
    if a.save_letterbox_check:
        save_letterbox_check(cams, Path(a.save_letterbox_check))
        for c in cams.values():
            c.close()
        return

    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    server = Gr00tZmqClient(a.host, a.server_port, timeout_ms=15000)
    mrt = float(a.max_relative_target) if a.max_relative_target is not None else dict(MAX_RELATIVE_TARGET)
    a.max_relative_target = mrt
    cfg = SO101FollowerConfig(port=a.port, id=a.robot_id, use_degrees=True, max_relative_target=mrt,
                              disable_torque_on_disconnect=a.release_torque,
                              **({"calibration_dir": Path(a.calibration_dir)} if a.calibration_dir else {}))
    assert cfg.use_degrees is True, "training data is in degrees (0 = calibration midpoint)"
    print(f"[robot] {a.port} id={a.robot_id} use_degrees=True max_relative_target={mrt}")
    robot = SO101Follower(cfg)
    robot.connect(calibrate=False)
    if not robot.is_calibrated:  # connect(calibrate=False) would otherwise continue with wrong angles
        robot.disconnect()
        raise SystemExit(f"calibration '{a.robot_id}' does not match the motors - run lerobot calibrate first")
    try:
        SO101Gr00tClient(robot, cams, server, a).run()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            robot.disconnect()
        except Exception as e:
            print(f"[robot] disconnect failed: {e}")
        for c in cams.values():
            c.close()
        cv2.destroyAllWindows()
        server.close()


if __name__ == "__main__":
    main()
