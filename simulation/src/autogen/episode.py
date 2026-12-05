"""에피소드 하나: 씬 만들기 -> 작업/시작 자세 고르기 -> 전문가 실행 -> LeRobot 데이터셋 + 시뮬레이션 기록 저장.

에피소드마다 독립된 작은 LeRobot 데이터셋(<work>/episodes/<id>/)으로 저장하고 바로 finalize 한다.
그래야 저장 직후 다른 프로세스(검증기)가 안전하게 읽을 수 있다 (LeRobot v3 는 finalize 전까지 parquet 을 열어 둔다).
검증을 통과한 것만 나중에 merge 로 하나의 데이터셋으로 합친다 (비디오는 재인코딩 없이 이어 붙인다).

    <work>/episodes/<id>/            LeRobot 데이터셋 (에피소드 1개)
    <work>/episodes/<id>/sim/trace.npz   매 틱 시뮬레이션 상태 (관절, 물체 자세, 접촉 ...) - 검증용
    <work>/episodes/<id>/sim/meta.json   작업, 지시문, 씬/노이즈/시작 자세 파라미터
"""

import copy
import gc
import json
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from autogen import start_pose
from autogen.context import Context
from autogen.expert import Executor, PlanError
from autogen.noise import JointNoise
from autogen.scene import SceneFactory
from autogen.tasks import TASKS, Infeasible, return_segments, speed
from teleop.constants import JOINT_NAMES
from teleop.mapping import rad_to_normalized
from teleop.real_camera import RealCamera

# 데이터셋 이름 -> (씬 카메라, 캘리브레이션 이름). 실제 카메라처럼 주점·렌즈 왜곡까지 입혀 그린다 (teleop/real_camera.py)
CAMERAS = {"top": ("corner", "top"), "belly": ("so101_belly_cam", "belly"),
           "wrist": ("so101_wrist_cam", "wrist"), "left": ("left", "left")}
WIDTH, HEIGHT = 640, 480
# 시뮬레이션 각도 = 실물 각도 + 이 값 (도; pan, lift, elbow, flex, roll, 그리퍼). 실물 영상에서 역추정 (models/real_match.json)
REAL_MATCH = json.loads((Path(__file__).resolve().parents[2] / "models" / "real_match.json").read_text(encoding="utf-8"))
JOINT_OFFSET_DEG = np.array(REAL_MATCH["joint_offset_deg"])
GRIP_CLOSED_SAFE = -0.1  # SO101LeaderMjConfig.gripper_closed_safe
JOINTS = ("drawer_lower_slide", "drawer_upper_slide", "bell_press")


def dataset_features() -> dict:
    names = [f"{j}.pos" for j in JOINT_NAMES]
    feats = {
        "action": {"dtype": "float32", "shape": (6,), "names": names},
        "observation.state": {"dtype": "float32", "shape": (6,), "names": names},
    }
    for key in CAMERAS:
        feats[f"observation.images.{key}"] = {"dtype": "video", "shape": (HEIGHT, WIDTH, 3),
                                              "names": ["height", "width", "channels"]}
    return feats


def to_normalized(q: np.ndarray) -> np.ndarray:
    return np.array([rad_to_normalized(j, v, GRIP_CLOSED_SAFE) for j, v in zip(JOINT_NAMES, q)], np.float32)


def match_cameras(model: mujoco.MjModel) -> None:
    """카메라를 실물 녹화 화면에 맞춘다 (models/real_match.json). 캘리 원본에서 조금 돌리고 옮긴다."""
    for name, c in REAL_MATCH.get("cameras", {}).items():
        i = model.camera(name).id
        v = np.radians(np.array(c["rotvec_deg"], float))
        a = np.linalg.norm(v)
        if a > 1e-9:
            dq, q = np.zeros(4), np.zeros(4)
            mujoco.mju_axisAngle2Quat(dq, v / a, a)
            mujoco.mju_mulQuat(q, model.cam_quat[i].copy(), dq)
            model.cam_quat[i] = q
        model.cam_pos[i] += np.array(c["pos"], float)


def to_degrees(q: np.ndarray) -> np.ndarray:
    """실물 LeRobot(use_degrees) 과 같은 단위: 팔은 도, 그리퍼는 0~100. 영점 차이는 JOINT_OFFSET_DEG 로 뺀다."""
    out = np.degrees(np.asarray(q, float)) - JOINT_OFFSET_DEG
    out[5] = rad_to_normalized(JOINT_NAMES[5], q[5], GRIP_CLOSED_SAFE)
    return out.astype(np.float32)


@dataclass
class EpisodeConfig:
    xml: Path
    randomize: Path
    fps: int = 20
    tasks: dict | None = None  # 작업 이름 -> 가중치
    start_mix: dict | None = None
    return_home: bool = True  # 끝나고 쉬는 자세로 돌아간다
    fixed_start: list | None = None  # 주면 시작 자세를 이 관절값(rad, 6 개)으로 고정 (start_mix 무시, start_mode="fixed")
    return_to: str = "real_end"  # 복귀 자세: real_end = 실물 끝 자세 분포에서 뽑기, start = 시작 자세 그대로
    cmd_delay_s: tuple = (0.07, 0.13)  # 명령이 서보에 늦게 전달되는 시간 (실물 지연 0.12~0.16 s 에 맞춤)
    noise_scale: float = 1.0
    settle_s: float = 0.5
    tail_s: tuple = (0.3, 0.8)
    encoder_threads: int = 2
    vcodec: str | None = None  # None = LeRobot 기본 (libsvtav1). h264 가 훨씬 빠르다
    render: bool = True


class Generator:
    """워커 하나가 들고 있는 생성기 (씬 팩토리를 한 번만 만든다)."""

    def __init__(self, cfg: EpisodeConfig):
        self.cfg = cfg
        self.factory = SceneFactory(cfg.xml, cfg.randomize)
        self.tasks = cfg.tasks or {name: 1.0 for name in TASKS}

    # ── 준비: 씬/작업/시작 자세/계획 ────────────────────────────────

    def prepare(self, rng: np.random.Generator, task_name: str | None = None):
        """계획까지 성공한 (ctx, task, segs, start_mode, q_start) 를 돌려준다. 실패 사유는 stats 에 센다."""
        names = list(self.tasks)
        w = np.array([self.tasks[n] for n in names], float)
        task_name = task_name or names[rng.choice(len(names), p=w / w.sum())]
        reasons: dict[str, int] = {}
        for _ in range(60):
            model = data = data0 = ctx = None
            gc.collect()  # 버린 씬(모델 하나 150 MB)을 바로 놓아준다
            self.factory.anchor_key = task_name  # 위치 고정 설정(anchor.layouts)이면 작업별 배치를 고른다
            model, data, info = self.factory.build(rng)
            ctx = Context(model, data, info, rng, self.cfg.fps)
            task = TASKS[task_name]()
            if not task.setup(ctx):
                reasons["setup"] = reasons.get("setup", 0) + 1
                continue
            data0 = copy.copy(data)
            exclude = {getattr(task, "obj", None), getattr(task, "container", None)} - {None}
            for _ in range(4):
                ctx.data = data = copy.copy(data0)
                if self.cfg.fixed_start is not None:
                    q0, mode = np.array(self.cfg.fixed_start, float), "fixed"
                    if ctx.robot_collides(q0, margin=0.0):  # 물체가 고정 자세의 팔과 겹치게 놓임 -> 씬을 다시
                        reasons["fixed_start_blocked"] = reasons.get("fixed_start_blocked", 0) + 1
                        break
                else:
                    q0, mode = start_pose.sample(ctx, self.cfg.start_mix, exclude)
                self._place_arm(ctx, q0)
                self._settle(ctx, self.cfg.settle_s)
                try:
                    segs = task.plan(ctx)
                    q_last = dry_run(ctx, segs, self.cfg.fps)
                    if self.cfg.return_home:
                        segs, q_end = self._with_return(ctx, segs, q_last, q0)
                        task.spec["return_q"] = q_end
                    return ctx, task, segs, mode, reasons
                except Infeasible as e:
                    ctx.held = None
                    key = re.sub(r"[\d.]+", "#", str(e))[:110]
                    reasons[key] = reasons.get(key, 0) + 1
        raise RuntimeError(f"{task_name}: 계획 가능한 씬을 찾지 못함 {reasons}")

    def _with_return(self, ctx: Context, segs: list, q_last: np.ndarray, q_start: np.ndarray):
        """끝난 자리에서 실물처럼 물러나 쉬는 자세로 돌아가는 구간을 붙인다 (return_to=start 면 시작 자세로)."""
        last = "복귀 자세 없음"
        for _ in range(1 if self.cfg.return_to == "start" else 8):
            if self.cfg.return_to == "start":
                q_end = np.array(q_start, float).copy()
            else:
                q_end = start_pose.real_pose(ctx, start_pose.REAL_END, JOINT_OFFSET_DEG)
            if q_end is None:
                break
            try:
                full = segs + return_segments(ctx, q_last, q_end)
                dry_run(ctx, full, self.cfg.fps)
                return full, q_end
            except Infeasible as e:
                last = str(e)
        raise Infeasible(f"복귀 경로 없음 ({last})")

    @staticmethod
    def _place_arm(ctx: Context, q: np.ndarray) -> None:
        d = ctx.data
        ctx.arm.set_q(d, q)
        d.qvel[ctx.arm.dadr] = 0
        d.ctrl[ctx.arm.act] = q
        mujoco.mj_forward(ctx.model, d)

    @staticmethod
    def _settle(ctx: Context, seconds: float) -> None:
        for _ in range(int(seconds / ctx.model.opt.timestep)):
            mujoco.mj_step(ctx.model, ctx.data)

    # ── 실행 + 저장 ──────────────────────────────────────────────────

    def run(self, seed: int, out_dir: Path, episode_id: str, task_name: str | None = None) -> dict:
        """에피소드 하나를 만들고 저장한다 -> meta (실패해도 meta 는 돌려준다. status 확인)."""
        t_start = time.perf_counter()
        rng = np.random.default_rng(seed)
        ctx, task, segs, mode, reasons = self.prepare(rng, task_name)
        t_plan = time.perf_counter() - t_start
        noise = JointNoise(rng, self.cfg.noise_scale)
        ex = Executor(ctx.arm, ctx.q(), self.cfg.fps, noise)
        ex.extend(segs)
        model, data = ctx.model, ctx.data
        steps = max(1, round(1.0 / self.cfg.fps / model.opt.timestep))
        delay = int(round(rng.uniform(*self.cfg.cmd_delay_s) * self.cfg.fps))
        queue = [ctx.q() for _ in range(delay)]
        tail = delay + int(rng.uniform(*self.cfg.tail_s) * self.cfg.fps)
        max_ticks = int(task.max_seconds * 1.6 * self.cfg.fps)

        ep_dir = out_dir / episode_id
        if ep_dir.exists():
            shutil.rmtree(ep_dir)
        dataset = None
        cams: dict[str, RealCamera] = {}
        if self.cfg.render:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset

            # streaming_encoding 은 쓰지 않는다: 시뮬레이션이 실시간보다 빨라 인코더 큐가 차면 LeRobot 이 프레임을
            # 조용히 버린다 (검증의 video_decodes 가 잡아냄). 이미지를 먼저 쓰고 save_episode 에서 인코딩한다.
            rgb = None
            if self.cfg.vcodec:
                from lerobot.configs.video import RGBEncoderConfig

                rgb = RGBEncoderConfig(vcodec=self.cfg.vcodec)
            dataset = LeRobotDataset.create(
                f"local/{episode_id}", self.cfg.fps, dataset_features(), root=ep_dir, robot_type="so101_mujoco",
                video_backend="pyav", image_writer_threads=2, encoder_threads=self.cfg.encoder_threads,
                rgb_encoder=rgb,
            )
            match_cameras(model)
            cams = {k: RealCamera(model, cam, calib) for k, (cam, calib) in CAMERAS.items()}

        phases: list[str] = []
        rec = {k: [] for k in ("t", "q", "cmd", "clean", "ee", "ee_R", "phase", "fixed", "moving", "arm", "pen")}
        poses = {n: [] for n in ctx.movable}
        quats = {n: [] for n in ctx.movable}
        joints = {j: [] for j in JOINTS if ctx.has_joint(j)}
        status, error = "ok", None
        try:
            tick = 0
            after = 0
            while tick < max_ticks:
                cmd, clean, phase, _ = ex.step()
                frame = None
                if dataset is not None:
                    # LeRobot 녹화 순서: 명령을 내리기 전의 관측 + 그 관측에서 내린 명령
                    frame = {"action": to_degrees(cmd), "observation.state": to_degrees(ctx.q()), "task": task.instruction}
                    for key, cam in cams.items():
                        frame[f"observation.images.{key}"] = cam.render(data)
                queue.append(cmd)
                data.ctrl[ctx.arm.act] = queue.pop(0)
                f = mv = a = 0
                pen = 0.0
                for _ in range(steps):
                    mujoco.mj_step(model, data)
                    cf, cm, ca, cp = ctx.contacts()
                    f, mv, a, pen = f | cf, mv | cm, a | ca, max(pen, cp)
                if phase not in phases:
                    phases.append(phase)
                q = ctx.q()
                ee, eR = ctx.arm.ee(data)
                for k, v in (("t", tick / self.cfg.fps), ("q", q), ("cmd", cmd), ("clean", clean), ("ee", ee),
                             ("ee_R", eR.reshape(-1)), ("phase", phases.index(phase)), ("fixed", f),
                             ("moving", mv), ("arm", a), ("pen", pen)):
                    rec[k].append(v)
                for n in ctx.movable:
                    p, qt = ctx.pose(n)
                    poses[n].append(p)
                    quats[n].append(qt)
                for j in joints:
                    joints[j].append(ctx.joint_q(j))
                if frame is not None:
                    dataset.add_frame(frame)
                tick += 1
                if ex.done:
                    after += 1
                    if after >= tail:
                        break
                if not np.isfinite(q).all():
                    status, error = "unstable", "NaN"
                    break
            if dataset is not None:
                dataset.save_episode(parallel_encoding=False)  # 워커가 이미 병렬이다
        except PlanError as e:
            status, error = "plan_error", str(e)
        finally:
            if dataset is not None:
                if status != "ok":
                    dataset.clear_episode_buffer()
                dataset.finalize()
            for cam in cams.values():
                cam.close()

        meta = {
            "episode_id": episode_id,
            "seed": int(seed),
            "status": status,
            "error": error,
            "task": task.name,
            "kind": task.kind or task.name,
            "instruction": task.instruction,
            "spec": _jsonable(task.spec),
            "start_mode": mode,
            "speed": speed(ctx),
            "noise": noise.params,
            "noise_scale": self.cfg.noise_scale,
            "fps": self.cfg.fps,
            "frames": len(rec["t"]),
            "max_seconds": task.max_seconds,
            "phases": phases,
            "groups": ctx.group_names,
            "movable": ctx.movable,
            "scene": _jsonable({"present": ctx.info.present, "props": ctx.info.props,
                                "drawer_open": ctx.info.drawer_open, "params": ctx.info.params}),
            "plan_rejects": reasons,
            "sim_warnings": {mujoco.mjtWarning(i).name: int(data.warning[i].number)
                             for i in range(int(mujoco.mjtWarning.mjNWARNING)) if data.warning[i].number},
            "time": {"plan_s": round(t_plan, 2), "total_s": round(time.perf_counter() - t_start, 2)},
        }
        if status == "ok":
            sim_dir = ep_dir / "sim"
            sim_dir.mkdir(parents=True, exist_ok=True)
            arrays = {k: np.asarray(v) for k, v in rec.items()}
            for k in ("fixed", "moving", "arm"):
                arrays[k] = arrays[k].astype(np.int64)
            for n in ctx.movable:
                arrays[f"pos__{n}"] = np.asarray(poses[n])
                arrays[f"quat__{n}"] = np.asarray(quats[n])
            for j, v in joints.items():
                arrays[f"jnt__{j}"] = np.asarray(v)
            np.savez_compressed(sim_dir / "trace.npz", **arrays)
            (sim_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        elif ep_dir.exists():
            shutil.rmtree(ep_dir)
        return meta


class _NoNoise:
    def step(self, dt, precise):
        return np.zeros(6)


def dry_run(ctx: Context, segs: list, fps: int, max_step: float = 0.13) -> np.ndarray:
    """계획을 운동학만으로 미리 돌려본다. IK 가 경로를 놓치거나 관절이 한 틱에 확 튀면 (해 갈래가 바뀜) Infeasible.

    max_step = 한 틱(1/fps 초) 동안 허용하는 관절 변화 (0.13 rad @20Hz = 2.6 rad/s).
    """
    ex = Executor(ctx.arm, ctx.q(), fps, _NoNoise())
    ex.extend(segs)
    prev = ex.q_cmd.copy()
    try:
        while not ex.done:
            _, q, phase, _ = ex.step()
            jump = np.abs(q[:5] - prev[:5]).max()
            if jump > max_step:
                raise Infeasible(f"관절이 튐 ({phase}, {jump:.2f} rad/틱)")
            prev = q
    except PlanError as e:
        raise Infeasible(str(e)) from e
    return ex.q_cmd.copy()


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x
