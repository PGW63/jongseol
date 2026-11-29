"""에피소드 하나: 씬 만들기 -> 작업/시작 자세 고르기 -> 전문가 실행 -> LeRobot 데이터셋 + 시뮬레이션 기록 저장.

에피소드마다 독립된 작은 LeRobot 데이터셋(<work>/episodes/<id>/)으로 저장하고 바로 finalize 한다.
그래야 저장 직후 다른 프로세스(검증기)가 안전하게 읽을 수 있다 (LeRobot v3 는 finalize 전까지 parquet 을 열어 둔다).
검증을 통과한 것만 나중에 merge 로 하나의 데이터셋으로 합친다 (비디오는 재인코딩 없이 이어 붙인다).

    <work>/episodes/<id>/            LeRobot 데이터셋 (에피소드 1개)
    <work>/episodes/<id>/sim/trace.npz   매 틱 시뮬레이션 상태 (관절, 물체 자세, 접촉 ...) - 검증용
    <work>/episodes/<id>/sim/meta.json   작업, 지시문, 씬/노이즈/시작 자세 파라미터
"""

import copy
import json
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
from autogen.tasks import TASKS, Infeasible, speed
from teleop.constants import JOINT_NAMES
from teleop.mapping import rad_to_normalized

CAMERAS = {"top": "corner", "wrist": "so101_wrist_cam"}  # data_mj.py 와 같게
WIDTH, HEIGHT = 640, 480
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


@dataclass
class EpisodeConfig:
    xml: Path
    randomize: Path
    fps: int = 20
    tasks: dict | None = None  # 작업 이름 -> 가중치
    start_mix: dict | None = None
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
        for _ in range(40):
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
                q0, mode = start_pose.sample(ctx, self.cfg.start_mix, exclude)
                self._place_arm(ctx, q0)
                self._settle(ctx, self.cfg.settle_s)
                try:
                    segs = task.plan(ctx)
                    dry_run(ctx, segs, self.cfg.fps)
                    return ctx, task, segs, mode, reasons
                except Infeasible as e:
                    key = str(e).split(" (")[0][:40]
                    reasons[key] = reasons.get(key, 0) + 1
        raise RuntimeError(f"{task_name}: 계획 가능한 씬을 찾지 못함 {reasons}")

    @staticmethod
    def _place_arm(ctx: Context, q: np.ndarray) -> None:
        d = ctx.data
        d.qpos[ctx.arm.qadr] = q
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
        tail = int(rng.uniform(*self.cfg.tail_s) * self.cfg.fps)
        max_ticks = int(task.max_seconds * 1.6 * self.cfg.fps)

        ep_dir = out_dir / episode_id
        if ep_dir.exists():
            shutil.rmtree(ep_dir)
        dataset = None
        renderer = None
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
            renderer = mujoco.Renderer(model, HEIGHT, WIDTH)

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
                data.ctrl[ctx.arm.act] = cmd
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
                if dataset is not None:
                    frame = {"action": to_normalized(cmd), "observation.state": to_normalized(q), "task": task.instruction}
                    for key, cam in CAMERAS.items():
                        renderer.update_scene(data, camera=cam)
                        frame[f"observation.images.{key}"] = renderer.render()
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
            if renderer is not None:
                renderer.close()

        meta = {
            "episode_id": episode_id,
            "seed": int(seed),
            "status": status,
            "error": error,
            "task": task.name,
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


def dry_run(ctx: Context, segs: list, fps: int, max_step: float = 0.13) -> None:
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
