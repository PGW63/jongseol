"""시뮬레이션 closed-loop 평가: 학습한 정책을 MuJoCo 씬에서 직접 돌려 작업 성공률을 잰다.

오프라인 평가(eval_offline.py)는 녹화된 장면만 보고 동작을 맞히는지 본다. 여기서는 정책이 낸 동작으로 팔이 움직이고,
그 결과 화면을 다시 정책이 본다 (실제 로봇과 같은 루프). 실물 로봇 없이 '성공하는가' 를 볼 수 있는 유일한 방법.

    씬, 물체 배치, 시작 자세 : 데이터 생성과 같은 코드 (simulation/src/autogen). 같은 seed -> 모든 조건이 같은 씬
    시작 자세 3 종          : real (실물 시작 분포) / diverse (workspace, near_object, random) / fixed (실물 시작 평균 한 점)
    루프                    : 25 fps. 정책이 청크 50 개 (2 초) 를 내면 다 실행하고 다시 예측 (실물 배포와 같음)
                              명령 지연 0.07~0.13 s (데이터 생성과 같음)
    판정 (checks.py 와 같은 기준)
        물체 -> 용기 : reach (집게가 물체 4 cm 안) / grasp (두 조가 동시에 닿음) / lift (lift_min 이상 들림)
                       / success (용기 안, 테두리 아래, 손 뗌) 가 1 초 유지
        서랍 열기    : grasp (손잡이 두 조) / success (열림 >= open_min, 손 뗌)
        서랍 닫기    : success (열림 <= close_max, 손 뗌)
    시간 제한        : 작업 max_seconds (서랍 닫기 18 s 정도 ~ 물체 32 s)

python vla/eval_sim.py --conds real sim sim_real real+sim_narrow real+sim_diverse --trials 3
python vla/eval_sim.py --report                       # 표만 -> vla/results/sim_closed/summary.md
결과: vla/results/sim_closed/<조건>@<ckpt>/trials.jsonl, 영상: vla_runs/sim_eval/<조건>@<ckpt>/*.mp4
"""

import argparse
import gc
import json
import os
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "simulation" / "src"))
if not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")
from common import CONDITIONS, RENAME, RESULTS, RUNS, TASK_FIX  # noqa: E402

SIM_ROOT = HERE.parent / "simulation"
OUT = RESULTS / "sim_closed"
VID = RUNS / "sim_eval"
TASKS = ["open_the_drawer", "close_the_drawer", "sachet_to_tray", "pouch_to_tray", "stick_to_tray",
         "cream_to_tray", "eyedrop_to_tray", "tablet_to_cup"]
STARTS = {
    "real": {"real": 1.0},
    "diverse": {"workspace": 0.3, "near_object": 0.15, "random": 0.1},  # 학습 데이터의 비율 그대로
    "fixed": None,  # real_mean 한 점
}
FPS = 25
HOLD_S = 1.0  # 성공 상태가 이만큼 유지되면 끝
REACH_M = 0.04


# ── 씬 ───────────────────────────────────────────────────────────────

def make_case(task: str, start: str, trial: int, seed0: int):
    """(ctx, task 객체, 시작 방식, seed). 같은 인자면 같은 씬/시작 자세 (조건끼리 짝 비교)."""
    from autogen.episode import EpisodeConfig, Generator
    from autogen.start_pose import fixed_pose

    seed = zlib.crc32(f"{seed0}/{task}/{start}/{trial}".encode())
    cfg = EpisodeConfig(xml=SIM_ROOT / "models/scene/scene_trolley.xml", randomize=SIM_ROOT / "models/atomic_tasks.json",
                        fps=FPS, tasks={task: 1.0}, start_mix=STARTS[start],
                        fixed_start=fixed_pose("real_mean") if start == "fixed" else None, return_to="start")
    gen = Generator(cfg)
    rng = np.random.default_rng(seed)
    ctx, tobj, segs, mode, _ = gen.prepare(rng, task)
    return ctx, tobj, mode, seed, rng


def fingerprint(ctx) -> list[float]:
    v = list(ctx.q()) + [x for n in ctx.movable for x in ctx.pose(n)[0]]
    return [round(float(x), 4) for x in v]


# ── 정책 ─────────────────────────────────────────────────────────────

def load(cond: str, ckpt: str):
    import torch  # noqa: F401
    from eval_offline import load_policy

    pm = RUNS / cond / "checkpoints" / ckpt / "pretrained_model"
    cfg, policy, pre, post = load_policy(str(pm), "cuda")
    return policy, pre, post, int(cfg.n_action_steps)


def obs_from(ctx, cams: dict, instruction: str) -> tuple[dict, dict]:
    import torch
    from autogen.episode import to_degrees

    frames = {k: cam.render(ctx.data) for k, cam in cams.items()}
    obs = {"observation.state": torch.from_numpy(to_degrees(ctx.q()).copy())}
    for k, img in frames.items():
        key = RENAME.get(f"observation.images.{k}")
        if key:
            obs[key] = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    obs["task"] = instruction
    return obs, frames


def to_rad(a_deg: np.ndarray) -> np.ndarray:
    """정책 출력 (도, 그리퍼 0~100) -> 시뮬 관절 (rad). to_degrees 의 역."""
    from autogen.episode import GRIP_CLOSED_SAFE, JOINT_OFFSET_DEG
    from autogen.kinematics import ARM_RANGE
    from teleop.constants import JOINT_NAMES
    from teleop.mapping import normalized_to_rad

    q = np.radians(np.asarray(a_deg[:6], float) + JOINT_OFFSET_DEG)
    q[5] = normalized_to_rad(JOINT_NAMES[5], float(np.clip(a_deg[5], 0, 100)), GRIP_CLOSED_SAFE)
    lo = np.array([ARM_RANGE[j][0] for j in JOINT_NAMES])
    hi = np.array([ARM_RANGE[j][1] for j in JOINT_NAMES])
    return np.clip(q, lo, hi)


# ── 판정 ─────────────────────────────────────────────────────────────

class Judge:
    def __init__(self, ctx, tobj):
        self.ctx, self.spec = ctx, tobj.spec
        self.kind = tobj.kind or tobj.name
        g = ctx.group_names
        self.bit = lambda n: 1 << g.index(n) if n in g else 0
        self.stage = {"reach": False, "grasp": False, "lift": False, "place": False}
        self.touch_hist: list[bool] = []
        self.hold = 0
        self.arm_frames = 0
        self.t_success = None
        # 엉뚱한 물체: 목표가 아닌 움직이는 물체를 두 조로 잡은 적이 있나
        target = self.spec.get("object")
        self.others = {n: self.bit(n) for n in ctx.movable if n != target and n != self.spec.get("container")}
        self.wrong = set()
        if self.kind == "place_in":
            self.obj = self.spec["object"]
            self.z0 = ctx.pose(self.obj)[0][2]
            self.c0 = ctx.pose(self.spec["container"])[0][:2].copy()
        else:
            self.drawer0 = ctx.joint_q(self.spec["joint"])

    def update(self, t: float, fixed: int, moving: int, arm: int) -> bool:
        """한 틱 판정. 성공이 HOLD_S 동안 유지되면 True (끝)."""
        ctx, sp = self.ctx, self.spec
        self.arm_frames += int(arm != 0)
        for n, b in self.others.items():
            if fixed & b and moving & b:
                self.wrong.add(n)
        if self.kind == "place_in":
            tb = self.bit(self.obj)
            p, q = ctx.pose(self.obj)
            ee, _ = ctx.arm.ee(ctx.data)
            if np.linalg.norm(ee - p) < REACH_M:
                self.stage["reach"] = True
            both = bool(fixed & tb) and bool(moving & tb)
            self.stage["grasp"] |= both
            if p[2] - self.z0 >= sp["lift_min"]:
                self.stage["lift"] = True
            touching = bool((fixed | moving) & tb)
            cg = sp["container_geom"]
            center = np.array(cg["center"]) + (ctx.pose(sp["container"])[0][:2] - self.c0)
            from autogen.checks import _quat_mat

            p_end = p + _quat_mat(q) @ np.array(sp.get("center_local", [0.0, 0.0, 0.0]))
            rel = p_end[:2] - center
            c, s = np.cos(-cg["yaw"]), np.sin(-cg["yaw"])
            local = np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1]])
            inside = (np.linalg.norm(local) <= cg["radius"] + 0.004) if cg["shape"] == "circle" \
                else bool((np.abs(local) <= np.array(cg["half"]) + 0.004).all())
            placed = inside and p[2] < cg["rim_z"] + 0.02
            self.stage["place"] |= placed and self.stage["lift"]
            ok = placed and self.stage["lift"] and not touching
        else:
            db = self.bit(sp["drawer"])
            j = self.ctx.joint_q(sp["joint"])
            touching = bool((fixed | moving) & db)
            if touching:
                self.stage["reach"] = True
            if bool(fixed & db) and bool(moving & db):
                self.stage["grasp"] = True
            if self.kind == "open_drawer":
                moved = j >= sp["open_min"]
            else:
                moved = j <= sp["close_max"]
            self.stage["lift"] = self.stage["lift"] or abs(j - self.drawer0) > 0.02  # 서랍은 '움직였나'
            self.stage["place"] |= moved
            ok = moved and not touching
        self.hold = self.hold + 1 if ok else 0
        if self.hold == 1:
            self.t_success = t
        return self.hold >= int(HOLD_S * FPS)


# ── 한 판 ────────────────────────────────────────────────────────────

def run_trial(policy, pre, post, n_exec: int, task: str, start: str, trial: int, seed0: int, video: Path | None) -> dict:
    import cv2
    import mujoco
    import torch
    from autogen.episode import CAMERAS, match_cameras
    from teleop.real_camera import RealCamera

    t_wall = time.perf_counter()
    ctx, tobj, mode, seed, rng = make_case(task, start, trial, seed0)
    model, data = ctx.model, ctx.data
    match_cameras(model)
    cams = {k: RealCamera(model, cam, calib) for k, (cam, calib) in CAMERAS.items() if k in ("top", "wrist", "left")}
    instruction = TASK_FIX.get(tobj.instruction, tobj.instruction)
    judge = Judge(ctx, tobj)
    steps = max(1, round(1.0 / FPS / model.opt.timestep))
    delay = int(round(rng.uniform(0.07, 0.13) * FPS))
    queue = [ctx.q() for _ in range(delay)]
    limit = int(tobj.max_seconds * FPS)
    writer = None
    if video is not None:
        video.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (960, 240))
    chunk: list[np.ndarray] = []
    done, n_pred, tick = False, 0, 0
    q_start = ctx.q()
    fp0 = fingerprint(ctx)
    try:
        policy.reset()
        while tick < limit and not done:
            obs, frames = obs_from(ctx, cams, instruction)
            if not chunk:
                with torch.no_grad():
                    a = post(policy.predict_action_chunk(pre(obs))).squeeze(0).float().cpu().numpy()
                chunk = list(a[:n_exec])
                n_pred += 1
            cmd = to_rad(chunk.pop(0))
            if writer is not None:
                row = np.concatenate([cv2.resize(frames[k], (320, 240)) for k in ("top", "wrist", "left")], axis=1)
                cv2.putText(row, f"{tick / FPS:5.1f}s {''.join(k[0] if v else '.' for k, v in judge.stage.items())}",
                            (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                writer.write(cv2.cvtColor(row, cv2.COLOR_RGB2BGR))
            queue.append(cmd)
            data.ctrl[ctx.arm.act] = queue.pop(0)
            f = mv = ar = 0
            for _ in range(steps):
                mujoco.mj_step(model, data)
                cf, cm, ca, _ = ctx.contacts()
                f, mv, ar = f | cf, mv | cm, ar | ca
            tick += 1
            if not np.isfinite(ctx.q()).all():
                break
            done = judge.update(tick / FPS, f, mv, ar)
    finally:
        if writer is not None:
            writer.release()
        for c in cams.values():
            c.close()
    res = {
        "task": task, "start": start, "trial": trial, "seed": int(seed), "start_mode": mode,
        "success": bool(done), "t_success": judge.t_success if done else None, "seconds": tick / FPS,
        **{k: bool(v) for k, v in judge.stage.items()}, "arm_contact_frames": judge.arm_frames,
        "wrong_object": sorted(judge.wrong),
        "start_q": [round(float(x), 4) for x in q_start], "fingerprint": fp0,
        "chunks": n_pred, "wall_s": round(time.perf_counter() - t_wall, 1),
    }
    del ctx, model, data
    gc.collect()
    return res


# ── 표 ───────────────────────────────────────────────────────────────

def report(ckpt: str) -> str:
    rows = {}
    for d in sorted(OUT.glob(f"*@{ckpt}")):
        f = d / "trials.jsonl"
        if f.exists():
            rows[d.name.split("@")[0]] = [json.loads(x) for x in f.read_text().splitlines()]
    if not rows:
        return "결과 없음"
    order = [c for c in CONDITIONS if c in rows] + [c for c in rows if c not in CONDITIONS]
    starts = [s for s in STARTS if any(r["start"] == s for rs in rows.values() for r in rs)]
    tasks = [t for t in TASKS if any(r["task"] == t for rs in rows.values() for r in rs)]

    def pct(rs, key="success"):
        return f"{100 * np.mean([r[key] for r in rs]):3.0f}%" if rs else "  - "

    L = [f"# 시뮬 closed-loop 성공률 (checkpoint {ckpt})", "",
         "같은 씬/시작 자세를 모든 조건에 똑같이 준다 (seed 고정). n = 조건마다 시행 수.", "",
         "## 시작 자세별 성공률", "",
         "| 조건 | " + " | ".join(starts) + " | 전체 |", "|---" * (len(starts) + 2) + "|"]
    for c in order:
        rs = rows[c]
        L.append(f"| {c} | " + " | ".join(f"{pct([r for r in rs if r['start'] == s])} (n={sum(r['start'] == s for r in rs)})"
                                         for s in starts) + f" | {pct(rs)} |")
    L += ["", "## 단계별 도달률 (전체 시작 자세)", "", "reach = 물체에 닿을 만큼 접근, grasp = 두 조로 잡음, lift = 들어 올림 (서랍은 움직임), place = 목표에 놓음",
          "wrong = 목표가 아닌 물체를 잡은 적 있음 (문장/물체 구분 실패)",
          "", "| 조건 | reach | grasp | lift | place | success | wrong | 팔 충돌 프레임 평균 |", "|---|---|---|---|---|---|---|---|"]
    for c in order:
        rs = rows[c]
        L.append(f"| {c} | " + " | ".join(pct(rs, k) for k in ("reach", "grasp", "lift", "place", "success"))
                 + f" | {100 * np.mean([bool(r.get('wrong_object')) for r in rs]):3.0f}%"
                 + f" | {np.mean([r['arm_contact_frames'] for r in rs]):.1f} |")
    L += ["", "## 작업별 성공률 (전체 시작 자세)", "", "| 조건 | " + " | ".join(tasks) + " |", "|---" * (len(tasks) + 1) + "|"]
    for c in order:
        L.append(f"| {c} | " + " | ".join(pct([r for r in rows[c] if r["task"] == t]) for t in tasks) + " |")
    # 짝 비교가 맞는지: 같은 (작업, 시작, 시행) 의 씬 지문이 조건끼리 같은가
    fp = defaultdict(set)
    for rs in rows.values():
        for r in rs:
            fp[(r["task"], r["start"], r["trial"])].add(json.dumps(r["fingerprint"]))
    bad = sum(len(v) > 1 for v in fp.values())
    L += ["", f"씬 일치 확인: {len(fp) - bad}/{len(fp)} 케이스가 모든 조건에서 같은 씬" + ("" if not bad else " (!! 다른 씬 있음)")]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conds", nargs="+", default=["real", "sim", "sim_real", "real+sim_narrow", "real+sim_diverse"])
    ap.add_argument("--ckpt", default="last")
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--starts", nargs="+", default=list(STARTS), choices=list(STARTS))
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--videos", type=int, default=1, help="(작업, 시작) 마다 영상으로 남길 시행 수")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if not args.report:
        import torch

        cases = [(t, s, i) for i in range(args.trials) for s in args.starts for t in args.tasks]
        for cond in args.conds:
            out = OUT / f"{cond}@{args.ckpt}" / "trials.jsonl"
            out.parent.mkdir(parents=True, exist_ok=True)
            done = {(r["task"], r["start"], r["trial"]) for r in map(json.loads, out.read_text().splitlines())} \
                if out.exists() else set()
            todo = [c for c in cases if c not in done]
            if not todo:
                continue
            policy, pre, post, n_exec = load(cond, args.ckpt)
            print(f"[{cond}] {len(todo)} 판 (n_action_steps={n_exec})", flush=True)
            for task, start, trial in todo:
                vid = VID / f"{cond}@{args.ckpt}" / f"{task}_{start}_{trial}.mp4" if trial < args.videos else None
                try:
                    r = run_trial(policy, pre, post, n_exec, task, start, trial, args.seed, vid)
                except RuntimeError as e:  # 씬을 못 만듦 (계획 불가) -> 모든 조건에서 똑같이 빠진다
                    print(f"  skip {task} {start} {trial}: {e}", flush=True)
                    continue
                with out.open("a") as fh:
                    fh.write(json.dumps(r) + "\n")
                print(f"  {task:17s} {start:7s} #{trial} {'OK ' if r['success'] else 'no '} "
                      f"{''.join(k[0] if r[k] else '.' for k in ('reach', 'grasp', 'lift', 'place'))} "
                      f"{r['seconds']:5.1f}s wrong={r['wrong_object']} (wall {r['wall_s']}s)", flush=True)
            del policy, pre, post
            gc.collect()
            torch.cuda.empty_cache()
    md = report(args.ckpt)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"summary@{args.ckpt}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
