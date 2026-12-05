"""저장된 에피소드 하나를 검증한다 (CI 처럼 에피소드가 저장될 때마다 돈다).

두 종류
    sim  : sim/trace.npz + sim/meta.json 으로 작업을 제대로 했는지 (시뮬레이션 없이 기록만으로 판정)
           - grasped_in_time   : 정해진 시간 안에 두 조가 모두 물체에 닿았는가 (잡았는가)
           - grasp_stable      : 들고 있는 동안 계속 두 조로 쥐고 있었고, 손 안에서 미끄러지지 않았는가 (제대로 집었는가)
           - lifted            : 실제로 들어 올렸는가
           - transported       : 목표 자리/용기 안에 놓였는가, 똑바로 섰는가, 놓은 뒤 손을 뗐는가 (제대로 옮겼는가)
           - drawer/bell 작업  : 열림/닫힘 정도, 벨이 눌렸는가
           - 공통             : 시뮬레이션 안정, 시간 제한, 팔 충돌, 다른 물체 건드림, 관절 한계, 명령 속도
    data : 저장된 LeRobot 데이터셋이 멀쩡한가
           - 메타데이터/프레임 수, 비디오 디코딩 (해상도, 첫/중간/끝 프레임), 이미지가 비어 있지 않은가,
             timestamp 간격, action/state 범위, action 과 state 의 대응, task 문자열

결과는 <에피소드>/report.json 에 쓰고 dict 로도 돌려준다.
"""

import json
import time
from pathlib import Path

import numpy as np

from autogen.kinematics import ARM_RANGE
from teleop.constants import JOINT_NAMES

# 기본 기준값. --thresholds JSON 으로 덮어쓸 수 있다
DEFAULTS = {
    "max_arm_contact_frames": 2,  # 집게 말고 팔 링크가 물체/트롤리에 닿은 프레임 수
    "max_penetration": 0.012,  # m
    "others_move": 0.02,  # 대상이 아닌 물체가 움직여도 되는 거리 (m)
    "others_rot_deg": 12.0,
    "container_move": 0.03,
    "roll_over_deg": 1.0,
    "max_cmd_speed": 4.0,  # rad/s, 팔 관절 명령 속도
    "grasp_hold_ratio": 0.9,  # 들고 옮기는 동안 두 조가 닿아 있어야 하는 비율
    "slip": 0.015,  # 손 기준 물체 위치가 변해도 되는 양 (m)
    "release_frames": 4,  # 끝에서 이만큼은 집게가 물체에서 떨어져 있어야 한다
    "rest_speed": 0.03,  # 끝에서 물체 속도 (m/s)
    "return_err": 0.12,  # rad, 복귀 자세 오차
    "min_image_std": 4.0,
    "max_action_state_gap": 20.0,  # 팔 관절 action-state 평균 차이 (도)
}


class Report:
    def __init__(self):
        self.checks: list[dict] = []

    def add(self, name: str, passed: bool, value=None, limit=None, msg: str = "") -> bool:
        v = value.item() if isinstance(value, np.generic) else value
        self.checks.append({"name": name, "passed": bool(passed), "value": v, "limit": limit, "msg": msg})
        return bool(passed)

    @property
    def passed(self) -> bool:
        return all(c["passed"] for c in self.checks)

    @property
    def failed(self) -> list[str]:
        return [c["name"] for c in self.checks if not c["passed"]]


def _quat_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _angle(q0: np.ndarray, q1: np.ndarray) -> float:
    d = abs(float(np.dot(q0, q1)))
    return float(np.degrees(2 * np.arccos(min(1.0, d))))


def _tilt_deg(q: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(_quat_mat(q)[2, 2], -1, 1))))


# ── 시뮬레이션 기록 검사 ─────────────────────────────────────────────


def check_sim(tr: dict, meta: dict, th: dict, rep: Report) -> dict:
    fps = meta["fps"]
    T = len(tr["t"])
    groups = meta["groups"]
    spec = meta["spec"]
    task = meta.get("kind") or meta["task"]
    phases = meta["phases"]
    phase = np.array([phases[i] for i in tr["phase"]])
    summary: dict = {}

    def bit(name: str) -> int:
        return 1 << groups.index(name) if name in groups else 0

    # 공통
    rep.add("sim_stable", np.isfinite(tr["q"]).all() and not meta.get("sim_warnings"),
            meta.get("sim_warnings") or None, None, "NaN 또는 MuJoCo 불안정 경고")
    dur = T / fps
    rep.add("time_limit", dur <= meta["max_seconds"], round(dur, 2), meta["max_seconds"], "에피소드 길이 (s)")
    arm_hit = tr["arm"] != 0
    arm_frames = int(arm_hit.sum())
    mask = int(np.bitwise_or.reduce(tr["arm"])) if T else 0
    detail = {"frames": arm_frames, "with": [g for i, g in enumerate(groups) if mask >> i & 1],
              "phases": sorted(set(phase[arm_hit]))} if arm_frames else 0
    rep.add("no_arm_collision", arm_frames <= th["max_arm_contact_frames"], detail, th["max_arm_contact_frames"],
            "집게가 아닌 팔 링크가 무언가에 닿은 프레임 수")
    pen = float(tr["pen"].max())
    rep.add("penetration", pen <= th["max_penetration"], round(pen, 4), th["max_penetration"], "최대 관통 깊이 (m)")
    lo = np.array([ARM_RANGE[j][0] for j in JOINT_NAMES])
    hi = np.array([ARM_RANGE[j][1] for j in JOINT_NAMES])
    in_range = bool(((tr["cmd"] >= lo - 1e-6) & (tr["cmd"] <= hi + 1e-6)).all())
    rep.add("joint_limits", in_range, None, None, "명령이 관절 범위 안")
    over = float(np.degrees(max((lo[4] - tr["q"][:, 4]).max(), (tr["q"][:, 4] - hi[4]).max())))
    rep.add("wrist_roll_limit", over <= th["roll_over_deg"], round(over, 2), th["roll_over_deg"], "실제 손목 회전이 제한(정면 ±70도)을 넘은 각 (도)")
    if T > 1:
        dq = np.abs(np.diff(tr["cmd"][:, :5], axis=0)) * fps
        k, j = np.unravel_index(np.argmax(dq), dq.shape)
        v = float(dq[k, j])
        detail = {"rad_s": round(v, 2), "joint": JOINT_NAMES[j], "phase": str(phase[k + 1])}
    else:
        v, detail = 0.0, None
    rep.add("cmd_speed", v <= th["max_cmd_speed"], detail, th["max_cmd_speed"], "팔 관절 명령 최대 속도 (rad/s)")

    if "return_q" in spec:
        err = float(np.abs(tr["q"][-1, :5] - np.array(spec["return_q"])[:5]).max())
        rep.add("returned", err <= th["return_err"], round(err, 3), th["return_err"], "끝에서 복귀 자세와의 관절 차이 (rad)")

    target = spec.get("object")
    container = spec.get("container")
    # 다른 물체를 건드리지 않았는가
    moved = {}
    for n in meta["movable"]:
        if n in (target,):
            continue
        p, q = tr[f"pos__{n}"], tr[f"quat__{n}"]
        dist = float(np.linalg.norm(p[-1] - p[0]))
        rot = _angle(q[0], q[-1])
        lim = th["container_move"] if n == container else th["others_move"]
        if dist > lim or rot > th["others_rot_deg"]:
            moved[n] = [round(dist, 3), round(rot, 1)]
    rep.add("others_undisturbed", not moved, moved or None, th["others_move"], "대상이 아닌 물체의 이동 (m, 도)")

    # 물체 작업
    if task in ("pick", "pick_place", "place_in"):
        tb = bit(target)
        both = ((tr["fixed"] & tb) != 0) & ((tr["moving"] & tb) != 0)
        t_grasp = float(tr["t"][np.argmax(both)]) if both.any() else None
        rep.add("grasped_in_time", t_grasp is not None and t_grasp <= spec["grasp_deadline"], t_grasp,
                spec["grasp_deadline"], "두 조가 처음으로 물체에 닿은 시각 (s)")
        summary["grasp_t"] = t_grasp

        carry = np.isin(phase, ["lift", "hold_up", "transport"])
        # lift 시작 직후 몇 틱은 그리퍼가 자리 잡는 중이라 뺀다
        idx = np.where(carry)[0]
        idx = idx[min(len(idx), 3):]
        ratio = float(both[idx].mean()) if len(idx) else 0.0
        p_obj = tr[f"pos__{target}"]
        ee = tr["ee"]
        R = tr["ee_R"].reshape(-1, 3, 3)
        if len(idx):
            rel = np.einsum("tji,tj->ti", R[idx], p_obj[idx] - ee[idx])
            slip = float(np.linalg.norm(rel - rel[0], axis=1).max())
        else:
            slip = np.inf
        rep.add("grasp_stable", ratio >= th["grasp_hold_ratio"] and slip <= th["slip"],
                {"hold_ratio": round(ratio, 3), "slip_m": round(slip, 4) if np.isfinite(slip) else None},
                {"hold_ratio": th["grasp_hold_ratio"], "slip_m": th["slip"]}, "들고 있는 동안 두 조 접촉 비율, 손 안 미끄러짐")
        z0 = p_obj[0, 2]
        if task == "pick":
            z_end = float(p_obj[-1, 2] - z0)
            rep.add("lifted", z_end >= spec["lift_min"] and both[-th["release_frames"]:].all(), round(z_end, 3),
                    spec["lift_min"], "끝에서 들려 있는 높이 (m), 쥐고 있어야 함")
        else:
            lifted = float((p_obj[idx, 2] - z0).max()) if len(idx) else 0.0
            rep.add("lifted", lifted >= spec["lift_min"], round(lifted, 3), spec["lift_min"], "옮기는 중 최대 높이 (m)")
            touching = ((tr["fixed"] | tr["moving"]) & tb) != 0
            k = th["release_frames"]
            speed = float(np.linalg.norm(p_obj[-1] - p_obj[-min(T, 5)]) / (min(T, 5) / fps))
            released = not touching[-k:].any()
            if task == "pick_place":
                err = float(np.linalg.norm(p_obj[-1, :2] - np.array(spec["target"])))
                tilt = _tilt_deg(tr[f"quat__{target}"][-1])
                ok = err <= spec["place_tol"] and tilt <= spec["upright_deg"] and released and speed <= th["rest_speed"]
                rep.add("transported", ok, {"err_m": round(err, 4), "tilt_deg": round(tilt, 1), "released": released,
                                             "end_speed": round(speed, 3)},
                        {"err_m": spec["place_tol"], "tilt_deg": spec["upright_deg"], "end_speed": th["rest_speed"]},
                        "목표 자리와의 거리, 기울기, 손을 뗐는가, 멈췄는가")
                summary["place_err"] = err
            else:
                cg = spec["container_geom"]
                pc = tr[f"pos__{container}"][-1] if f"pos__{container}" in tr else None
                # 용기가 조금 밀렸을 수 있으므로 끝 자세 기준으로 다시 계산
                center = np.array(cg["center"]) + ((pc[:2] - tr[f"pos__{container}"][0][:2]) if pc is not None else 0)
                p_end = p_obj[-1] + _quat_mat(tr[f"quat__{target}"][-1]) @ np.array(spec.get("center_local", [0.0, 0.0, 0.0]))
                rel = p_end[:2] - center
                c, s = np.cos(-cg["yaw"]), np.sin(-cg["yaw"])
                local = np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1]])
                if cg["shape"] == "circle":
                    inside = float(np.linalg.norm(local)) <= cg["radius"] + 0.004
                else:
                    inside = bool((np.abs(local) <= np.array(cg["half"]) + 0.004).all())
                below_rim = float(p_obj[-1, 2]) < cg["rim_z"] + 0.02
                ok = inside and below_rim and released
                rep.add("transported", ok, {"inside": inside, "below_rim": below_rim, "released": released,
                                             "offset_m": round(float(np.linalg.norm(local)), 4)}, None,
                        "용기 안에 들어갔는가, 손을 뗐는가")
                summary["place_err"] = float(np.linalg.norm(local))

    elif task in ("open_drawer", "close_drawer"):
        j = tr[f"jnt__{spec['joint']}"]
        db = bit(spec["drawer"])
        if task == "open_drawer":
            both = ((tr["fixed"] & db) != 0) & ((tr["moving"] & db) != 0)
            t_grasp = float(tr["t"][np.argmax(both)]) if both.any() else None
            rep.add("grasped_in_time", t_grasp is not None and t_grasp <= spec["grasp_deadline"], t_grasp,
                    spec["grasp_deadline"], "두 조가 처음으로 손잡이에 닿은 시각 (s)")
            rep.add("drawer_opened", float(j[-1]) >= spec["open_min"], round(float(j[-1]), 3), spec["open_min"],
                    "끝에서 서랍 열림 (m)")
            summary["grasp_t"] = t_grasp
        else:
            rep.add("drawer_closed", float(j[-1]) <= spec["close_max"], round(float(j[-1]), 3), spec["close_max"],
                    "끝에서 서랍 열림 (m)")
        touching = ((tr["fixed"] | tr["moving"]) & db) != 0
        rep.add("released", not touching[-th["release_frames"]:].any(), None, None, "끝에서 서랍에서 손을 뗐는가")
        summary["drawer_end"] = float(j[-1])

    elif task == "press_bell":
        b = tr["jnt__bell_press"]
        k = int(np.argmin(b))
        rep.add("bell_pressed", -float(b[k]) >= spec["press_min"] and tr["t"][k] <= spec["deadline"],
                {"depth_m": round(-float(b[k]), 4), "t": float(tr["t"][k])}, {"depth_m": spec["press_min"],
                                                                                "t": spec["deadline"]},
                "벨이 눌린 깊이와 시각")
        rep.add("released", float(b[-1]) > -0.0015, round(float(b[-1]), 4), -0.0015, "끝에서 벨이 다시 올라왔는가")
    return summary


# ── 저장된 데이터 검사 ───────────────────────────────────────────────


def check_data(ep_dir: Path, meta: dict, th: dict, rep: Report) -> None:
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        ds = LeRobotDataset(f"local/{meta['episode_id']}", root=ep_dir, video_backend="pyav")
    except Exception as e:  # noqa: BLE001
        rep.add("dataset_loads", False, None, None, f"{type(e).__name__}: {e}")
        return
    n = len(ds)
    rep.add("dataset_loads", ds.meta.total_episodes == 1 and n == meta["frames"], {"episodes": ds.meta.total_episodes,
                                                                                    "frames": n}, meta["frames"],
            "에피소드 1개, 프레임 수가 기록과 같아야 함")
    if n == 0:
        return
    hf = ds.hf_dataset.with_format("numpy")
    act = np.stack(hf["action"])
    st = np.stack(hf["observation.state"])
    ts = np.asarray(hf["timestamp"], float)
    finite = np.isfinite(act).all() and np.isfinite(st).all()
    arm_ok = (np.abs(act[:, :5]) <= 170).all() and (np.abs(st[:, :5]) <= 175).all()
    grip_ok = ((act[:, 5] >= -10) & (act[:, 5] <= 110)).all() and ((st[:, 5] >= -15) & (st[:, 5] <= 115)).all()
    rep.add("action_state_range", bool(finite and arm_ok and grip_ok), None, None,
            "action/state 가 유한하고 범위 안 (팔 ±170 도, 그리퍼 0~100)")
    gap = float(np.abs(act[:, :5] - st[:, :5]).mean())
    rep.add("action_state_consistent", gap <= th["max_action_state_gap"], round(gap, 2), th["max_action_state_gap"],
            "팔 관절 action 과 state 의 평균 차이 (도)")
    dts = np.diff(ts)
    rep.add("timestamps", bool(len(dts) == 0 or (np.abs(dts - 1 / meta["fps"]) < 1e-3).all()), None, None,
            f"timestamp 간격이 1/{meta['fps']} s")
    tasks = set(ds.meta.tasks.index) if hasattr(ds.meta.tasks, "index") else set()
    rep.add("task_string", meta["instruction"] in tasks, list(tasks)[:2], meta["instruction"], "task 문자열")
    stds = {}
    shapes_ok = True
    try:
        for i in sorted({0, n // 2, n - 1}):
            item = ds[i]
            for key in ds.meta.video_keys:
                img = item[key]  # (C, H, W) float 0~1
                shapes_ok &= tuple(img.shape) == (3, 480, 640)
                stds.setdefault(key, []).append(float(img.float().std() * 255))
        rep.add("video_decodes", shapes_ok, None, None, "첫/중간/끝 프레임 디코딩, 480x640")
        worst = min(min(v) for v in stds.values())
        rep.add("images_not_blank", worst >= th["min_image_std"], round(worst, 1), th["min_image_std"],
                "프레임 밝기 표준편차 (검은/단색 화면 거르기)")
    except Exception as e:  # noqa: BLE001
        rep.add("video_decodes", False, None, None, f"{type(e).__name__}: {e}")


# ── 진입점 ──────────────────────────────────────────────────────────


def validate(ep_dir: Path, thresholds: dict | None = None, data: bool = True) -> dict:
    t0 = time.perf_counter()
    ep_dir = Path(ep_dir)
    th = {**DEFAULTS, **(thresholds or {})}
    rep = Report()
    meta = json.loads((ep_dir / "sim" / "meta.json").read_text(encoding="utf-8"))
    with np.load(ep_dir / "sim" / "trace.npz") as z:
        tr = {k: z[k] for k in z.files}
    summary = check_sim(tr, meta, th, rep)
    if data:
        check_data(ep_dir, meta, th, rep)
    out = {
        "episode_id": meta["episode_id"],
        "task": meta["task"],
        "instruction": meta["instruction"],
        "start_mode": meta["start_mode"],
        "frames": meta["frames"],
        "passed": rep.passed,
        "failed": rep.failed,
        "summary": summary,
        "checks": rep.checks,
        "validated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "validate_s": round(time.perf_counter() - t0, 2),
    }
    (ep_dir / "report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return out
