"""원자 작업의 시작 자세를 크게 흩뜨린다.

원자 작업 데이터는 "앞 작업이 어디서 끝났든" 이어서 할 수 있어야 하므로, 시작 자세를 섞어 뽑는다.
    random      : 관절 공간에서 무작위 (끝점이 트롤리 위 적당한 높이에 있고 아무것과도 안 닿는 자세)
    near_object : 다른 물체 근처 (방금 그 물체를 다루고 끝난 것처럼). 그리퍼도 열림/닫힘 무작위
    real        : 실물 데이터의 시작 자세 분포
    workspace   : 작업 공간에서 고르게 (어깨 기준 방향, 거리, 높이, 손 기울기, 손목 회전을 각각 균등하게)
    home        : 작업 준비 자세 + 잡음
    rest        : 접힌 휴식 자세 + 잡음 (리더암을 내려놓은 상태)
"""

import numpy as np

from autogen.context import Context
from autogen.kinematics import GRIP_CLOSED, tilted
from autogen.scene import SHOULDER_XY, TABLE_Z

HOME_Q = np.array([0.0, -1.0, 1.0, 0.8, 0.0, 0.3])
REST_Q = np.array([0.0, -1.65, 1.55, 1.2, 0.0, 0.0])
DEFAULT_MIX = {"real": 0.45, "workspace": 0.3, "near_object": 0.15, "random": 0.1}
# Gom-sy 실물 데이터 6 개의 시작/끝 자세 (실물 관절 좌표, 도 / 그리퍼 0~100): 평균, 표준편차
REAL_START = (np.array([-13, -67, 33, 67, 10, 35.0]), np.array([17, 22, 24, 22, 11, 30.0]))
REAL_END = (np.array([-17, -62, 31, 66, 12, 30.0]), np.array([18, 26, 29, 21, 12, 29.0]))


def fixed_pose(name: str) -> list[float]:
    """고정 시작 자세 이름 -> 시뮬 관절값 (rad). real_mean = 실물 데이터 시작 자세 평균."""
    if name == "rest":
        return REST_Q.tolist()
    if name == "home":
        return HOME_Q.tolist()
    if name == "real_mean":
        from autogen.episode import JOINT_OFFSET_DEG
        from teleop.mapping import normalized_to_rad

        q = np.radians(REAL_START[0] + JOINT_OFFSET_DEG)
        q[5] = normalized_to_rad("gripper", float(REAL_START[0][5]), -0.1)
        return q.tolist()
    raise ValueError(f"알 수 없는 고정 자세: {name} (rest, home, real_mean)")


def _ok(ctx: Context, q: np.ndarray, min_z: float = TABLE_Z + 0.05) -> bool:
    p, _ = ctx.arm.fk(q)
    if not (-0.05 < p[0] < 0.6 and -0.1 < p[1] < 0.55 and min_z < p[2] < TABLE_Z + 0.42):
        return False
    return not ctx.robot_collides(q, margin=0.0)


def real_pose(ctx: Context, dist: tuple, offset_deg: np.ndarray, tries: int = 60) -> np.ndarray | None:
    """실물 자세 분포에서 하나 (충돌 없는 것)."""
    from teleop.mapping import normalized_to_rad

    for _ in range(tries):
        v = ctx.rng.normal(dist[0], dist[1])
        q = np.radians(v + offset_deg)
        q[5] = normalized_to_rad("gripper", float(np.clip(v[5], 2, 80)), -0.1)
        q = ctx.arm.clip(q)
        if _ok(ctx, q, min_z=TABLE_Z + 0.05):
            return q
    return None


def sample(ctx: Context, mix: dict | None = None, exclude: set[str] = frozenset()) -> tuple[np.ndarray, str]:
    mix = mix or DEFAULT_MIX
    modes = list(mix)
    p = np.array([mix[k] for k in modes], float)
    rng = ctx.rng
    for _ in range(10):
        mode = modes[rng.choice(len(modes), p=p / p.sum())]
        q = _sample_mode(ctx, mode, exclude)
        if q is not None:
            return q, mode
    return HOME_Q.copy(), "home"


def _sample_mode(ctx: Context, mode: str, exclude: set[str]) -> np.ndarray | None:
    rng, arm = ctx.rng, ctx.arm
    if mode == "real":
        from autogen.episode import JOINT_OFFSET_DEG

        return real_pose(ctx, REAL_START, JOINT_OFFSET_DEG)
    grip = float(rng.choice([GRIP_CLOSED, rng.uniform(0.0, 1.2)]))
    if mode in ("home", "rest"):
        base = HOME_Q if mode == "home" else REST_Q
        for _ in range(30):
            q = base + rng.normal(0, [0.25, 0.12, 0.12, 0.2, 0.4, 0.0])
            q[5] = grip
            q = arm.clip(q)
            if _ok(ctx, q, min_z=TABLE_Z + 0.03):
                return q
        return None
    if mode == "workspace":
        for _ in range(60):
            phi, r = rng.uniform(-1.05, 1.5), rng.uniform(0.12, 0.38)
            target = np.array([*(SHOULDER_XY + r * np.array([np.cos(phi), np.sin(phi)])), TABLE_Z + rng.uniform(0.06, 0.36)])
            R = tilted(phi + np.pi / 2 + rng.uniform(-1.4, 1.4), np.radians(rng.uniform(0, 85)), phi)
            q0 = HOME_Q.copy()
            q0[5] = grip
            q, pe, _ = arm.ik_multi(q0, target, R, rng, seeds=2)
            q[5] = grip
            if pe < 0.02 and _ok(ctx, q):
                return q
        return None
    if mode == "random":
        lo = np.array([-1.5, -1.5, -1.0, -1.2, -2.0])
        hi = np.array([1.5, 0.8, 1.6, 1.6, 2.0])
        lo, hi = np.maximum(lo, arm.lo[:5]), np.minimum(hi, arm.hi[:5])
        for _ in range(200):
            q = np.append(rng.uniform(lo, hi), grip)
            if _ok(ctx, q):
                return q
        return None
    if mode == "near_object":
        names = [n for n in ctx.info.present + list(ctx.props) if n not in exclude and n != "drawer"]
        if "drawer" in ctx.info.present and "drawer" not in exclude:
            names.append("drawer")
        if not names:
            return None
        for _ in range(20):
            n = str(rng.choice(names))
            pts = ctx.points(n, collision_only=False)
            target = pts[rng.integers(len(pts))].copy()
            target[2] = pts[:, 2].max() + rng.uniform(0.03, 0.12)
            phi = np.arctan2(target[1] - SHOULDER_XY[1], target[0] - SHOULDER_XY[0])
            R = tilted(phi + np.pi / 2 + rng.uniform(-0.8, 0.8), np.radians(rng.uniform(0, 60)), phi)
            q0 = HOME_Q.copy()
            q0[5] = grip
            q, pe, _ = arm.ik_multi(q0, target, R, rng, seeds=3)
            if pe < 0.01 and _ok(ctx, q, min_z=TABLE_Z + 0.03):
                return q
        return None
    raise ValueError(mode)
