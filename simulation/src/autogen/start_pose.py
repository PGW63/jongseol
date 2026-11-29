"""원자 작업의 시작 자세를 크게 흩뜨린다.

원자 작업 데이터는 "앞 작업이 어디서 끝났든" 이어서 할 수 있어야 하므로, 시작 자세를 섞어 뽑는다.
    random      : 관절 공간에서 무작위 (끝점이 트롤리 위 적당한 높이에 있고 아무것과도 안 닿는 자세)
    near_object : 다른 물체 근처 (방금 그 물체를 다루고 끝난 것처럼). 그리퍼도 열림/닫힘 무작위
    home        : 작업 준비 자세 + 잡음
    rest        : 접힌 휴식 자세 + 잡음 (리더암을 내려놓은 상태)
"""

import numpy as np

from autogen.context import Context
from autogen.kinematics import GRIP_CLOSED, tilted
from autogen.scene import SHOULDER_XY, TABLE_Z

HOME_Q = np.array([0.0, -1.0, 1.0, 0.8, 0.0, 0.3])
REST_Q = np.array([0.0, -1.65, 1.55, 1.2, 0.0, 0.0])
DEFAULT_MIX = {"random": 0.35, "near_object": 0.35, "home": 0.15, "rest": 0.15}


def _ok(ctx: Context, q: np.ndarray, min_z: float = TABLE_Z + 0.05) -> bool:
    p, _ = ctx.arm.fk(q)
    if not (-0.05 < p[0] < 0.6 and -0.1 < p[1] < 0.55 and min_z < p[2] < TABLE_Z + 0.42):
        return False
    return not ctx.robot_collides(q, margin=0.0)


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
    if mode == "random":
        lo = np.array([-1.5, -1.5, -1.0, -1.2, -2.0])
        hi = np.array([1.5, 0.8, 1.6, 1.6, 2.0])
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
