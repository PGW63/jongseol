"""원자 작업(atomic task) 정의.

작업마다
    setup(ctx)  : 이 씬에서 할 수 있는지 보고 대상(물체, 목표 위치 등)을 고른다. 못 하면 False.
    plan(ctx)   : 지금 팔 자세에서 시작하는 Segment 목록. 핵심 자세는 미리 IK/충돌을 확인한다.
    instruction : 데이터셋 task 문자열 (언어 지시)
    spec        : 검증(checks.py)이 쓸 정보 (대상, 목표, 허용 오차). 시뮬레이션 없이 판정할 수 있게 숫자로만.

작업 목록 (TASKS)
    pick          물체를 집어 들어 올린다
    pick_place    물체를 집어 트롤리 위 빈 자리로 옮겨 놓는다
    place_in      소품을 집어 컵이나 트레이 안에 넣는다
    open_drawer   서랍 손잡이를 잡고 당겨 연다
    close_drawer  열린 서랍 앞면을 밀어 닫는다
    press_bell    벨을 위에서 누른다
"""

import numpy as np

from autogen.context import Context
from autogen.expert import Segment
from autogen.kinematics import GRIP_CLOSED, grip_for_gap, tilted, tip_ext, top_down
from autogen.scene import SHOULDER_XY, TABLE_Z
from teleop.randomizer import _rot, convex_hull, separated

Z = np.array([0.0, 0.0, 1.0])
MAX_GAP = 0.072  # 이보다 넓게 벌리는 계획은 하지 않는다 (평행 링크 그리퍼 최대 7.46 cm)
CLEAR = -0.004  # 자유 이동 중에는 다른 물체와 이만큼(4 mm) 더 떨어져 지나간다
PAD_HALF = 0.010  # 패드·손가락 두께의 절반. 기울여 잡으면 이만큼 아래로 더 내려온다


class Infeasible(Exception):
    pass


def _rz(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _quat_mat(q: np.ndarray) -> np.ndarray:
    import mujoco
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


# ── 공용: 자세 풀기, 접근 경로 ───────────────────────────────────────────


def solve(ctx: Context, q_seed: np.ndarray, pos: np.ndarray, R: np.ndarray, rot_tol: float = 0.12,
          allow: set[str] = frozenset(), check_collision: bool = True) -> np.ndarray:
    q, pe, re = ctx.arm.ik_multi(q_seed, pos, R, ctx.rng)
    if pe > 0.003:
        # 위치가 덜 맞으면 자세 가중치를 낮춰 한 번 더 (5 자유도라 자세를 조금 양보해야 닿는 곳이 많다)
        q2, pe2, re2 = ctx.arm.ik(q, pos, R, iters=150, rot_weight=0.05)
        if pe2 < pe and re2 <= rot_tol:
            q, pe, re = q2, pe2, re2
    if pe > 0.004 or re > rot_tol:
        raise Infeasible(f"IK 실패 (위치 {pe * 1000:.1f} mm, 자세 {np.degrees(re):.0f} 도)")
    # 관절 한계에 바짝 붙은 해는 실물에서 위험하다
    margin = (q[:5] - ctx.arm.lo[:5]).min(), (ctx.arm.hi[:5] - q[:5]).min()
    if min(margin) < 0.03:
        raise Infeasible("관절 한계에 너무 가까움")
    if check_collision:
        hit = ctx.robot_collides(q, allow)
        if hit:
            raise Infeasible(f"자세가 {hit} 와 겹침")
    return q


def solve_loose(ctx: Context, q_seed: np.ndarray, pos: np.ndarray, R: np.ndarray, rot_tol: float = 0.9) -> np.ndarray:
    """지나가는 점: 위치만 맞으면 되고 손이 좀 기울어도 된다."""
    q, pe, re = ctx.arm.ik(q_seed, pos, R, iters=150, rot_weight=0.03)
    if pe > 0.006 or re > rot_tol:
        raise Infeasible(f"경유점 IK 실패 (위치 {pe * 1000:.1f} mm, 자세 {np.degrees(re):.0f} 도)")
    return q


def speed(ctx: Context) -> dict:
    """에피소드마다 다른 '조작자 속도'. task.plan 전에 한 번 뽑는다."""
    if not hasattr(ctx, "_speed"):
        k = ctx.rng.uniform(0.7, 1.35)
        ctx._speed = {"lin": 0.13 * k, "ang": 0.75 * k, "k": float(k)}
    return ctx._speed


def cart_time(ctx: Context, a: np.ndarray, b: np.ndarray, slow: float = 1.0, min_t: float = 0.5) -> float:
    return max(min_t, np.linalg.norm(b - a) / (speed(ctx)["lin"] * slow)) * ctx.rng.uniform(0.9, 1.15)


def joint_time(ctx: Context, qa: np.ndarray, qb: np.ndarray, min_t: float = 0.7) -> float:
    return max(min_t, np.abs(qb[:5] - qa[:5]).max() / speed(ctx)["ang"]) * ctx.rng.uniform(0.9, 1.15)


def maybe_pause(ctx: Context, segs: list, phase: str, p: float = 0.25) -> None:
    """사람처럼 가끔 잠깐 멈칫한다."""
    if ctx.rng.random() < p:
        segs.append(Segment("hold", float(ctx.rng.uniform(0.1, 0.45)), phase))


def tucked_ways(ctx: Context, qa: np.ndarray, qb: np.ndarray, keep_pitch: bool = False) -> list[list[np.ndarray]]:
    """팔을 접고 돌아가는 경유점 후보 (left 카메라처럼 높은 장애물 밑/안쪽으로 지나갈 때).

    keep_pitch: 물체를 들고 있을 때. 손의 기울기를 qa, qb 사이로 유지한다.
    """
    out = []
    for lift, elbow in ctx.rng.permutation([(-1.0, 1.0), (-1.3, 1.3), (-1.5, 1.25), (-1.2, 0.8), (-1.6, 1.5), (-1.4, 0.9)]):
        def tuck(f: float) -> np.ndarray:
            q = qa + f * (qb - qa)
            pitch = q[1:4].sum()
            q[1] = lift + ctx.rng.uniform(-0.06, 0.06)
            q[2] = elbow + ctx.rng.uniform(-0.06, 0.06)
            q[3] = pitch - q[1] - q[2] if keep_pitch else np.clip(q[3], 0.2, 1.2)
            return ctx.arm.clip(q)
        out += [[tuck(0.5)], [tuck(0.1), tuck(0.9)]]
    return out


def approach(ctx: Context, q_now: np.ndarray, q_goal: np.ndarray, grip: float | None,
             allow: set[str] = frozenset()) -> list[Segment]:
    """지금 자세에서 목표 관절 자세까지 충돌 없는 경로.

    낮은 곳에서 시작하면 먼저 위로 빼고, 필요하면 높이가 다른 경유점 몇 개를 시도한다.
    경로는 관절 공간에서 몇 점씩 나눠 미리 충돌을 확인한다. 다 막히면 Infeasible.
    """
    from autogen.kinematics import slerp

    arm = ctx.arm
    q_goal = q_goal.copy()
    if grip is not None:
        q_goal[5] = grip
    start_touch = set(ctx.robot_collides(q_now))  # 시작부터 닿아 있던 것은 처음 구간에서만 봐준다
    p_now, R_now = arm.fk(q_now)
    p_goal, R_goal = arm.fk(q_goal)

    lift = None
    if p_now[2] < TABLE_Z + 0.16 or start_touch:
        up = p_now + Z * ctx.rng.uniform(0.04, 0.09)
        q_up, pe, _ = arm.ik(q_now, up, R_now)
        if pe < 0.005 and not ctx.path_clear(q_now, q_up, allow | start_touch):
            lift = (q_up, up)
    q_from, p_from = (lift[0], lift[1]) if lift else (q_now, p_now)
    dist = np.linalg.norm(p_goal[:2] - p_from[:2])
    heights = [None, ctx.rng.uniform(0.0, 0.04), ctx.rng.uniform(0.05, 0.10), ctx.rng.uniform(0.12, 0.2)]
    if dist > 0.12 and ctx.rng.random() < 0.6:
        heights = heights[1:] + heights[:1]  # 멀면 대개 경유점을 쓴다
    first_allow = allow | (start_touch if not lift else set())
    def ways():
        for h in heights:
            if h is None:
                yield []
                continue
            mid = (p_from + p_goal) / 2
            mid[2] = max(p_from[2], p_goal[2]) + h
            try:
                yield [solve(ctx, q_from, mid, slerp(R_now, R_goal, 0.5), rot_tol=0.6, allow=allow)]
            except Infeasible:
                continue
        yield from tucked_ways(ctx, q_from, q_goal)

    for way in ways():
        for i, q_via in enumerate(way):
            f = (i + 1) / (len(way) + 1)
            q_via[5] = q_from[5] if grip is None else q_from[5] + f * (grip - q_from[5])
        way.append(q_goal)
        legs = [q_from] + way
        if any(ctx.path_clear(a, b, first_allow if i == 0 else allow, margin=CLEAR if i else 0.001) for i, (a, b) in enumerate(zip(legs, legs[1:]))):
            continue
        segs = []
        if lift:
            segs.append(Segment("cart", cart_time(ctx, p_now, lift[1]), "lift_off", pos=lift[1], R=None))
        for a, b in zip(legs, legs[1:]):
            segs.append(Segment("joint", joint_time(ctx, a, b), "approach", q=b, grip=b[5]))
        maybe_pause(ctx, segs, "approach")
        return segs
    raise Infeasible("접근 경로가 막힘")


def return_segments(ctx: Context, q_now: np.ndarray, q_end: np.ndarray) -> list[Segment]:
    """일을 마치고 물러나 쉬는 자세로 돌아간다."""
    segs = approach(ctx, q_now, q_end, float(q_end[5]))
    for s in segs:
        s.phase = "return"
    return segs


def check_path(ctx: Context, qs: list[np.ndarray], allow: set[str], what: str,
               jaw_allow: set[str] = frozenset(), margin: float = 0.001) -> None:
    for a, b in zip(qs, qs[1:]):
        hit = ctx.path_clear(a, b, allow, jaw_allow=jaw_allow, margin=margin)
        if hit:
            raise Infeasible(f"{what} 경로가 {hit} 와 겹침")


# ── 잡기 후보 ──────────────────────────────────────────────────────────


# 씬에 있는 실물 물체의 단순화된 치수 (m). body 원점 = 바닥 가운데 (scene_trolley.xml)
SUPPORT = {"trolley", "pill_rest3"}  # 물건을 받치는 면 (트롤리, 도마): 집을 때 손가락이 닿아도 된다
OBJECTS = {
    "medicine1": {"type": "cyl", "radius": 0.0252, "half_z": 0.012},  # 노란 크림통
    "medicine2": {"type": "box", "half": [0.0095, 0.0240], "half_z": 0.0118, "yaw_deg": 34.2, "axes": (0,)},  # 액상 파우치 (흰색)
    "medicine3": {"type": "box", "half": [0.0093, 0.0163], "half_z": 0.0137},  # 투명 약봉지
    "medicine4": {"type": "cyl", "radius": 0.007, "half_z": 0.0035, "max_pitch": 10, "low": 0.001},  # 발포정 (낮아서 거의 수직으로 잡는다)
    "medicine5": {"type": "cyl", "radius": 0.0137, "half_z": 0.0325},  # 노란 안약병
    "stick": {"type": "box", "half": [0.0158, 0.0833], "half_z": 0.0095},
}


def object_shape(ctx: Context, name: str) -> dict:
    """집을 물체의 단순화된 모양: 수직 원기둥 또는 상자."""
    pos, quat = ctx.pose(name)
    R = _quat_mat(quat)
    if name in ctx.props:
        p = ctx.props[name]
        if p["shape"] == "cylinder":
            return {"type": "cyl", "center": pos, "R": R, "radius": p["size"][0], "half_z": p["size"][1]}
        return {"type": "box", "center": pos, "R": R, "half": np.array(p["size"]), "half_z": p["size"][2]}
    if name in OBJECTS:
        o = OBJECTS[name]
        hz = o["half_z"]
        center = pos + R @ np.array([0, 0, hz])
        R = R @ _rz(np.radians(o.get("yaw_deg", 0.0)))  # 메쉬의 긴 변이 body 축과 어긋난 만큼
        if o["type"] == "cyl" and abs(R[2, 2]) < 0.5:  # 누워 있는 병: 긴 쪽이 y 인 상자로 본다
            ax = R[:, 2].copy()
            ax[2] = 0
            ax /= np.linalg.norm(ax)
            F = np.stack([np.cross(ax, Z), ax, Z], 1)
            rad = o["radius"]
            c = center.copy()
            c[2] = max(c[2], TABLE_Z + rad)
            return {"type": "box", "center": c, "R": F, "half": np.array([rad, hz, rad]), "half_z": rad,
                    "max_pitch": o.get("max_pitch", 70), "low": o.get("low", 0.0025)}
        extra = {"max_pitch": o.get("max_pitch", 70), "low": o.get("low", 0.0025), "axes": o.get("axes", (0, 1))}
        if o["type"] == "cyl":
            return {"type": "cyl", "center": center, "R": R, "radius": o["radius"], "half_z": hz, **extra}
        return {"type": "box", "center": center, "R": R, "half": np.array([*o["half"], hz]), "half_z": hz, **extra}
    raise Infeasible(f"{name} 은 집을 수 없는 물체")


def grasp_options(ctx: Context, shape: dict) -> list[dict]:
    """(접근 방향, 집는 방향, 폭) 후보들. 피치가 작을수록(위에서) 앞에 둔다."""
    c = shape["center"]
    phi = np.arctan2(c[1] - SHOULDER_XY[1], c[0] - SHOULDER_XY[0])
    tangent = phi + np.pi / 2
    opts = []
    pitches = np.radians([p for p in (0, 5, 10, 15, 20, 30, 40, 50, 60, 70) if p <= shape.get("max_pitch", 70)])
    if shape["type"] == "cyl":
        w = 2 * shape["radius"]
        for p, flip in [(p, f) for p in pitches for f in (0.0, np.pi)]:
            yaw = tangent + flip + (ctx.rng.uniform(-0.5, 0.5) if p == 0 else 0.0)
            R = tilted(yaw, p, phi)
            if shape.get("handle") is not None:
                h = np.append(shape["handle"], 0)
                if abs(h @ R[:, 2]) > np.cos(np.radians(50)):
                    continue  # 손잡이가 조 쪽
                ah = R[:, 0].copy()
                ah[2] = 0
                if np.linalg.norm(ah) > 1e-6 and -h @ (ah / np.linalg.norm(ah)) > np.cos(np.radians(55)):
                    continue  # 손잡이가 로봇 쪽 (손바닥에 걸림)
            opts.append({"R": R, "width": w, "pitch": float(p)})
    else:
        half = shape["half"]
        for axis in shape.get("axes", (0, 1)):  # 0: 짧은 쪽으로 잡기
            w = 2 * half[axis]
            if w > MAX_GAP - 0.018:
                continue
            ax = shape["R"][:, axis].copy()
            ax[2] = 0
            ax /= np.linalg.norm(ax)
            for flip in (0.0, np.pi):  # 고정 조가 어느 쪽에 오든 같은 잡기 (손목 회전 한계에 맞는 쪽이 있다)
                yaw = np.arctan2(ax[1], ax[0]) + flip
                for p in pitches:
                    # 기울여 잡으려면 집는 방향이 팔 방향에 수직이어야 한다 (5 자유도)
                    if p > 0 and np.cos(yaw - tangent) < np.cos(np.radians(20)):
                        continue
                    opts.append({"R": tilted(yaw, p, phi) if p > 0 else top_down(yaw), "width": w, "pitch": float(p)})
    return opts


def plan_grasp(ctx: Context, name: str, q_now: np.ndarray) -> dict:
    """집기 자세 묶음을 정한다 -> {q_pre, q_grasp, q_lift, pos..., R, width, open, close, obj_rel}."""
    shape = object_shape(ctx, name)
    if shape["R"][2, 2] < 0.9:
        raise Infeasible("물체가 넘어져 있음")
    opts = grasp_options(ctx, shape)
    if not opts:
        raise Infeasible("잡을 방향이 없음")
    # 낮은 피치를 더 자주 고르되, 매번 같지 않게
    order = sorted(range(len(opts)), key=lambda i: opts[i]["pitch"] + ctx.rng.uniform(0, np.radians(25)))
    allow = {name}
    last = None
    why: list[str] = []
    for i in order[:14]:
        o = opts[i]
        R, w = o["R"], o["width"]
        a, cz = R[:, 0], R[:, 2]
        hz = shape["half_z"]
        # 패드 끝 높이: 물체 윗면에서 depth 만큼 아래 (바닥에 닿지 않게)
        top = shape["center"][2] + hz
        depth = ctx.rng.uniform(0.020, 0.027)
        cosp, sinp = max(np.cos(o["pitch"]), 0.3), np.sin(o["pitch"])
        tip_z = max(top - depth * max(cosp, 0.5), max(TABLE_Z, shape["center"][2] - hz) + shape.get("low", 0.0025) + PAD_HALF * sinp)
        mid = shape["center"].copy()
        mid[2] = max((tip_z + top) / 2, tip_z)
        open_gap = min(MAX_GAP, w + ctx.rng.uniform(0.020, 0.034))
        if open_gap < w + 0.012:
            continue
        g_open, g_hold = grip_for_gap(open_gap), grip_for_gap(w)
        # 손가락 축이 물체 가운데를 지나고 패드 끝이 tip_z 에 오게. 링크가 돌며 끝이 앞뒤로 움직이므로 벌렸을 때/닫았을 때 site 가 다르다
        tip = mid + a * (mid[2] - tip_z) / cosp + cz * (open_gap - w) * ctx.rng.uniform(-0.12, 0.12)
        site = tip - a * tip_ext(g_hold)
        site_open = tip - a * tip_ext(g_open)
        try:
            q_grasp = solve(ctx, q_now, site_open, R, check_collision=False)
            # 바로 위(접근 방향 뒤쪽)는 손목 한계로 안 닿는 경우가 많다. 거리를 줄여 가며, 자세는 조금 양보한다
            q_pre = pre = None
            for back in (ctx.rng.uniform(0.05, 0.09), 0.045, 0.035):
                try:
                    pre = site_open - a * back
                    q_pre = solve(ctx, q_grasp, pre, R, rot_tol=0.45)
                    break
                except Infeasible:
                    q_pre = None
            if q_pre is None:
                raise Infeasible("잡기 전 자세 IK 실패")
            q_pre[5] = q_grasp[5] = g_open
            lift = q_lift = None
            for up in (ctx.rng.uniform(0.07, 0.13), 0.05, 0.035):
                try:
                    lift = site + Z * up
                    q_lift = solve(ctx, q_grasp, lift, R, rot_tol=0.45, check_collision=False)
                    break
                except Infeasible:
                    q_lift = None
            if q_lift is None:
                raise Infeasible("들기 자세 IK 실패")
            # 내려가는 길과 조를 닫는 동안 다른 물건(컵 손잡이 등)에 닿지 않는지
            q_closed = solve(ctx, q_grasp, site, R, check_collision=False)
            q_closed[5] = g_hold
            check_path(ctx, [q_pre, q_grasp, q_closed], set(), "잡기", jaw_allow=allow | SUPPORT)
        except Infeasible as e:
            last = str(e)  # 예외 자체를 들고 있으면 씬 모델이 해제되지 않는다
            why.append(f"{np.degrees(o['pitch']):.0f}도: {last}")
            continue
        obj_pos, obj_quat = ctx.pose(name)
        return {
            "name": name, "q_pre": q_pre, "q_grasp": q_grasp, "q_lift": q_lift, "pre": pre, "site": site, "site_open": site_open,
            "lift": lift, "R": R,
            "width": w, "open": g_open, "hold": g_hold, "close": max(GRIP_CLOSED, grip_for_gap(w - 0.02)),
            "pitch": o["pitch"], "obj_pos": obj_pos, "obj_quat": obj_quat, "shape": shape,
        }
    ctx.why = why
    raise Infeasible(f"잡기 자세 없음 ({last})")


def grasp_segments(ctx: Context, g: dict, q_now: np.ndarray, name: str) -> list[Segment]:
    segs = approach(ctx, q_now, g["q_pre"], g["open"], allow={name})
    segs.append(Segment("cart", cart_time(ctx, g["pre"], g["site_open"], slow=0.6), "descend", pos=g["site_open"], R=g["R"],
                        precise=True))
    maybe_pause(ctx, segs, "descend", 0.3)
    segs.append(Segment("cart", ctx.rng.uniform(0.5, 0.8), "grasp", pos=g["site"], R=g["R"], grip=g["close"], precise=True))
    segs.append(Segment("hold", ctx.rng.uniform(0.1, 0.3), "grasp", precise=True))
    segs.append(Segment("cart", cart_time(ctx, g["site"], g["lift"], slow=0.7), "lift", pos=g["lift"],
                        R=ctx.arm.fk(g["q_lift"])[1]))
    return segs


def free_spot(ctx: Context, name: str, radius: float, avoid_xy: np.ndarray | None = None,
              min_move: float = 0.08) -> np.ndarray:
    """name 을 내려놓을 빈 자리 (팔이 닿는 범위 안)."""
    hulls = ctx.obstacle_hulls(exclude={name})
    lo, hi = np.array([0.01, 0.01]), np.array([0.925, 0.475])
    a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    circle = np.stack([np.cos(a), np.sin(a)], 1) * (radius + 0.012)
    for _ in range(300):
        r = ctx.rng.uniform(0.15, 0.33)
        phi = ctx.rng.uniform(-1.4, 1.4)
        xy = SHOULDER_XY + r * np.array([np.cos(phi), np.sin(phi)])
        hull = circle + xy
        if (hull < lo).any() or (hull > hi).any():
            continue
        if avoid_xy is not None and np.linalg.norm(xy - avoid_xy) < min_move:
            continue
        if all(separated(hull, h, 0.01) for h in hulls):
            return xy
    raise Infeasible("내려놓을 빈 자리가 없음")


def footprint_radius(shape: dict) -> float:
    if shape["type"] == "cyl":
        return shape["radius"]
    return float(np.linalg.norm(shape["half"][:2]))


def place_segments(ctx: Context, g: dict, target_obj: np.ndarray, q_now: np.ndarray, release_gap: float,
                   phase: str = "place", container: list[str] | None = None,
                   strict: bool = False, tilt: float = 0.0) -> tuple[list[Segment], dict]:
    """잡은 상태로 target_obj (물체 중심 목표) 로 옮겨 내려놓고 뺀다."""
    shape = g["shape"]
    obj0 = shape["center"]
    # 팔 방향에 맞춰 손 자세를 z 축으로 돌린다 (물체도 같이 돈다)
    phi0 = np.arctan2(obj0[1] - SHOULDER_XY[1], obj0[0] - SHOULDER_XY[0])
    phi1 = np.arctan2(target_obj[1] - SHOULDER_XY[1], target_obj[0] - SHOULDER_XY[0])
    Rz = _rz(phi1 - phi0)
    R = Rz @ g["R"]
    if tilt:
        # 손을 바깥쪽으로 tilt 만큼 더 기울인다 (물체도 같이 기운다). 높은 곳은 수직으로 닿지 않는다
        tv = np.array([-np.sin(phi1), np.cos(phi1), 0.0])
        K = np.array([[0, -tv[2], tv[1]], [tv[2], 0, -tv[0]], [-tv[1], tv[0], 0]])
        R = (np.eye(3) - np.sin(tilt) * K + (1 - np.cos(tilt)) * K @ K) @ R
    off = R @ g["R"].T @ (g["site"] - obj0)
    site = target_obj + off
    above = site + Z * ctx.rng.uniform(0.04, 0.08)
    carry_h = max(g["lift"][2], above[2]) + ctx.rng.uniform(0.0, 0.03)
    closed = g["close"]
    # 벌리면 손가락 끝이 앞으로 나가므로 그만큼 손을 물리며 놓는다
    site_rel = site - R[:, 0] * (tip_ext(release_gap) - tip_ext(g["hold"]))
    q_lift = g["q_lift"].copy()
    q_lift[5] = closed
    q_site = solve(ctx, q_lift, site, R, check_collision=False)
    q_above = None
    for h in (above[2] - site[2], 0.035, 0.025):
        try:
            above = site + Z * h
            q_above = solve(ctx, q_site, above, R, rot_tol=0.45, check_collision=False)
            break
        except Infeasible:
            pass
    if q_above is None:
        raise Infeasible("내려놓기 전 자세 IK 실패")
    q_ret = None
    for back, up in ((ctx.rng.uniform(0.05, 0.08), ctx.rng.uniform(0.02, 0.05)), (0.04, 0.02), (0.03, 0.01)):
        try:
            retreat = site_rel - R[:, 0] * back + Z * up
            q_ret = solve(ctx, q_site, retreat, R, rot_tol=0.45, check_collision=False)
            break
        except Infeasible:
            pass
    if q_ret is None:
        raise Infeasible("빼기 자세 IK 실패")
    R_above, R_ret = ctx.arm.fk(q_above)[1], ctx.arm.fk(q_ret)[1]
    q_open = solve(ctx, q_site, site_rel, R, check_collision=False)
    q_open[5] = q_ret[5] = release_gap
    q_site[5] = q_above[5] = g["hold"]
    if strict and container:
        # 용기 안까지 내려놓을 때: 손가락이 용기 벽에 닿으면 안 된다
        hit = set(ctx.robot_collides(q_site, {g["name"]})) | set(ctx.robot_collides(q_open, {g["name"]}))
        if hit:
            raise Infeasible(f"용기 안에서 {sorted(hit)} 와 겹침")
    # 옮기기는 관절 공간에서 (끝점 직선 경로는 작업 영역 밖으로 나가기 쉽다). 가운데에 높은 경유점 하나.
    # 든 물체도 손에 붙여서 같이 검사한다 (긴 물체가 컵 같은 것을 치지 않게). 막히면 더 높이/옆으로 돌아간다
    from autogen.kinematics import slerp
    p_lift = g["lift"]
    near = {g["name"], *(container or [])}
    p_g, R_g = g["site"], g["R"]
    ctx.held = (g["name"], R_g.T @ (g["obj_pos"] - p_g), R_g.T @ _quat_mat(g["obj_quat"]))
    try:
        legs, blocked = None, []
        dist = np.linalg.norm(above[:2] - p_lift[:2])
        for k in range(6):
            way = []
            if dist > 0.08 or k:
                mid = (p_lift + above) / 2
                mid[2] = carry_h + ctx.rng.uniform(0.0, 0.03) + 0.025 * k
                side = np.cross(Z, above - p_lift)
                if np.linalg.norm(side) > 1e-6:
                    mid += side / np.linalg.norm(side) * ctx.rng.uniform(-0.03, 0.03) * (1 + k)
                try:
                    q_mid = solve_loose(ctx, q_lift, mid, slerp(g["R"], R, 0.5))
                except Infeasible as e:
                    blocked.append(str(e))
                    continue
                q_mid[5] = closed
                way = [q_mid]
            cand = [q_lift, *way, q_above]
            hit = next((h for i, (a, b) in enumerate(zip(cand, cand[1:]))
                        if (h := ctx.path_clear(a, b, {g["name"]}, margin=CLEAR,
                                                jaw_allow=set(container or []) if i == len(cand) - 2 else set()))), None)
            if hit is None:
                legs = cand
                break
            blocked.append((hit, "경유" if way else "직행"))
        for way in tucked_ways(ctx, q_lift, q_above, keep_pitch=True) if legs is None else []:
            for w in way:
                w[5] = closed
            cand = [q_lift, *way, q_above]
            # 접은 자세에서는 긴 물체가 팔에 닿기 쉬워 손가락 말고는 물체와 닿으면 안 된다
            if not any(ctx.path_clear(a, b, set(), margin=0.001,
                                      jaw_allow={g["name"], *(container or [])} if i == len(cand) - 2 else {g["name"]})
                       for i, (a, b) in enumerate(zip(cand, cand[1:]))):
                legs = cand
                break
        if legs is None:
            raise Infeasible(f"옮기기 경로가 막힘 {blocked[-1:]}")
        check_path(ctx, [q_above, q_site], {g["name"]}, "내려놓기", jaw_allow=near | SUPPORT)
        # 물체를 들어 올리는 길
        check_path(ctx, [g["q_grasp"], g["q_lift"]], {g["name"], *SUPPORT}, "들기")
    finally:
        ctx.held = None
    check_path(ctx, [q_site, q_open], {g["name"]}, "놓기", jaw_allow=near | SUPPORT)
    check_path(ctx, [q_open, q_ret], {g["name"]}, "빼기", jaw_allow=near)
    segs = [Segment("joint", joint_time(ctx, a, b), "transport", q=b) for a, b in zip(legs, legs[1:])]
    maybe_pause(ctx, segs, "transport")
    segs.append(Segment("cart", cart_time(ctx, above, site, slow=0.6), phase, pos=site, R=R, precise=True))
    segs.append(Segment("hold", ctx.rng.uniform(0.35, 0.6), "release", grip=release_gap, precise=True))
    segs[-1].kind, segs[-1].pos, segs[-1].R = "cart", site_rel, R
    segs.append(Segment("cart", cart_time(ctx, site_rel, retreat, slow=0.8), "retreat", pos=retreat, R=R_ret))
    return segs, {"site": site, "R": R}


# ── 작업 ──────────────────────────────────────────────────────────────


class Task:
    name = "base"
    kind = None  # 검증 방식 (checks.py). None 이면 name 과 같다
    max_seconds = 32.0

    def __init__(self):
        self.spec: dict = {"task": self.name}
        self.instruction = ""

    def setup(self, ctx: Context) -> bool:
        raise NotImplementedError

    def plan(self, ctx: Context) -> list[Segment]:
        raise NotImplementedError


def graspables(ctx: Context) -> list[str]:
    return list(ctx.props) + [n for n in OBJECTS if n in ctx.info.present]


class Pick(Task):
    name = "pick"
    max_seconds = 18.0

    def setup(self, ctx):
        cands = graspables(ctx)
        if not cands:
            return False
        self.obj = str(ctx.rng.choice(cands))
        self.instruction = str(ctx.rng.choice([
            f"Pick up {ctx.describe(self.obj)}.", f"Grasp {ctx.describe(self.obj)} and lift it.",
            f"Lift {ctx.describe(self.obj)} off the trolley."]))
        return True

    def plan(self, ctx):
        q = ctx.q()
        g = plan_grasp(ctx, self.obj, q)
        segs = grasp_segments(ctx, g, q, self.obj)
        segs.append(Segment("hold", ctx.rng.uniform(0.6, 1.2), "hold_up"))
        up = float(g["lift"][2] - g["site"][2])
        self.spec.update(object=self.obj, lift_min=round(max(0.02, 0.6 * up), 3), grasp_deadline=12.0, pitch_deg=float(np.degrees(g["pitch"])),
                         width=g["width"])
        return segs


class PickPlace(Task):
    name = "pick_place"

    def setup(self, ctx):
        cands = graspables(ctx)
        if not cands:
            return False
        self.obj = str(ctx.rng.choice(cands))
        return True

    def plan(self, ctx):
        q = ctx.q()
        g = plan_grasp(ctx, self.obj, q)
        shape = g["shape"]
        target_xy = free_spot(ctx, self.obj, footprint_radius(shape), avoid_xy=shape["center"][:2])
        # 물체 바닥이 트롤리 위 0.3~0.8 cm 에서 놓이게 (높으면 긴 약병이 넘어진다)
        target = np.array([*target_xy, TABLE_Z + shape["half_z"] + ctx.rng.uniform(0.003, 0.008)])
        segs = grasp_segments(ctx, g, q, self.obj)
        place, _ = place_segments(ctx, g, target, g["q_lift"], g["open"])
        segs += place
        region = ctx.region_name(target_xy)
        self.instruction = str(ctx.rng.choice([
            f"Move {ctx.describe(self.obj)} to the {region} of the trolley.",
            f"Pick up {ctx.describe(self.obj)} and place it on the {region} side.",
            f"Put {ctx.describe(self.obj)} down at the {region} of the trolley."]))
        self.spec.update(object=self.obj, target=target_xy.tolist(), place_tol=0.035, lift_min=round(max(0.02, 0.6 * float(g["lift"][2] - g["site"][2])), 3),
                         grasp_deadline=12.0, upright_deg=20.0, pitch_deg=float(np.degrees(g["pitch"])),
                         width=g["width"])
        return segs


class PlaceIn(Task):
    """소품을 컵 또는 트레이 안에 넣는다."""

    name = "place_in"

    def setup(self, ctx):
        conts = [c for c in ("cup", "pill_tray") if c in ctx.info.present]
        if not conts or not ctx.props:
            return False
        self.container = str(ctx.rng.choice(conts))
        fits = []
        for n, p in ctx.props.items():
            r = p["size"][0] if p["shape"] == "cylinder" else float(np.linalg.norm(p["size"][:2]))
            if self.container == "cup" and r < 0.026:
                fits.append(n)
            elif self.container == "pill_tray" and r < 0.05:
                fits.append(n)
        if not fits:
            return False
        self.obj = str(ctx.rng.choice(fits))
        self.instruction = str(ctx.rng.choice([
            f"Put {ctx.describe(self.obj)} into {ctx.describe(self.container)}.",
            f"Place {ctx.describe(self.obj)} in {ctx.describe(self.container)}.",
            f"Drop {ctx.describe(self.obj)} into {ctx.describe(self.container)}."]))
        return True

    def container_geom(self, ctx) -> dict:
        pos, quat = ctx.pose(self.container)
        R = _quat_mat(quat)
        if self.container == "cup":
            return {"center": pos[:2], "yaw": float(np.arctan2(R[1, 0], R[0, 0])), "shape": "circle",
                    "radius": 0.031, "rim_z": pos[2] + 0.09, "floor_z": pos[2] + 0.005}
        # 트레이: 로컬 x[-0.175,0] y[0,0.12], 벽 두께 0.7 cm, 높이 3.8 cm
        center = pos + R @ np.array([-0.0875, 0.06, 0])
        return {"center": center[:2], "yaw": float(np.arctan2(R[1, 0], R[0, 0])), "shape": "rect",
                "half": [0.0805, 0.0525], "rim_z": pos[2] + 0.038, "floor_z": pos[2] + 0.015}

    def plan(self, ctx):
        q = ctx.q()
        g = plan_grasp(ctx, self.obj, q)
        shape = g["shape"]
        cg = self.container_geom(ctx)
        r = footprint_radius(shape)
        # 안쪽 여유 안에서 조금 흩뜨린 목표
        if cg["shape"] == "circle":
            xys = [np.array(cg["center"]) + ctx.rng.uniform(-1, 1, 2) * max(0.0, cg["radius"] - r - 0.006) * 0.4]
        else:
            lim = np.maximum(np.array(cg["half"]) - r - 0.01, 0.0)
            Rt = _rot(cg["yaw"])
            xys = [np.array(cg["center"]) + Rt @ (ctx.rng.uniform(-1, 1, 2) * lim * 0.6)]
            # 멀어서 안 닿으면 같은 트레이 안에서 로봇 쪽으로 당긴 자리
            near = Rt.T @ (SHOULDER_XY - np.array(cg["center"]))
            near = near / np.abs(near).max()
            for k in (0.6, 0.95):
                xys.append(np.array(cg["center"]) + Rt @ (np.clip(near + ctx.rng.uniform(-0.15, 0.15, 2), -1, 1) * lim * k))
        grasp = grasp_segments(ctx, g, q, self.obj)
        # 패드 끝이 물체 바닥보다 얼마나 위에 있나 (놓을 때 손가락이 들어가는 깊이)
        bottom_rim = cg["rim_z"] + ctx.rng.uniform(0.006, 0.014)
        tries: list[tuple] = []  # (물체 바닥 높이, 용기 벽까지 검사, 더 기울일 각)
        if cg["shape"] == "rect":  # 트레이: 바닥까지 내려놓기를 먼저, 안 되면 벽 바로 위에서
            for tl in np.radians([0, 12, 25]):
                tries.append((cg["floor_z"] + ctx.rng.uniform(0.004, 0.009) + r * np.sin(tl), True, tl))
            tries.append((cg["floor_z"] + 0.018, True, 0.0))
            tries += [(bottom_rim + r * np.sin(tl), False, tl) for tl in np.radians([0, 12, 25, 40])]
        else:
            # 컵: 패드 끝이 림보다 위에 있어야 벌릴 때 벽을 밀지 않는다
            tries += [(bottom_rim + 0.004, False, tl) for tl in np.radians(ctx.rng.permutation([25, 40, 55]).tolist() + [10, 0])]
        release = g["open"] if cg["shape"] == "rect" else grip_for_gap(g["width"] + ctx.rng.uniform(0.016, 0.024))
        last = None
        for xy, (bottom, strict, tilt) in ((xy, t) for xy in xys for t in tries):
            try:
                target = np.array([*xy, bottom + shape["half_z"]])
                place, _ = place_segments(ctx, g, target, g["q_lift"], release, phase="place",
                                          container=[self.container], strict=strict, tilt=tilt)
                break
            except Infeasible as e:
                last = str(e)  # 예외 자체를 들고 있으면 씬 모델이 해제되지 않는다
        else:
            raise Infeasible(f"놓을 자세 없음 ({last})")
        segs = grasp + place
        if self.obj in OBJECTS:
            self.spec["center_local"] = [0.0, 0.0, OBJECTS[self.obj]["half_z"]]
        self.spec.update(object=self.obj, container=self.container, container_geom=cg, lift_min=round(max(0.02, 0.6 * float(g["lift"][2] - g["site"][2])), 3),
                         grasp_deadline=12.0, pitch_deg=float(np.degrees(g["pitch"])), width=g["width"])
        return segs


class ObjectTo(PlaceIn):
    """정해진 실물 물체를 정해진 용기에 넣는다. 지시문은 고정."""

    kind = "place_in"
    obj = ""
    container = ""
    text = ""

    def setup(self, ctx):
        self.instruction = self.text
        return self.obj in ctx.info.present and self.container in ctx.info.present


class PouchToTray(ObjectTo):
    name, obj, container = "pouch_to_tray", "medicine3", "pill_tray"
    text = "Pick up the medicine pouch and place it on the light wood tray."


class SachetToTray(ObjectTo):
    name, obj, container = "sachet_to_tray", "medicine2", "pill_tray"
    text = "Pick up the long liquid medicine sachet and place it on the light wood tray."


class CreamToTray(ObjectTo):
    name, obj, container = "cream_to_tray", "medicine1", "pill_tray"
    text = "Pick up the yellow cream container and place it on the light wood tray."


class EyeDropToTray(ObjectTo):
    name, obj, container = "eyedrop_to_tray", "medicine5", "pill_tray"
    text = "Pick up the yellow and white eye drop bottle and place it on the light wood tray."


class TabletToCup(ObjectTo):
    name, obj, container = "tablet_to_cup", "medicine4", "cup"
    text = "Pick up the small round white effervescent tablet and place it in the cup."


class StickToTray(ObjectTo):
    name, obj, container = "stick_to_tray", "stick", "pill_tray"
    text = "Pick up the stick and place it on the light wood tray."


def radial_frame(p: np.ndarray, down: float) -> np.ndarray:
    """p 를 어깨에서 바라보며 down 만큼 아래로 기울인 손 자세 (5 자유도 팔이 낼 수 있는 방향)."""
    phi = np.arctan2(p[1] - SHOULDER_XY[1], p[0] - SHOULDER_XY[0])
    return tilted(phi + np.pi / 2, np.pi / 2 - down, phi)


class DrawerTask(Task):
    drawers = ("lower", "upper")

    def setup(self, ctx):
        if "drawer" not in ctx.info.present:
            return False
        opts = [w for w in self.drawers if self._wants(ctx.joint_q(f"drawer_{w}_slide"))]
        if not opts:
            return False
        self.which = str(ctx.rng.choice(opts))
        self.joint = f"drawer_{self.which}_slide"
        return True

    def knob(self, ctx) -> tuple[np.ndarray, np.ndarray]:
        """손잡이 중심과 서랍이 열리는 방향 (월드, 수평 단위벡터)."""
        m, d = ctx.model, ctx.data
        g = m.geom(f"drawer_{self.which}_knob").id
        j = m.joint(self.joint).id
        u = d.xaxis[j].copy()
        u[2] = 0
        return d.geom_xpos[g].copy(), u / np.linalg.norm(u)


class OpenDrawer(DrawerTask):
    name = "open_drawer"

    def _wants(self, v):
        return v < 0.05

    def plan(self, ctx):
        q = ctx.q()
        knob, u = self.knob(ctx)
        # 손잡이 쪽으로 (u 반대) 약간 아래로 기울여 다가가고, 조는 좌우에서 손잡이를 잡는다
        last = None
        for down in ctx.rng.permutation(np.radians([22, 30, 35, 40, 45, 50])):
            R = radial_frame(knob, down)
            a = R[:, 0]
            w = 0.02
            # 패드 끝이 손잡이 가운데를 조금 지나게. 조를 닫으면 끝이 조금 물러나므로 닫은 자세 기준
            g_open, g_hold = grip_for_gap(ctx.rng.uniform(0.036, 0.05)), grip_for_gap(w)
            tip = knob + a * ctx.rng.uniform(0.001, 0.004)
            site = tip - a * tip_ext(g_hold)
            site_open = tip - a * tip_ext(g_open)
            pre = site_open - a * ctx.rng.uniform(0.05, 0.08)
            open_now = ctx.joint_q(self.joint)
            pull = min(0.165 - open_now, ctx.rng.uniform(0.07, 0.13))
            pulled = site + u * pull
            R_pull = radial_frame(knob + u * pull, down)
            # 손가락이 손잡이 양옆에 있으므로 벌린 뒤 위로 뺀다 (가까이 당긴 자리에서는 뒤로 뺄 여유가 없다)
            release_back = pulled - R_pull[:, 0] * ctx.rng.uniform(0.01, 0.03) + Z * ctx.rng.uniform(0.05, 0.075)
            try:
                q_pre = solve(ctx, q, pre, R)
                q_pre[5] = g_open
                q_site = solve(ctx, q_pre, site_open, R, check_collision=False)
                q_pull = solve(ctx, q_site, pulled, R_pull, rot_tol=0.2, check_collision=False)
                q_back = solve(ctx, q_pull, release_back, R_pull, rot_tol=0.5, check_collision=False)
                q_site[5] = g_open
                q_closed = solve(ctx, q_site, site, R, check_collision=False)
                q_closed[5] = g_hold
                jaw = {f"drawer_{self.which}", "drawer_case"}
                check_path(ctx, [q_pre, q_site, q_closed], set(), "손잡이 잡기", jaw_allow=jaw)
                # 당기는 동안 서랍도 같이 오므로, 서랍과 열린 뒤 자리는 손목 쪽만 본다
                q_pull[5] = q_back[5] = g_hold
                check_path(ctx, [q_closed, q_pull], {f"drawer_{self.which}"}, "당기기", jaw_allow={"drawer_case"})
                check_path(ctx, [q_pull, q_back], {f"drawer_{self.which}"}, "빼기")
            except Infeasible as e:
                last = str(e)  # 예외 자체를 들고 있으면 씬 모델이 해제되지 않는다
                continue
            segs = approach(ctx, q, q_pre, q_pre[5], allow=set())
            segs.append(Segment("cart", cart_time(ctx, pre, site_open, slow=0.5), "descend", pos=site_open, R=R, precise=True))
            segs.append(Segment("cart", ctx.rng.uniform(0.5, 0.7), "grasp", pos=site, R=R, grip=GRIP_CLOSED, precise=True))
            segs.append(Segment("cart", cart_time(ctx, site, pulled, slow=0.45, min_t=1.2), "pull", pos=pulled, R=R_pull))
            segs.append(Segment("hold", ctx.rng.uniform(0.3, 0.5), "release", grip=q_pre[5], precise=True))
            segs.append(Segment("cart", cart_time(ctx, pulled, release_back), "retreat", pos=release_back, R=ctx.arm.fk(q_back)[1]))
            self.instruction = str(ctx.rng.choice([f"Open the {self.which} drawer.",
                                                   f"Pull the {self.which} drawer open."]))
            self.spec.update(joint=self.joint, drawer=f"drawer_{self.which}", start_open=open_now,
                             open_min=min(open_now + 0.06, 0.12), grasp_deadline=12.0)
            return segs
        raise Infeasible(f"손잡이를 잡을 자세 없음 ({last})")


class CloseDrawer(DrawerTask):
    name = "close_drawer"

    def _wants(self, v):
        return v > 0.04

    def plan(self, ctx):
        q = ctx.q()
        knob, u = self.knob(ctx)
        open_now = ctx.joint_q(self.joint)
        last = None
        for down in ctx.rng.permutation(np.radians([20, 28, 35, 42, 50])):
            R = radial_frame(knob, down)
            a = R[:, 0]
            # 닫힌 그리퍼 끝으로 서랍 앞면(손잡이 옆)을 민다
            lateral = np.cross(Z, u) * ctx.rng.uniform(-0.04, 0.04)
            touch = knob + lateral + u * 0.012 + Z * ctx.rng.uniform(-0.01, 0.015) - a * tip_ext(GRIP_CLOSED)
            pre = touch + u * ctx.rng.uniform(0.008, 0.025) + Z * ctx.rng.uniform(0.03, 0.05)
            # 위치 제어라 밀 때 조금 처지므로, 닫힌 자리보다 1~2 cm 더 들어가게 명령한다 (서랍 끝에서 멈춘다)
            pushed = touch - u * (open_now + ctx.rng.uniform(0.012, 0.022))
            back = pushed + u * ctx.rng.uniform(0.04, 0.07) + Z * 0.03
            try:
                q_pre = solve(ctx, q, pre, R, rot_tol=0.3)
                q_pre[5] = GRIP_CLOSED
                q_t = solve(ctx, q_pre, touch, R, check_collision=False)
                q_push = solve(ctx, q_t, pushed, R, rot_tol=0.2, check_collision=False)
                q_back = solve(ctx, q_push, back, R, rot_tol=0.5, check_collision=False)
                for q_ in (q_t, q_push, q_back):
                    q_[5] = GRIP_CLOSED
                jaw = {f"drawer_{self.which}", "drawer_case"}
                check_path(ctx, [q_pre, q_t], set(), "다가가기", jaw_allow=jaw)
                # 미는 동안 서랍이 들어가므로 서랍은 집게만, 케이스·다른 서랍은 손목이 닿으면 안 된다
                check_path(ctx, [q_t, q_push], {f"drawer_{self.which}"}, "밀기", jaw_allow={"drawer_case"})
                check_path(ctx, [q_push, q_back], {f"drawer_{self.which}"}, "빼기")
            except Infeasible as e:
                last = str(e)  # 예외 자체를 들고 있으면 씬 모델이 해제되지 않는다
                continue
            segs = approach(ctx, q, q_pre, GRIP_CLOSED)
            segs.append(Segment("cart", cart_time(ctx, pre, touch, slow=0.6), "descend", pos=touch, R=R, precise=True))
            segs.append(Segment("cart", cart_time(ctx, touch, pushed, slow=0.5, min_t=1.0), "push", pos=pushed, R=R))
            segs.append(Segment("cart", cart_time(ctx, pushed, back), "retreat", pos=back, R=ctx.arm.fk(q_back)[1]))
            self.instruction = str(ctx.rng.choice([f"Close the {self.which} drawer.",
                                                   f"Push the {self.which} drawer closed."]))
            self.spec.update(joint=self.joint, drawer=f"drawer_{self.which}", start_open=open_now, close_max=0.015)
            return segs
        raise Infeasible(f"서랍을 밀 자세 없음 ({last})")


class PressBell(Task):
    name = "press_bell"
    max_seconds = 15.0

    def setup(self, ctx):
        return "bell" in ctx.info.present

    def plan(self, ctx):
        q = ctx.q()
        top_pts = ctx.points("bell", collision_only=False)
        b = ctx.model.body("bell_top").id
        center = ctx.data.xpos[b].copy()
        z_top = top_pts[:, 2].max()
        phi = np.arctan2(center[1] - SHOULDER_XY[1], center[0] - SHOULDER_XY[0])
        last = None
        for pitch in np.radians([0, 10, 20, 30]):
            R = tilted(phi + np.pi / 2, pitch, phi)
            # 닫은 조 사이(사이트 원점)가 벨 윗면 가운데에 오게
            touch = np.array([center[0], center[1], z_top]) - R[:, 0] * tip_ext(GRIP_CLOSED)
            touch[:2] += ctx.rng.uniform(-0.006, 0.006, 2)
            pressed = touch - Z * ctx.rng.uniform(0.008, 0.012)
            pre = touch + Z * ctx.rng.uniform(0.05, 0.09)
            try:
                q_pre = solve(ctx, q, pre, R)
                q_pre[5] = GRIP_CLOSED
                q_p = solve(ctx, q_pre, pressed, R, check_collision=False)
                q_p[5] = GRIP_CLOSED
                check_path(ctx, [q_pre, q_p], set(), "누르기", jaw_allow={"bell"})
            except Infeasible as e:
                last = str(e)  # 예외 자체를 들고 있으면 씬 모델이 해제되지 않는다
                continue
            segs = approach(ctx, q, q_pre, GRIP_CLOSED)
            segs.append(Segment("cart", cart_time(ctx, pre, touch, slow=0.7), "descend", pos=touch, R=R, precise=True))
            segs.append(Segment("cart", ctx.rng.uniform(0.25, 0.45), "press", pos=pressed, R=R, precise=True))
            segs.append(Segment("hold", ctx.rng.uniform(0.1, 0.3), "press", precise=True))
            segs.append(Segment("cart", cart_time(ctx, pressed, pre), "retreat", pos=pre, R=R))
            self.instruction = str(ctx.rng.choice(["Press the bell.", "Ring the bell.", "Push down on the bell."]))
            self.spec.update(press_min=0.003, deadline=10.0)
            return segs
        raise Infeasible(f"벨을 누를 자세 없음 ({last})")


class OpenTheDrawer(OpenDrawer):
    """상단 서랍만 (하단은 도마에 걸린다). 지시문 고정."""

    name, kind, drawers = "open_the_drawer", "open_drawer", ("upper",)

    def plan(self, ctx):
        segs = super().plan(ctx)
        self.instruction = "Open the Drawer."
        return segs


class CloseTheDrawer(CloseDrawer):
    name, kind, drawers = "close_the_drawer", "close_drawer", ("upper",)

    def plan(self, ctx):
        segs = super().plan(ctx)
        self.instruction = "Close the Drawer."
        return segs


# 트롤리 원자 작업 8 개 (models/atomic_tasks.json 과 같이 쓴다)
ATOMIC = [OpenTheDrawer, CloseTheDrawer, PouchToTray, SachetToTray, CreamToTray, EyeDropToTray, TabletToCup,
          StickToTray]
TASKS = {t.name: t for t in (Pick, PickPlace, PlaceIn, OpenDrawer, CloseDrawer, PressBell, *ATOMIC)}
