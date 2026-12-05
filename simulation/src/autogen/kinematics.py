"""SO-101 그리퍼 자세 IK 와 자세 도우미.

그리퍼 끝 site (so101_gripperframe) 의 로컬 축
    +x : 접근 방향 (손목에서 손가락 끝 쪽)
    +z : 벌어지는 방향. 두 손가락이 ±z 쪽에서 대칭으로 닫힌다 (물체 중심을 site 원점에 둔다)
    site 원점은 두 패드 사이 가운데. 패드 끝은 +x 로 tip_ext(그리퍼 각) 만큼 더 나가 있다 (링크가 도는 만큼 앞뒤로 움직인다)
"""

import mujoco
import numpy as np

from teleop.constants import JOINT_NAMES, MUJOCO_JOINT_RANGE

PREFIX = "so101_"
EE_SITE = PREFIX + "gripperframe"
ARM = JOINT_NAMES[:5]  # IK 로 푸는 관절 (그리퍼 제외)

# 그리퍼 각도 (rad). closed 는 리더 매핑의 gripper_closed_safe 와 같다
GRIP_CLOSED = -0.1
GRIP_RANGE = MUJOCO_JOINT_RANGE["gripper"]

# 손목 회전 제한: 카메라가 정면(위)을 보는 각도에서 양쪽 70도 (실물은 선 때문에 더 못 돈다)
WRIST_ROLL_FRONT, WRIST_ROLL_LIMIT = np.radians(-2.1), np.radians(70)
ARM_RANGE = {**MUJOCO_JOINT_RANGE, "wrist_roll": (WRIST_ROLL_FRONT - WRIST_ROLL_LIMIT, WRIST_ROLL_FRONT + WRIST_ROLL_LIMIT)}

# 평행 링크 그리퍼 (so101.xml, assets/linkage_gripper): 링크 각 = LINK_RATIO * 그리퍼 각 + LINK_0
LINK_RATIO = 0.6246
LINK_0 = LINK_RATIO * 0.1 - 0.6288
LINK_LEN, PIN_X, PAD_X = 0.034, 0.0468, 0.0265  # 링크 길이, 핀 x, 핀에서 패드 안쪽 면까지
TIP_BASE = 0.069 + 0.0296 - 0.1215  # (핀 y + 핀에서 패드 끝) - site y
LINK_JOINTS = [f"{n}_{i}" for i in (1, 2) for n in ("link", "finger", "bar")]


def gap_for_grip(g: float) -> float:
    """그리퍼 각도(rad) -> 두 패드 사이 간격(m)."""
    return 2 * (PIN_X - PAD_X + LINK_LEN * np.sin(LINK_0 + LINK_RATIO * g))


def grip_for_gap(gap: float) -> float:
    """두 패드 사이 간격(m) -> 그리퍼 각도(rad)."""
    s = np.clip((gap / 2 - PIN_X + PAD_X) / LINK_LEN, -0.63, 0.53)
    return float(np.clip((np.arcsin(s) - LINK_0) / LINK_RATIO, -0.17, 1.74))


def tip_ext(g: float) -> float:
    """site 원점에서 패드 끝까지 거리 (m, 접근 방향)."""
    return float(TIP_BASE + LINK_LEN * np.cos(LINK_0 + LINK_RATIO * g))


def frame(approach, close) -> np.ndarray:
    """접근 방향과 집는 방향으로 site 회전행렬을 만든다 (close 는 approach 에 수직으로 맞춘다)."""
    a = np.asarray(approach, float)
    a /= np.linalg.norm(a)
    c = np.asarray(close, float)
    c = c - a * (c @ a)
    c /= np.linalg.norm(c)
    return np.column_stack([a, np.cross(c, a), c])


def top_down(yaw: float) -> np.ndarray:
    """위에서 수직으로 내려가는 자세. yaw = 집는 방향(+z)의 월드 방위각."""
    return frame([0, 0, -1], [np.cos(yaw), np.sin(yaw), 0])


def tilted(yaw_close: float, pitch: float, azimuth: float) -> np.ndarray:
    """수직에서 pitch 만큼 azimuth 방향(로봇에서 바깥쪽)으로 기울여 내려가는 자세."""
    a = np.array([np.sin(pitch) * np.cos(azimuth), np.sin(pitch) * np.sin(azimuth), -np.cos(pitch)])
    return frame(a, [np.cos(yaw_close), np.sin(yaw_close), 0])


def rot_err(R_cur: np.ndarray, R_tgt: np.ndarray) -> np.ndarray:
    """R_cur 을 R_tgt 로 돌리는 월드 좌표 회전 벡터."""
    q_err = np.zeros(4)
    q_cur, q_tgt = np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(q_cur, R_cur.reshape(-1))
    mujoco.mju_mat2Quat(q_tgt, R_tgt.reshape(-1))
    q_inv = np.zeros(4)
    mujoco.mju_negQuat(q_inv, q_cur)
    mujoco.mju_mulQuat(q_err, q_tgt, q_inv)
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q_err, 1.0)
    return v


def slerp(R0: np.ndarray, R1: np.ndarray, t: float) -> np.ndarray:
    v = rot_err(R0, R1) * t
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, v / (np.linalg.norm(v) + 1e-12), np.linalg.norm(v))
    q0 = np.zeros(4)
    mujoco.mju_mat2Quat(q0, R0.reshape(-1))
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, q, q0)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, out)
    return R.reshape(3, 3)


class Arm:
    """씬 모델 하나에 붙어서 관절 주소, FK, IK 를 제공한다.

    IK 는 별도 MjData 로 계산하므로 시뮬레이션 상태를 건드리지 않는다.
    """

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site = model.site(EE_SITE).id
        self.qadr = np.array([int(model.joint(PREFIX + j).qposadr[0]) for j in JOINT_NAMES])
        self.dadr = np.array([int(model.joint(PREFIX + j).dofadr[0]) for j in JOINT_NAMES])
        self.act = np.array([model.actuator(PREFIX + j).id for j in JOINT_NAMES])
        self.lo = np.array([ARM_RANGE[j][0] for j in JOINT_NAMES])
        self.hi = np.array([ARM_RANGE[j][1] for j in JOINT_NAMES])
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        root = model.body(PREFIX + "base").id
        self.robot_bodies = {b for b in range(model.nbody) if self._under(b, root)}
        self.link_adr = np.array([int(model.joint(PREFIX + j).qposadr[0]) for j in LINK_JOINTS])
        self.jaw_bodies = {model.body(PREFIX + n).id for n in ("link_1", "finger_1", "link_2", "finger_2")}
        self.base_pos = None

    def _under(self, b: int, root: int) -> bool:
        while b > 0:
            if b == root:
                return True
            b = self.model.body_parentid[b]
        return False

    def set_q(self, d: mujoco.MjData, q: np.ndarray) -> None:
        """관절 6개를 쓰고, 그리퍼 링크(equality 로 묶인 관절)도 같은 각도에 맞춘다."""
        d.qpos[self.qadr] = q
        d.qpos[self.link_adr] = LINK_RATIO * q[5]

    def fk(self, q: np.ndarray, data: mujoco.MjData | None = None) -> tuple[np.ndarray, np.ndarray]:
        d = data or self.data
        self.set_q(d, q)
        mujoco.mj_kinematics(self.model, d)
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()

    def ee(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        return data.site_xpos[self.site].copy(), data.site_xmat[self.site].reshape(3, 3).copy()

    def ik(self, q0: np.ndarray, pos: np.ndarray, R: np.ndarray | None, iters: int = 60,
           rot_weight: float = 0.15, damping: float = 0.02, tol: float = 1e-3) -> tuple[np.ndarray, float, float]:
        """감쇠 최소제곱 IK -> (관절 6개, 위치 오차 m, 자세 오차 rad). q0 의 그리퍼 값은 그대로 둔다.

        5 자유도 팔이라 모든 자세를 맞출 수는 없다. 위치를 우선하고 자세는 rot_weight 만큼만 당긴다.
        """
        q = np.array(q0, float).copy()
        d = self.data
        ep, er = np.zeros(3), np.zeros(3)
        best, stall = np.inf, 0
        for _ in range(iters):
            p, Rc = self.fk(q)
            ep = pos - p
            er = rot_err(Rc, R) if R is not None else np.zeros(3)
            if np.linalg.norm(ep) < tol and np.linalg.norm(er) < 10 * tol:
                break
            err = np.linalg.norm(ep) + rot_weight * np.linalg.norm(er)
            if err < 0.995 * best:
                best, stall = err, 0
            else:
                stall += 1
                if stall > 8:  # 더 나아지지 않음 (안 닿는 자세)
                    break
            mujoco.mj_comPos(self.model, d)
            mujoco.mj_jacSite(self.model, d, self.jacp, self.jacr, self.site)
            Jp, Jr = self.jacp[:, self.dadr[:5]], self.jacr[:, self.dadr[:5]]
            if R is None:
                J, e = Jp, ep
            else:
                J, e = np.vstack([Jp, rot_weight * Jr]), np.concatenate([ep, rot_weight * er])
            dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(len(e)), e)
            step = np.linalg.norm(dq)
            if step > 0.3:
                dq *= 0.3 / step
            q[:5] = np.clip(q[:5] + dq, self.lo[:5], self.hi[:5])
        p, Rc = self.fk(q)
        return q, float(np.linalg.norm(pos - p)), float(np.linalg.norm(rot_err(Rc, R))) if R is not None else 0.0

    def ik_multi(self, q0: np.ndarray, pos: np.ndarray, R: np.ndarray | None, rng: np.random.Generator,
                 seeds: int = 6, **kw) -> tuple[np.ndarray, float, float]:
        """q0 에서 먼저 풀고, 안 되면 무작위 시작점 몇 개로 다시 푼다. 가장 나은 해를 돌려준다."""
        best = self.ik(q0, pos, R, **kw)
        for _ in range(seeds):
            if best[1] < 3e-3 and best[2] < 0.08:
                break
            s = np.array(q0, float).copy()
            s[:5] = rng.uniform(self.lo[:5] * 0.7, self.hi[:5] * 0.7)
            s[0] = np.arctan2(pos[1] - self.shoulder()[1], pos[0] - self.shoulder()[0])
            cand = self.ik(s, pos, R, iters=120, **kw)
            if cand[1] + 0.05 * cand[2] < best[1] + 0.05 * best[2]:
                best = cand
        return best

    def shoulder(self) -> np.ndarray:
        if self.base_pos is None:
            mujoco.mj_kinematics(self.model, self.data)
            self.base_pos = self.data.xpos[self.model.body(PREFIX + "shoulder").id].copy()
        return self.base_pos

    def clip(self, q: np.ndarray) -> np.ndarray:
        return np.clip(q, self.lo, self.hi)
