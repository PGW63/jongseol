"""SO-101 그리퍼 자세 IK 와 자세 도우미.

그리퍼 끝 site (so101_gripperframe) 의 로컬 축
    +x : 접근 방향 (손목에서 손가락 끝 쪽)
    +z : 집는 방향. 고정 조(fixed jaw)는 z = -0.02 에 있고, 움직이는 조가 +z 쪽에서 닫혀 온다.
    site 원점은 손가락 끝 높이 (조 사이)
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
# 고정 조 안쪽 면의 site 로컬 z. 폭 w 인 물체를 잡으려면 물체 중심을 z = FIXED_JAW_Z + w/2 에 둔다
FIXED_JAW_Z = -0.019


def grip_for_gap(gap: float) -> float:
    """조 사이 간격(m) -> 그리퍼 각도(rad). 시뮬레이션에서 잰 값을 선형 보간."""
    angles = np.array([-0.17, -0.1, 0.0, 0.3, 0.6, 0.8, 1.0, 1.2, 1.5, 1.74])
    gaps = np.array([0.0046, 0.0089, 0.0163, 0.0392, 0.0614, 0.0755, 0.0889, 0.1013, 0.1181, 0.1296])
    return float(np.interp(gap, gaps, angles))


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
        self.lo = np.array([MUJOCO_JOINT_RANGE[j][0] for j in JOINT_NAMES])
        self.hi = np.array([MUJOCO_JOINT_RANGE[j][1] for j in JOINT_NAMES])
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        root = model.body(PREFIX + "base").id
        self.robot_bodies = {b for b in range(model.nbody) if self._under(b, root)}
        self.jaw_bodies = {model.body(PREFIX + "gripper").id, model.body(PREFIX + "moving_jaw_so101_v1").id}
        self.base_pos = None

    def _under(self, b: int, root: int) -> bool:
        while b > 0:
            if b == root:
                return True
            b = self.model.body_parentid[b]
        return False

    def fk(self, q: np.ndarray, data: mujoco.MjData | None = None) -> tuple[np.ndarray, np.ndarray]:
        d = data or self.data
        d.qpos[self.qadr] = q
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
        for _ in range(iters):
            p, Rc = self.fk(q)
            ep = pos - p
            er = rot_err(Rc, R) if R is not None else np.zeros(3)
            if np.linalg.norm(ep) < tol and np.linalg.norm(er) < 10 * tol:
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
