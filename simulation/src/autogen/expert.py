"""스크립트 전문가: 구간(Segment) 목록을 따라 팔을 움직이고, 매 틱의 상태를 기록한다.

구간 종류
    joint : 관절 공간 min-jerk (자유 이동. 사람처럼 곡선으로 움직인다)
    cart  : 끝점 공간 min-jerk + 자세 slerp, 매 틱 IK (내려가기/들기/옮기기처럼 경로가 중요한 구간)
    hold  : 제자리 (그리퍼만 움직일 수 있다)

모든 구간은 그리퍼 목표를 가질 수 있고, 그리퍼는 구간 시간 동안 min-jerk 로 따라간다.
"""

from dataclasses import dataclass, field

import mujoco
import numpy as np

from autogen.kinematics import Arm, slerp


def min_jerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s**3 * (10 - 15 * s + 6 * s * s)


@dataclass
class Segment:
    kind: str  # joint | cart | hold
    duration: float
    phase: str  # 기록용 구간 이름 (approach, descend, grasp, lift, transport, place, release, retreat, ...)
    q: np.ndarray | None = None  # joint 목표 (팔 5개만 쓴다)
    pos: np.ndarray | None = None  # cart 목표 끝점
    R: np.ndarray | None = None  # cart 목표 자세 (None 이면 시작 자세 유지)
    grip: float | None = None  # 그리퍼 목표 (rad). None 이면 그대로
    via: np.ndarray | None = None  # cart: 경로 가운데에 더할 오프셋 (곡선 경로)
    precise: bool = False  # 노이즈를 줄일 구간
    extra: dict = field(default_factory=dict)


class PlanError(RuntimeError):
    """실행 중 IK 가 목표를 못 따라가는 등, 이 계획으로는 에피소드를 만들 수 없을 때."""


class Executor:
    """Segment 를 틱 단위 관절 목표로 바꾼다. step() 한 번 = 한 틱 (1/fps 초)."""

    def __init__(self, arm: Arm, q_start: np.ndarray, fps: int, noise, ik_tol: float = 0.012):
        self.arm = arm
        self.dt = 1.0 / fps
        self.noise = noise
        self.q_cmd = np.array(q_start, float).copy()  # 노이즈 없는 계획 값
        self.ik_tol = ik_tol
        self.segments: list[Segment] = []
        self.k = 0  # 현재 구간 번호
        self.t = 0.0  # 구간 안 시간
        self._begin = None

    def extend(self, segs: list[Segment]) -> None:
        self.segments.extend(segs)

    @property
    def done(self) -> bool:
        return self.k >= len(self.segments)

    @property
    def phase(self) -> str:
        return self.segments[min(self.k, len(self.segments) - 1)].phase if self.segments else "idle"

    def _start_segment(self, seg: Segment) -> None:
        p, R = self.arm.fk(self.q_cmd)
        self._begin = {"q": self.q_cmd.copy(), "pos": p, "R": R}

    def step(self) -> tuple[np.ndarray, np.ndarray, str, bool]:
        """-> (노이즈 더한 명령, 노이즈 없는 명령, 구간 이름, 정밀 구간 여부)."""
        if self.done:
            n = self.noise.step(self.dt, True)
            return self.arm.clip(self.q_cmd + n), self.q_cmd.copy(), "end", True
        seg = self.segments[self.k]
        if self._begin is None:
            self._start_segment(seg)
        self.t += self.dt
        s = min_jerk(self.t / max(seg.duration, 1e-6))
        b = self._begin
        q = self.q_cmd.copy()
        if seg.kind == "joint":
            q[:5] = b["q"][:5] + s * (seg.q[:5] - b["q"][:5])
        elif seg.kind == "cart":
            pos = b["pos"] + s * (seg.pos - b["pos"])
            if seg.via is not None:
                pos = pos + np.sin(np.pi * s) * seg.via
            R = slerp(b["R"], seg.R, s) if seg.R is not None else b["R"]
            q_new, pe, _ = self.arm.ik(q, pos, R, iters=30)
            if pe > self.ik_tol:
                raise PlanError(f"IK 가 경로를 못 따라감 ({seg.phase}, 오차 {pe * 1000:.1f} mm)")
            q[:5] = q_new[:5]
        if seg.grip is not None:
            q[5] = b["q"][5] + s * (seg.grip - b["q"][5])
        self.q_cmd = q
        phase, precise = seg.phase, seg.precise
        if self.t >= seg.duration - 1e-9:
            self.k += 1
            self.t = 0.0
            self._begin = None
        n = self.noise.step(self.dt, precise)
        return self.arm.clip(q + n), q.copy(), phase, precise
