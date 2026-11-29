"""사람 시연처럼 보이게 하는 관절 노이즈.

실물 텔레옵 데이터는 손떨림(빠른 성분)과 천천히 흐르는 자세 오차(느린 성분)가 섞여 있다.
둘 다 Ornstein-Uhlenbeck 과정으로 만들고, 정밀 구간(잡기/놓기)에서는 크기를 줄인다.
크기와 상관시간은 에피소드마다 새로 뽑으므로 "조작자"가 매번 조금씩 다르다.
"""

import numpy as np

# 관절별 상대 크기 (JOINT_NAMES 순). 어깨 쪽은 끝점 오차를 크게 키우므로 작게 둔다
JOINT_WEIGHT = np.array([0.6, 0.6, 0.8, 1.0, 1.3, 0.0])


class OU:
    def __init__(self, rng: np.random.Generator, sigma: np.ndarray, tau: float):
        self.rng, self.sigma, self.tau = rng, sigma, tau
        self.x = rng.normal(0, 1, len(sigma)) * sigma

    def step(self, dt: float) -> np.ndarray:
        a = dt / self.tau
        self.x += -a * self.x + self.sigma * np.sqrt(2 * a) * self.rng.normal(0, 1, len(self.sigma))
        return self.x


class JointNoise:
    """step(dt, precise) -> 관절 6개에 더할 값 (rad)."""

    def __init__(self, rng: np.random.Generator, scale: float = 1.0):
        self.scale = scale
        deg = np.pi / 180
        self.params = {
            "fast_deg": float(rng.uniform(0.15, 0.6) * scale),
            "fast_tau": float(rng.uniform(0.06, 0.2)),
            "slow_deg": float(rng.uniform(0.3, 1.2) * scale),
            "slow_tau": float(rng.uniform(0.5, 1.5)),
            "grip": float(rng.uniform(0.0, 0.03) * scale),
            "precise_gain": float(rng.uniform(0.25, 0.5)),
        }
        p = self.params
        self.fast = OU(rng, JOINT_WEIGHT * p["fast_deg"] * deg, p["fast_tau"])
        self.slow = OU(rng, JOINT_WEIGHT * p["slow_deg"] * deg, p["slow_tau"])
        self.grip = OU(rng, np.array([p["grip"]]), 0.3)
        self.gain = 1.0

    def step(self, dt: float, precise: bool) -> np.ndarray:
        if self.scale <= 0:
            return np.zeros(6)
        # 구간이 바뀔 때 노이즈가 튀지 않게 이득을 천천히 바꾼다
        target = self.params["precise_gain"] if precise else 1.0
        self.gain += (target - self.gain) * min(1.0, dt / 0.3)
        n = (self.fast.step(dt) + self.slow.step(dt)) * self.gain
        n[5] = self.grip.step(dt)[0]
        return n
