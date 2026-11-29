"""MLP 학습용 피처 파일 (에피소드 1개 = .npz 1개) 읽기, 라벨, 분할.

.npz 안의 값
    feat         [T, 2048] float32   backbone 출력 풀링 (mlp.pool_features)
    t            [T]                 에피소드 시작부터의 시각 (초), 증가하는 순서
    instruction  문자열               추론에 쓴 지시문 (task.json 의 문장 그대로)
    success      bool                성공한 에피소드인지
    done_time    float (선택)         완료된 시각 (초). 롤아웃처럼 직접 표시한 경우

라벨 (1 완료, 0 미완료, -1 학습 제외)
    성공: done_time 부터 1, 그 직전 ambiguous 초는 -1, 나머지 0.
          done_time 이 없으면 마지막 tail 초를 완료로 본다 (시연은 작업을 끝내고 녹화를 멈추므로).
    실패: 전부 0.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TASK_FILE = Path(__file__).resolve().parent / "task.json"


@dataclass
class Episode:
    name: str
    feat: np.ndarray
    t: np.ndarray
    instruction: str
    success: bool
    done_time: float | None  # 실패 에피소드는 None
    label: np.ndarray


def load_tasks(path: Path = TASK_FILE) -> list[str]:
    tasks = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(tasks, list) or not all(isinstance(s, str) for s in tasks) or len(set(tasks)) != len(tasks):
        raise ValueError(f"{path} 는 겹치지 않는 문자열 리스트여야 합니다.")
    return tasks


def make_label(t: np.ndarray, done_time: float | None, ambiguous: float) -> np.ndarray:
    if done_time is None:
        return np.zeros(len(t), np.int8)
    label = np.where(t >= done_time, 1, 0).astype(np.int8)
    label[(t >= done_time - ambiguous) & (t < done_time)] = -1
    return label


def load_episode(path: Path, tasks: list[str], feat_dim: int, tail: float, ambiguous: float) -> Episode:
    with np.load(path, allow_pickle=False) as z:
        feat, t = z["feat"].astype(np.float32), z["t"].astype(np.float64)
        instruction, success = str(z["instruction"]), bool(z["success"])
        done = float(z["done_time"]) if "done_time" in z.files else None
    if feat.ndim != 2 or feat.shape[1] != feat_dim or len(feat) == 0 or t.shape != (len(feat),):
        raise ValueError(f"{path}: feat {feat.shape}, t {t.shape} (feat 은 [T, {feat_dim}], t 는 [T])")
    if not np.isfinite(feat).all() or not np.isfinite(t).all():
        raise ValueError(f"{path}: NaN 또는 inf 가 있습니다.")
    if (np.diff(t) <= 0).any():
        raise ValueError(f"{path}: t 가 증가하는 순서가 아닙니다.")
    if instruction not in tasks:
        raise ValueError(f"{path}: task.json 에 없는 지시문입니다: {instruction!r}")
    if not success:
        done = None
    else:
        done = t[-1] - tail if done is None else done
        if not t[0] < done <= t[-1]:
            raise ValueError(f"{path}: 완료 시각 {done:.2f} s 가 에피소드 ({t[0]:.2f}~{t[-1]:.2f} s) 밖입니다.")
    return Episode(str(path), feat, t, instruction, success, done, make_label(t, done, ambiguous))


def load_episodes(root: Path, feat_dim: int, tail: float, ambiguous: float, tasks: list[str] | None = None) -> list[Episode]:
    files = sorted(Path(root).rglob("*.npz"))
    if not files:
        raise SystemExit(f"피처 파일(.npz)이 없습니다: {root}")
    tasks = tasks or load_tasks()
    return [load_episode(f, tasks, feat_dim, tail, ambiguous) for f in files]


def split_episodes(episodes: list[Episode], val_ratio: float, seed: int) -> tuple[list[Episode], list[Episode]]:
    """에피소드 단위 분할. (지시문, 성공 여부) 묶음마다 같은 비율로 나누고, 1개뿐인 묶음은 학습에만 쓴다."""
    rng = np.random.default_rng(seed)
    groups: dict[tuple[str, bool], list[Episode]] = {}
    for e in episodes:
        groups.setdefault((e.instruction, e.success), []).append(e)
    train, val = [], []
    for key in sorted(groups):
        g = [groups[key][i] for i in rng.permutation(len(groups[key]))]
        n = min(max(1, round(len(g) * val_ratio)), len(g) - 1)
        val += g[:n]
        train += g[n:]
    return train, val


def stack(episodes: list[Episode]) -> tuple[np.ndarray, np.ndarray]:
    """학습에 쓰는 (라벨이 -1 이 아닌) 샘플만 이어 붙인다."""
    feat = np.concatenate([e.feat[e.label >= 0] for e in episodes])
    label = np.concatenate([e.label[e.label >= 0] for e in episodes])
    return feat, label.astype(np.float32)


def resample(t: np.ndarray, period: float) -> np.ndarray:
    """실제 추론 주기(period 초)로 볼 때 쓰게 되는 샘플들의 번호. 연속 K 번의 뜻을 런타임과 맞춘다."""
    idx, next_t = [], t[0]
    for i, ti in enumerate(t):
        if ti >= next_t - 1e-6:
            idx.append(i)
            next_t = ti + period
    return np.array(idx)
