"""파이프라인 시험용 가짜 피처. 진짜 backbone 피처가 아니므로 여기서 나온 성능은 의미가 없다.

    ../.venv/bin/python src/completion/make_fake_features.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 이 파일을 바로 실행해도 다른 폴더를 찾게 한다
from common.paths import OUTPUTS  # noqa: E402
from completion.feature_data import load_tasks  # noqa: E402
from completion.mlp import FEAT_DIM  # noqa: E402


def fake_basis(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(완료 방향 [D], Subtask 마다의 벡터 [8, D]). fake_server.py 도 같은 값을 써야 학습한 MLP 가 통한다."""
    rng = np.random.default_rng([seed, 1])
    return rng.normal(size=FEAT_DIM), rng.normal(size=(len(load_tasks()), FEAT_DIM)) * 3


def make(out: Path, per_task: int = 12, fail_per_task: int = 3, fps: float = 10.0, signal: float = 1.0, seed: int = 0) -> None:
    """signal 0 이면 완료 여부와 무관한 피처 (누수가 없으면 AUROC 가 0.5 근처여야 한다)."""
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    done_dir, task_vecs = fake_basis(seed)
    for ti, task in enumerate(load_tasks()):
        task_vec = task_vecs[ti]
        for e in range(per_task + fail_per_task):
            success = e < per_task
            n = int(rng.uniform(6, 12) * fps)
            t = np.arange(n) / fps
            done_time = t[-1] - 1.0
            ramp = 1 / (1 + np.exp(-(t - done_time + 0.4) * 8)) if success else np.zeros(n)
            episode_vec = rng.normal(size=FEAT_DIM)
            feat = task_vec + episode_vec + rng.normal(size=(n, FEAT_DIM)) + signal * ramp[:, None] * done_dir
            np.savez(out / f"task{ti + 1}_ep{e:03d}.npz", feat=feat.astype(np.float32), t=t, instruction=task, success=success)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUTPUTS / "features_fake")
    ap.add_argument("--signal", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    make(a.out, signal=a.signal, seed=a.seed)
    print("저장:", a.out)
