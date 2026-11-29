"""학습한 완료 판정 MLP 를 피처 파일에 돌려 본다 (client.py 의 B-2 3)~4) 와 같은 계산).

    ../.venv/bin/python src/completion/infer_mlp.py --model outputs/runs/mlp/mlp.pt --input <피처.npz>
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 이 파일을 바로 실행해도 다른 폴더를 찾게 한다
from completion.feature_data import resample  # noqa: E402
from completion.mlp import CompletionDetector, CompletionPredictor  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--input", type=Path, required=True, help="피처 .npz 파일")
    ap.add_argument("--threshold", type=float, help="기본: 학습 때 고른 값")
    ap.add_argument("--k", type=int, help="기본: 학습 때 값")
    ap.add_argument("--infer-period", type=float, default=0.27)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    pred = CompletionPredictor.load(args.model, args.device)
    threshold = pred.threshold if args.threshold is None else args.threshold
    detector = CompletionDetector(threshold, pred.k if args.k is None else args.k)
    with np.load(args.input, allow_pickle=False) as z:
        feat, t, instruction = z["feat"], z["t"], str(z["instruction"])
    print(f"지시문: {instruction}\n임계값 {detector.threshold}, 연속 K = {detector.k}")
    fired, took = None, []
    for i in resample(t, args.infer_period):
        start = time.perf_counter()
        prob = pred.predict(feat[i])
        took.append(time.perf_counter() - start)
        done = detector.update(prob)
        print(f"  t {t[i]:6.2f} s  완료 확률 {prob:.3f}  연속 {detector.count}")
        if done:
            fired = t[i]
            break
    print(f"완료 판정: {fired:.2f} s" if fired is not None else "완료 판정 없음")
    print(f"MLP 추론 시간 중앙값 {np.median(took) * 1000:.2f} ms")


if __name__ == "__main__":
    main()
