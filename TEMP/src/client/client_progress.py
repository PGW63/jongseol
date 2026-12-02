"""B (progress 판정판): client.py 와 같은데, 완료 판정을 MLP 대신 GR00T get_action 의 "progress" 출력으로 한다. 새 파일.

client.py 는 고치지 않는다. 그대로 import 해서
    - 피처 메시지에서 "feat" 대신 "progress" (A 가 action["progress"][0, 7] 을 실어 보낸다) 를 읽고
    - MLP 확률 대신 그 progress 를 써서, progress >= --threshold (기본 0.9) 가 연속 --k 번(기본 1)이면 완료로 본다.
지시문 비교, id 중복 제거, 같은 Subtask 연속일 때의 armed 규칙, timeout, 신호, stop 은 client.py 그대로다.
학습할 것 없음. --mlp 도 필요 없다.

    python src/client/client_progress.py --serve [--threshold 0.9] [--k 1]          # STT 계획을 받아 실행 (상주)
    python src/client/client_progress.py --plan outputs/plan.json                    # 저장한 리스트로 1번
"""
import sys
from pathlib import Path

import msgpack
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import client.client as B  # noqa: E402  (원본 B)
from completion.mlp import CompletionDetector  # noqa: E402


def unpack_progress(data: bytes) -> tuple[int, str, np.ndarray]:
    """피처 메시지 -> (id, instruction, [progress]). progress 가 없으면 ValueError (B 가 그 메시지를 버린다)."""
    try:
        m = msgpack.unpackb(data)
        msg_id, instruction, progress = m["id"], m["instruction"], float(m["progress"])
    except Exception as e:
        raise ValueError(f"progress 메시지 형식이 다릅니다 (A 를 run_so101_server_feat.py 로 띄웠나요?): {type(e).__name__} {e}") from e
    if type(msg_id) is not int or not isinstance(instruction, str):
        raise ValueError("메시지의 id 나 instruction 형식이 다릅니다.")
    return msg_id, instruction, np.array([progress], np.float32)


class ProgressPredictor:
    """CompletionPredictor 자리에 들어간다. predict() 는 progress 를 그대로 돌려준다."""

    def __init__(self, threshold: float, k: int):
        self.threshold, self.k = threshold, k

    def predict(self, x: np.ndarray) -> float:
        p = float(np.asarray(x).reshape(-1)[0])
        if not np.isfinite(p):
            raise ValueError("progress 가 NaN/inf 입니다.")
        return p

    def make_detector(self) -> CompletionDetector:
        return CompletionDetector(self.threshold, self.k)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--threshold", type=float, default=0.9, help="progress 가 이 값 이상이면 완료 (기본 0.9)")
    ap.add_argument("--k", type=int, default=1, help="연속 몇 번 이상이어야 완료로 볼지 (기본 1)")
    mine, rest = ap.parse_known_args()

    predictor = ProgressPredictor(mine.threshold, mine.k)
    B.unpack_feature = unpack_progress  # SubtaskLoop.is_done 이 이 이름으로 메시지를 푼다
    B.CompletionPredictor.load = staticmethod(lambda *a, **k: predictor)  # MLP 를 읽는 대신 progress 판정
    # client.main 은 --mlp 파일이 있는지 확인하므로, 있는 파일(이 파일)을 넘긴다. 내용은 읽지 않는다
    sys.argv = [sys.argv[0], "--mlp", __file__] + rest
    print(f"[progress] 완료 판정: progress >= {mine.threshold} 연속 {mine.k} 번 (MLP 안 씀)")
    B.main()


if __name__ == "__main__":
    main()
