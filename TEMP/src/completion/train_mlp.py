"""완료 판정 MLP 학습 (아키텍처 E).

    ../.venv/bin/python src/completion/train_mlp.py --data <피처 폴더> --out outputs/runs/mlp

에피소드 단위로 나눠 BCE 로 학습하고, 검증 손실이 가장 낮은 가중치를 저장한다.
그다음 검증 에피소드를 실제 추론 주기로 흘려보면서 (연속 K 번 규칙 그대로) 임계값을 고른다.

출력 (--out)
    mlp.pt        가중치 + 구조 + 임계값 + K (mlp.CompletionPredictor.load 로 읽는다)
    metrics.json  설정, 분할, 지표
피처 파일 형식과 라벨 규칙은 feature_data.py 참고.
"""

import argparse
import sys
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 이 파일을 바로 실행해도 다른 폴더를 찾게 한다
from common.paths import OUTPUTS  # noqa: E402
from completion.feature_data import Episode, load_episodes, resample, split_episodes, stack  # noqa: E402
from completion.mlp import FEAT_DIM, HIDDEN_DIM, CompletionDetector, CompletionMLP, CompletionPredictor, pick_device  # noqa: E402


def auroc(label: np.ndarray, score: np.ndarray) -> float:
    """동점은 평균 순위로 처리."""
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    pos = label == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((rank[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def frame_metrics(label: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    hit, pos = prob >= threshold, label == 1
    tp, fp, fn, tn = (hit & pos).sum(), (hit & ~pos).sum(), (~hit & pos).sum(), (~hit & ~pos).sum()
    return {"accuracy": float((tp + tn) / len(label)), "precision": float(tp / max(tp + fp, 1)),
            "recall": float(tp / max(tp + fn, 1)), "false_positive_rate": float(fp / max(fp + tn, 1)),
            "auroc": auroc(label, prob)}


def online_metrics(episodes: list[Episode], probs: list[np.ndarray], threshold: float, k: int, ambiguous: float,
                   period: float) -> dict:
    """에피소드를 런타임처럼 흘려봤을 때. early: 완료 전(애매 구간보다 앞)에 완료 판정, false: 실패 에피소드를 완료 판정."""
    out = {"success": 0, "detected": 0, "early": 0, "missed": 0, "fail": 0, "false": 0}
    delays = []
    for e, p in zip(episodes, probs):
        det, fired = CompletionDetector(threshold, k), None
        for i in resample(e.t, period):
            if det.update(p[i]):
                fired = e.t[i]
                break
        if e.done_time is None:
            out["fail"] += 1
            out["false"] += fired is not None
            continue
        out["success"] += 1
        if fired is None:
            out["missed"] += 1
        elif fired < e.done_time - ambiguous:
            out["early"] += 1
        else:
            out["detected"] += 1
            delays.append(fired - e.done_time)
    out["mean_delay_s"] = float(np.mean(delays)) if delays else None
    return out


def choose_threshold(episodes, probs, k, ambiguous, period) -> float:
    """잘못 넘어가는 것(early, false)이 가장 적고, 그중 놓치는 것이 가장 적은 임계값. 동점이면 그 가운데 값."""
    grid = np.round(np.arange(0.05, 1.0, 0.05), 2)
    scores = []
    for th in grid:
        m = online_metrics(episodes, probs, float(th), k, ambiguous, period)
        scores.append((m["early"] + m["false"] + m["missed"], m["early"] + m["false"]))
    best = min(scores)
    tied = [th for th, s in zip(grid, scores) if s == best]
    return float(tied[len(tied) // 2])


def train(args) -> tuple[CompletionMLP, dict]:
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    episodes = load_episodes(args.data, FEAT_DIM, args.tail, args.ambiguous)
    tr, va = split_episodes(episodes, args.val_ratio, args.seed)
    if not va:
        raise SystemExit("검증에 쓸 에피소드가 없습니다. (지시문, 성공 여부) 묶음마다 2개 이상 필요합니다.")
    xtr, ytr = stack(tr)
    xva, yva = stack(va)
    for name, y in (("학습", ytr), ("검증", yva)):
        if len(np.unique(y)) < 2:
            raise SystemExit(f"{name} 데이터에 완료/미완료 중 한쪽 라벨만 있습니다.")
    n_pos, n_neg = int(ytr.sum()), int((ytr == 0).sum())
    print(f"에피소드 학습 {len(tr)} / 검증 {len(va)} (실패 {sum(not e.success for e in episodes)} 개 포함), "
          f"학습 샘플 {len(ytr)} (완료 {n_pos}, 미완료 {n_neg}), 장치 {device}")
    if not any(not e.success for e in va):
        print("주의: 검증에 실패 에피소드가 없어서, 실패했는데 완료로 보는 오류(false)는 확인되지 않습니다.")
    if min(e.t[-1] - e.done_time for e in va if e.success) < (args.k - 1) * args.infer_period:
        print(f"주의: 완료 구간이 연속 {args.k} 번 ({(args.k - 1) * args.infer_period:.2f} s) 보다 짧은 검증 에피소드가 있습니다. "
              "그 에피소드는 완료를 못 잡은 것(missed)으로 나옵니다.")

    model = CompletionMLP(FEAT_DIM, args.hidden, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    # 완료 샘플이 적으므로 손실에서 비율을 맞춘다
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / n_pos, device=device))
    xtr_t, ytr_t = torch.from_numpy(xtr), torch.from_numpy(ytr)
    xva_t, yva_t = torch.from_numpy(xva).to(device), torch.from_numpy(yva).to(device)
    gen = torch.Generator().manual_seed(args.seed)
    best_loss, best_state, best_epoch, history = float("inf"), None, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(ytr_t), generator=gen).split(args.bs):
            x, y = xtr_t[idx].to(device), ytr_t[idx].to(device)
            loss = bce(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.inference_mode():
            val_loss = bce(model(xva_t), yva_t).item()
        history.append({"epoch": epoch, "train_loss": total / len(ytr_t), "val_loss": val_loss})
        if val_loss < best_loss:
            best_loss, best_epoch, best_state = val_loss, epoch, copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch % 10 == 0:
            print(f"  epoch {epoch:3d}  train {total / len(ytr_t):.4f}  val {val_loss:.4f}")
        if epoch - best_epoch >= args.patience:
            print(f"  epoch {epoch}: 검증 손실이 {args.patience} epoch 동안 안 줄어서 멈춤")
            break
    if best_state is None:
        raise SystemExit("검증 손실이 NaN 입니다. 학습률이나 피처를 확인하세요.")
    model.load_state_dict(best_state)

    pred = CompletionPredictor(model, 0.5, args.k, device)
    probs = [pred.predict_batch(e.feat) for e in va]
    threshold = args.threshold or choose_threshold(va, probs, args.k, args.ambiguous, args.infer_period)
    metrics = {
        "best_epoch": best_epoch, "val_loss": best_loss, "threshold": threshold, "k": args.k,
        "val_frame": frame_metrics(yva, pred.predict_batch(xva), threshold),
        "val_online": online_metrics(va, probs, threshold, args.k, args.ambiguous, args.infer_period),
        "val_online_by_task": {
            task: online_metrics([e for e in va if e.instruction == task], [p for e, p in zip(va, probs) if e.instruction == task],
                                 threshold, args.k, args.ambiguous, args.infer_period)
            for task in sorted({e.instruction for e in va})},
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "train_episodes": [e.name for e in tr], "val_episodes": [e.name for e in va], "history": history,
    }
    return model, metrics


def save(model: CompletionMLP, metrics: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "config": model.config,
                "threshold": metrics["threshold"], "k": metrics["k"]}, out / "mlp.pt")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="피처 .npz 폴더 (하위 폴더 포함)")
    ap.add_argument("--out", type=Path, default=OUTPUTS / "runs" / "mlp")
    ap.add_argument("--tail", type=float, default=1.0, help="done_time 이 없는 성공 에피소드에서 완료로 볼 마지막 구간 (초)")
    ap.add_argument("--ambiguous", type=float, default=1.0, help="완료 직전, 학습에서 뺄 구간 (초)")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--hidden", type=int, default=HIDDEN_DIM)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--k", type=int, default=3, help="연속 몇 번이면 완료로 볼지")
    ap.add_argument("--infer-period", type=float, default=0.27, help="런타임 추론 주기 초 (8스텝 / 30fps = 0.27)")
    ap.add_argument("--threshold", type=float, help="임계값을 직접 지정 (기본: 검증 에피소드로 고른다)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    model, m = train(args)
    save(model, m, args.out)
    f, o = m["val_frame"], m["val_online"]
    print(f"\n가장 좋은 epoch {m['best_epoch']}, 임계값 {m['threshold']}, 연속 K = {m['k']}")
    print(f"검증 (샘플 단위)   정확도 {f['accuracy']:.3f}  정밀도 {f['precision']:.3f}  재현율 {f['recall']:.3f}  AUROC {f['auroc']:.3f}")
    print(f"검증 (에피소드)    성공 {o['success']} 개 중 제때 {o['detected']}, 너무 일찍 {o['early']}, 놓침 {o['missed']}"
          f"   |   실패 {o['fail']} 개 중 완료로 오판 {o['false']}")
    if o["mean_delay_s"] is not None:
        print(f"                   완료 시각 대비 판정 {o['mean_delay_s']:+.2f} s")
    print("저장:", args.out / "mlp.pt")


if __name__ == "__main__":
    main()
