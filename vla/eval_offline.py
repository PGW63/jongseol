"""학습된 정책을 시험 에피소드 위에서 오프라인(open-loop)으로 평가한다. 로봇 없이 돈다.

    1. 키 점검      : 정책이 기대하는 카메라/상태 키와 데이터셋 키, 청크 길이를 출력
    2. open-loop    : 에피소드를 stride 프레임마다 끊어 액션 청크를 예측하고 정답(이후 H 프레임)과 비교
                      관절별 오차(도), 시작 2 초 구간 오차(시작 자세에서 물체로 가는 부분), 그리퍼 닫힘 시점 차이
    3. 입력 지우기  : (--ablate) 카메라 하나씩 검게, 상태 0, 다른 작업 문장. 오차가 안 변하면 그 입력을 안 쓰는 것
    4. 그림         : 앞 몇 에피소드의 관절 궤적(검정)과 예측 청크(빨강)

결과: <out>/episodes.jsonl (에피소드마다 지표 + 출처/작업/시작 자세 방식) , summary.json , ep*.png
여러 모델 비교는 compare.py.

python vla/eval_offline.py --policy /media/.../vla_runs/real/checkpoints/last/pretrained_model --out vla/results/real
python vla/eval_offline.py --policy ... --split real_test --episodes 3 7 --ablate      # 일부만, 입력 지우기 포함
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MERGED, RENAME, SPLITS  # noqa: E402

JOINTS = ["pan", "lift", "elbow", "wflex", "wroll", "grip"]
GRIP_CLOSED = 15.0  # 그리퍼 0~100 에서 이 값보다 작으면 닫힘
EARLY = 50  # 시작 2 초 (25 fps)


def load_policy(path: str, device: str):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.device = device
    policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg).to(device).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=path,
                                         preprocessor_overrides={"device_processor": {"device": device}})
    return cfg, policy, pre, post


def report_keys(cfg, ds, rename: dict) -> list[str]:
    want = {k: tuple(v.shape) for k, v in cfg.input_features.items()}
    have = {rename.get(k, k): tuple(v["shape"]) for k, v in ds.meta.features.items() if k.startswith("observation.")}
    print(f"[policy] type={cfg.type} chunk_size={getattr(cfg, 'chunk_size', None)} "
          f"n_action_steps={getattr(cfg, 'n_action_steps', None)}")
    print("[policy inputs]", want)
    print("[dataset obs, renamed]", have)
    missing = [k for k in want if k not in have]
    if missing:
        sys.exit(f"!! 정책이 원하는데 데이터셋에 없는 키: {missing}  (--rename 확인)")
    return [k for k in want if "image" in k]


def make_obs(item: dict, rename: dict, task: str | None, blank: str | None, zero_state: bool) -> dict:
    obs = {}
    for k, v in item.items():
        if not k.startswith("observation."):
            continue
        k = rename.get(k, k)
        v = v.clone()
        if (blank and k == blank) or (zero_state and k == "observation.state"):
            v.zero_()
        obs[k] = v
    obs["task"] = task if task is not None else item["task"]
    return obs


@torch.no_grad()
def predict_chunk(policy, pre, post, obs: dict) -> np.ndarray:
    policy.reset()
    chunk = policy.predict_action_chunk(pre(obs))  # (1, H, D) 정규화된 값
    return post(chunk).squeeze(0).float().cpu().numpy()


def episode_rows(ds, ep: int) -> np.ndarray:
    if not hasattr(ds, "_ep_col"):
        ds._ep_col = np.asarray(ds.hf_dataset["episode_index"])
    return np.where(ds._ep_col == ep)[0]


def run_episode(ds, ep, policy, pre, post, rename, stride, **ablate):
    rows = episode_rows(ds, ep)
    gt = np.stack([np.asarray(a) for a in ds.hf_dataset.select(rows)["action"]])
    preds = [(t, predict_chunk(policy, pre, post, make_obs(ds[int(rows[t])], rename, **ablate)))
             for t in range(0, len(rows), stride)]
    return gt, preds


def chunk_errors(gt: np.ndarray, preds, horizon: int) -> np.ndarray:
    """(청크 수, horizon, 6) 절대 오차. 에피소드 끝을 넘는 부분은 nan."""
    err = np.full((len(preds), horizon, gt.shape[1]), np.nan)
    for i, (t, c) in enumerate(preds):
        n = min(horizon, len(c), len(gt) - t)
        err[i, :n] = np.abs(c[:n] - gt[t:t + n])
    return err


def grip_close_frame(a: np.ndarray) -> int | None:
    """한 번 열린 (> 30) 뒤 처음 닫히는 프레임 (잡는 순간). 처음부터 닫혀 있던 구간은 무시."""
    opened = np.maximum.accumulate(a[:, 5]) > 30
    idx = np.where(opened & (a[:, 5] < GRIP_CLOSED))[0]
    return int(idx[0]) if len(idx) else None


def episode_metrics(gt, preds, horizon) -> dict:
    e = chunk_errors(gt, preds, horizon)
    starts = np.array([t for t, _ in preds])
    g = grip_close_frame(gt)
    dt = None
    if g is not None:
        cands = [t + f for t, c in preds if t <= g < t + len(c) and (f := grip_close_frame(c)) is not None]
        dt = float(np.mean(cands) - g) if cands else None  # 직전 청크들이 닫힘을 못 예측하면 None
    with np.errstate(all="ignore"):
        return {
            "mae_arm": float(np.nanmean(e[..., :5])),
            "mae_grip": float(np.nanmean(e[..., 5])),
            "mae_joint": np.nanmean(e, axis=(0, 1)).round(3).tolist(),
            "mae_arm_early": float(np.nanmean(e[starts < EARLY][..., :5])),  # 시작 자세에서 출발하는 구간
            "mae_arm_first_step": float(np.nanmean(e[:, 0, :5])),
            "grip_close_gt": g,
            "grip_close_dt": dt,
        }


def plot_episode(gt, preds, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(6, 1, figsize=(12, 13), sharex=True)
    for j, ax in enumerate(axes):
        ax.plot(gt[:, j], color="black", lw=1.5)
        for t, c in preds:
            ax.plot(np.arange(t, t + len(c)), c[:, j], color="tab:red", lw=0.8, alpha=0.6)
            ax.plot(t, c[0, j], "o", color="tab:red", ms=2)
        ax.set_ylabel(JOINTS[j])
        ax.grid(alpha=0.3)
    axes[0].set_title(title)
    axes[-1].set_xlabel("frame (25 fps)")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="pretrained_model 폴더")
    ap.add_argument("--dataset", default=str(MERGED))
    ap.add_argument("--split", nargs="+", default=["real_test", "sim_test"], help="splits.json 의 그룹")
    ap.add_argument("--episodes", type=int, nargs="*", help="그룹 대신 에피소드 직접 지정")
    ap.add_argument("--stride", type=int, default=10, help="몇 프레임마다 청크를 예측할지")
    ap.add_argument("--horizon", type=int, default=0, help="비교할 청크 길이 (0 이면 n_action_steps)")
    ap.add_argument("--rename", nargs="*", help="데이터셋키=정책키. 안 주면 common.RENAME")
    ap.add_argument("--ablate", action="store_true", help="카메라 지우기, 상태 0, 다른 작업 문장도 해본다 (시간 x6)")
    ap.add_argument("--wrong-task", default="Open the drawer.")
    ap.add_argument("--plots", type=int, default=6, help="그림 그릴 에피소드 수")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    splits = json.loads(SPLITS.read_text())
    info = {e["episode"]: e for e in splits["episodes"]}
    if args.episodes:
        eps = args.episodes
    else:
        eps = sorted({e for g in args.split for e in splits["groups"][g]})
    rename = dict(r.split("=", 1) for r in args.rename) if args.rename is not None else RENAME
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.dataset)
    ds = LeRobotDataset(repo_id="local/" + root.name, root=root, episodes=eps)
    cfg, policy, pre, post = load_policy(args.policy, args.device)
    cams = report_keys(cfg, ds, rename)
    horizon = args.horizon or int(getattr(cfg, "n_action_steps", 0) or getattr(cfg, "chunk_size", 50))

    variants = {"base": {}}
    if args.ablate:
        variants |= {f"blank:{c.split('.')[-1]}": {"blank": c} for c in cams}
        variants["zero_state"] = {"zero_state": True}
        variants["wrong_task"] = {"task": args.wrong_task}

    rows_out = []
    for name, ab in variants.items():
        ab = {"task": None, "blank": None, "zero_state": False} | ab
        for i, ep in enumerate(eps):
            gt, preds = run_episode(ds, ep, policy, pre, post, rename, args.stride, **ab)
            m = episode_metrics(gt, preds, horizon)
            meta = {k: info[ep][k] for k in ("source", "task", "start_mode", "set")}
            rows_out.append({"variant": name, "episode": ep, **meta, **m})
            print(f"[{name}] ep{ep:4d} {meta['source']:4s} {meta['start_mode']:11s} arm {m['mae_arm']:6.2f} "
                  f"early {m['mae_arm_early']:6.2f} grip {m['mae_grip']:6.2f} grip_dt {m['grip_close_dt']}", flush=True)
            if name == "base" and i < args.plots:
                plot_episode(gt, preds, out / f"ep{ep:04d}.png",
                             f"ep{ep} {meta['source']} {meta['start_mode']} | {meta['task'][:60]} (red: chunk every {args.stride} fr)")

    with open(out / "episodes.jsonl", "w") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {}
    for name in variants:
        for src in ("real", "sim"):
            rs = [r for r in rows_out if r["variant"] == name and r["source"] == src]
            if rs:
                summary[f"{name}/{src}"] = {k: round(float(np.nanmean([r[k] for r in rs])), 2)
                                            for k in ("mae_arm", "mae_arm_early", "mae_grip")} | {"n": len(rs)}
    summary["policy"] = args.policy
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
