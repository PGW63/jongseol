"""실물 LeRobot 데이터셋과 시뮬레이션 데이터셋의 관절 움직임을 관절별로 비교한다.

    .venv/bin/python src/teleop/joint_compare.py --real <실물 데이터셋 폴더> --sim <시뮬레이션 데이터셋 폴더>

서로 다른 팔로 찍은 데이터라 영점(캘리브레이션)과 단위가 다를 수 있다. 그래서
    1. 단위: 엔코더 한 칸(360/4095 도)의 배수로 값이 떨어지거나 팔 관절이 ±100 을 넘으면 "도", 아니면 "정규화" 로 본다 (--real-unit 으로 지정 가능).
    2. 둘 다 도(팔) / 0~100(그리퍼) 로 맞춘 뒤 비교한다. 시뮬레이션 정규화값은 mapping.py 로 rad 을 거쳐 도로 바꾼다.
       실물 정규화값은 그 팔의 range_min/max 를 모르면 도로 되돌릴 수 없으므로, 시뮬레이션 범위와 같다고 가정하고 그렇게 표시한다.
    3. 시작/끝 자세, 속도, 떨림(고주파 성분), 명령-실제 차이와 지연을 잰다. 분포 차이는 영점 차이와 작업 차이가 섞여 있으므로
       영점을 확정하지 않는다. 확정하려면 실물 관절을 시뮬레이션에서 재생해 실물 영상과 겹쳐 본다 (real_sim_compare.py 참고).

출력(--out): joints.png(관절별 궤적), dist.png(관절별 분포), speed.png(속도), summary.json
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from teleop.constants import JOINT_NAMES
from teleop.mapping import normalized_to_rad

TICK = 360 / 4095
GRIP = 5
GRIPPER_CLOSED = -0.1  # autogen/episode.py GRIP_CLOSED_SAFE 와 같게
REAL_C, SIM_C = "#eb6834", "#2a78d6"


def load(root: Path) -> dict:
    info = json.loads((root / "meta" / "info.json").read_text())
    df = pd.concat([pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet"))], ignore_index=True)
    names = [n.split(".")[0] for n in info["features"]["action"]["names"]]
    if names != JOINT_NAMES:
        raise SystemExit(f"{root}: 관절 순서가 다름 {names}")
    S, A = np.stack(df["observation.state"]).astype(float), np.stack(df["action"]).astype(float)
    ep = df["episode_index"].to_numpy()
    return {"fps": info["fps"], "S": [S[ep == e] for e in np.unique(ep)], "A": [A[ep == e] for e in np.unique(ep)]}


def guess_unit(S: np.ndarray) -> str:
    """"도" 이면 (원시 엔코더 - 중간값) * 360/4095 라서 값이 (반 칸까지) 엔코더 칸의 배수로 떨어진다."""
    if (np.abs(S[:, :GRIP]) > 100.5).any():
        return "deg"
    k = S[:, :GRIP] / (TICK / 2)
    return "deg" if (np.abs(k - np.round(k)) < 0.02).mean() > 0.95 else "norm"


def to_deg(x: np.ndarray, unit: str) -> np.ndarray:
    if unit == "deg":
        return x
    y = x.copy()
    for j in range(GRIP):
        y[:, j] = np.degrees([normalized_to_rad(JOINT_NAMES[j], v, GRIPPER_CLOSED) for v in x[:, j]])
    return y


def highpass(x: np.ndarray, fps: float, win_s: float = 0.4) -> np.ndarray:
    """짧은 구간 평균을 뺀 나머지 = 떨림."""
    w = max(3, int(round(win_s * fps)) | 1)
    if len(x) <= w:
        return np.zeros((0, x.shape[1]))
    k = np.ones(w) / w
    smooth = np.stack([np.convolve(x[:, j], k, "valid") for j in range(x.shape[1])], 1)
    h = w // 2
    return x[h:len(x) - h] - smooth


def lag_frames(S: list, A: list, j: int, max_lag: int = 10) -> int:
    """명령을 몇 프레임 늦추면 실제 관절과 가장 잘 맞나."""
    err = []
    for k in range(max_lag + 1):
        d = [s[k:, j] - a[:len(a) - k, j] for s, a in zip(S, A) if len(s) > max_lag + 5]
        d = np.concatenate(d)
        err.append(np.std(d))
    return int(np.argmin(err))


def stats(D: dict) -> dict:
    S, A, fps = D["S"], D["A"], D["fps"]
    allS = np.concatenate(S)
    speed = np.concatenate([np.abs(np.diff(s, axis=0)) * fps for s in S])
    trem = np.concatenate([highpass(s, fps) for s in S])
    start, end = np.array([s[0] for s in S]), np.array([s[-1] for s in S])
    out = {"episodes": len(S), "fps": fps, "mean_len_s": float(np.mean([len(s) for s in S]) / fps), "joints": {}}
    for j, n in enumerate(JOINT_NAMES):
        lag = lag_frames(S, A, j)
        gap = np.concatenate([s[lag:, j] - a[:len(a) - lag, j] for s, a in zip(S, A)])
        out["joints"][n] = {
            "min": float(allS[:, j].min()), "p5": float(np.percentile(allS[:, j], 5)), "median": float(np.median(allS[:, j])),
            "p95": float(np.percentile(allS[:, j], 95)), "max": float(allS[:, j].max()),
            "start_mean": float(start[:, j].mean()), "start_sd": float(start[:, j].std()),
            "end_mean": float(end[:, j].mean()), "end_sd": float(end[:, j].std()),
            "speed_p95": float(np.percentile(speed[:, j], 95)), "speed_max": float(speed[:, j].max()),
            "tremor_rms": float(np.sqrt(np.mean(trem[:, j] ** 2))),
            "lag_s": lag / fps, "state_minus_action_median": float(np.median(gap)),
        }
    return out


def resample(x: np.ndarray, n: int = 200) -> np.ndarray:
    t = np.linspace(0, 1, len(x))
    return np.stack([np.interp(np.linspace(0, 1, n), t, x[:, j]) for j in range(x.shape[1])], 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--real", required=True, type=Path)
    ap.add_argument("--sim", required=True, type=Path)
    ap.add_argument("--real-unit", choices=["auto", "deg", "norm"], default="auto")
    ap.add_argument("--sim-unit", choices=["deg", "norm"], default="deg", help="예전(2026-11-30 이전) 시뮬레이션 데이터는 norm")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "results" / "joint_compare")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    R, M = load(args.real), load(args.sim)
    units = {}
    for tag, D, u in (("real", R, args.real_unit), ("sim", M, args.sim_unit)):
        u = guess_unit(np.concatenate(D["S"])) if u == "auto" else u
        units[tag] = u
        D["S"], D["A"] = [to_deg(x, u) for x in D["S"]], [to_deg(x, u) for x in D["A"]]
    print(f"단위: 실물 {units['real']}, 시뮬 {units['sim']}" + ("  (실물 정규화 -> 도 변환은 시뮬레이션 범위를 가정)" if units["real"] == "norm" else ""))
    sr, sm = stats(R), stats(M)
    (args.out / "summary.json").write_text(json.dumps({"units": units, "real": sr, "sim": sm}, ensure_ascii=False, indent=1), encoding="utf-8")
    for k in ("episodes", "fps", "mean_len_s"):
        print(f"{k:<12} real {sr[k]:8.2f}  sim {sm[k]:8.2f}")
    print(f"{'관절':<14}{'중앙값 R/S':>16}{'차이':>8}{'시작 R/S':>18}{'끝 R/S':>18}{'속도p95 R/S':>18}{'떨림 R/S':>14}{'지연s R/S':>14}")
    for n in JOINT_NAMES:
        a, b = sr["joints"][n], sm["joints"][n]
        print(f"{n:<14}{a['median']:8.1f}{b['median']:8.1f}{a['median'] - b['median']:8.1f}{a['start_mean']:9.1f}{b['start_mean']:9.1f}"
              f"{a['end_mean']:9.1f}{b['end_mean']:9.1f}{a['speed_p95']:9.0f}{b['speed_p95']:9.0f}{a['tremor_rms']:7.2f}{b['tremor_rms']:7.2f}{a['lag_s']:7.2f}{b['lag_s']:7.2f}")

    # 관절별 궤적: 에피소드 길이를 0~1 로 맞춘 중앙값과 10~90% 띠 + 실제 시간 궤적 몇 개
    fig, ax = plt.subplots(6, 2, figsize=(13, 15))
    for D, c, lab in ((R, REAL_C, "real"), (M, SIM_C, "sim")):
        X = np.stack([resample(s) for s in D["S"]])
        u = np.linspace(0, 100, X.shape[1])
        for j in range(6):
            ax[j, 0].plot(u, np.median(X[:, :, j], 0), color=c, label=f"{lab} median")
            ax[j, 0].fill_between(u, *np.percentile(X[:, :, j], [10, 90], axis=0), color=c, alpha=0.2, lw=0)
            for i in range(min(6, len(D["S"]))):
                s = D["S"][i * len(D["S"]) // min(6, len(D["S"]))]
                ax[j, 1].plot(np.arange(len(s)) / D["fps"], s[:, j], color=c, alpha=0.5, lw=0.9, label=lab if i == 0 else None)
    for j, n in enumerate(JOINT_NAMES):
        ax[j, 0].set_ylabel(f"{n}\n({'0-100' if j == GRIP else 'deg'})")
        for k in (0, 1):
            ax[j, k].grid(alpha=0.3)
    ax[0, 0].set_title("normalized time: median, 10-90%"), ax[0, 1].set_title("example episodes")
    ax[5, 0].set_xlabel("episode progress (%)"), ax[5, 1].set_xlabel("time (s)")
    ax[0, 0].legend(), ax[0, 1].legend()
    fig.tight_layout(), fig.savefig(args.out / "joints.png", dpi=110), plt.close(fig)

    for fname, get, xl in (("dist.png", lambda D: np.concatenate(D["S"]), "position"),
                           ("speed.png", lambda D: np.concatenate([np.abs(np.diff(s, axis=0)) * D["fps"] for s in D["S"]]), "speed (per s)")):
        fig, ax = plt.subplots(2, 3, figsize=(13, 6.5))
        xr, xm = get(R), get(M)
        for j, n in enumerate(JOINT_NAMES):
            hi = np.percentile(np.concatenate([xr[:, j], xm[:, j]]), 99.5)
            lo = min(xr[:, j].min(), xm[:, j].min())
            bins = np.linspace(lo, hi, 60)
            a = ax.flat[j]
            a.hist(xr[:, j], bins, density=True, color=REAL_C, alpha=0.5, label="real")
            a.hist(xm[:, j], bins, density=True, color=SIM_C, alpha=0.5, label="sim")
            a.set_title(n), a.set_xlabel(xl)
            if "speed" in fname:
                a.set_yscale("log")
        ax.flat[0].legend()
        fig.tight_layout(), fig.savefig(args.out / fname, dpi=110), plt.close(fig)
    print("저장:", args.out)


if __name__ == "__main__":
    main()
