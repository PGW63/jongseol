"""학습 조건별 결과를 한 표로 모은다 (시작 자세 다양화 효과 보기).

    --eval  : vla_runs/<조건>/checkpoints/<ckpt>/pretrained_model 마다 eval_offline.py 를 돌린다 (결과가 없을 때만)
              results/<조건>@<ckpt>/     : real_test + sim_test
              results/<조건>@<ckpt>/fs/  : fs_diverse_test + fs_narrow_test (고정 시작 시뮬, vla_all_fs 필요)
    표       : 조건 x (실물 시험 / 시뮬 시험 실물분포 시작 / 시뮬 시험 다양한 시작 / 고정 시작 위치 다양 / 고정 시작 위치 고정)
              의 팔 오차, 시작 2 초 오차, 그리퍼
    새로움   : 시험 에피소드의 시작 자세가 그 조건 학습 데이터의 시작 자세들과 얼마나 먼지 (관절 5 개, 실물 시작 표준편차로 나눈 거리)
               가까움/중간/멂 3 구간으로 나눠 시작 2 초 오차를 본다.
               '다양한 시작으로 학습하면 낯선 시작에서 덜 망가지는가' 가 여기서 보인다.

python vla/compare.py --eval            # 끝난 조건 평가 + 표
python vla/compare.py                   # 표만
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CONDITIONS, MERGED_FS, RESULTS, RUNS, SPLITS, VLA_PY  # noqa: E402


EVAL_SETS = {"": ["real_test", "sim_test"], "fs": ["fs_diverse_test", "fs_narrow_test"]}


def run_evals(ckpt: str, extra: list[str]) -> None:
    for cond in CONDITIONS:
        pm = RUNS / cond / "checkpoints" / ckpt / "pretrained_model"
        for sub, split in EVAL_SETS.items():
            out = RESULTS / f"{cond}@{ckpt}" / sub
            if not pm.exists() or (out / "episodes.jsonl").exists():
                continue
            print(f"[eval] {cond} {ckpt} {split}", flush=True)
            # vla_all_fs 는 에피소드 0~496 이 vla_all 과 같아서 모든 조건을 이걸로 평가한다
            subprocess.run([str(VLA_PY), str(Path(__file__).parent / "eval_offline.py"), "--policy", str(pm),
                            "--dataset", str(MERGED_FS), "--split", *split, "--out", str(out)] + extra, check=True)


def train_episodes(cond: str) -> list[int]:
    groups = json.loads(SPLITS.read_text())["groups"]
    return sorted({e for g in CONDITIONS[cond] for e in groups[g]})


def novelty(cond: str, info: dict, test_eps: list[int], scale: np.ndarray) -> dict[int, float]:
    tr = np.array([info[e]["start_state"][:5] for e in train_episodes(cond)]) / scale
    return {e: float(np.min(np.linalg.norm(tr - np.array(info[e]["start_state"][:5]) / scale, axis=1))) for e in test_eps}


def fmt(x) -> str:
    return "  -  " if x is None or np.isnan(x) else f"{x:5.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--ckpt", default="last", help="체크포인트 이름 (last, 005000, ...)")
    ap.add_argument("--eval-args", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()
    if args.eval:
        run_evals(args.ckpt, args.eval_args)

    splits = json.loads(SPLITS.read_text())
    info = {e["episode"]: e for e in splits["episodes"]}
    real_starts = np.array([e["start_state"][:5] for e in splits["episodes"] if e["source"] == "real"])
    scale = real_starts.std(0) + 1e-6

    rows = {}
    for cond in CONDITIONS:
        for sub in EVAL_SETS:
            f = RESULTS / f"{cond}@{args.ckpt}" / sub / "episodes.jsonl"
            if f.exists():
                rows.setdefault(cond, []).extend(r for r in map(json.loads, f.read_text().splitlines()) if r["variant"] == "base")
    if not rows:
        sys.exit("결과가 없다. 학습이 끝난 뒤 --eval 로 돌려라")

    def stat(rs, key):
        v = [r[key] for r in rs if r[key] is not None]
        return float(np.nanmean(v)) if v else float("nan")

    def fs(r):
        return info[r["episode"]]["set"].startswith("fs_")

    groups = {
        "real_test": lambda r: r["source"] == "real",
        "sim_test/narrow": lambda r: r["source"] == "sim" and not fs(r) and r["start_mode"] == "real",
        "sim_test/diverse": lambda r: r["source"] == "sim" and not fs(r) and r["start_mode"] != "real",
        "fs_test/pos_diverse": lambda r: info[r["episode"]]["set"].startswith("fs_diverse"),
        "fs_test/pos_fixed": lambda r: info[r["episode"]]["set"].startswith("fs_narrow"),
    }
    lines = [f"# 조건 비교 (checkpoint {args.ckpt}, 단위: 도, 낮을수록 좋음)", "",
             "arm = 팔 5 관절 평균 오차, early = 시작 2 초 구간, grip = 그리퍼 오차, |dt| = 잡는 시점 차이(프레임), miss = 잡기 예측 못함 비율", ""]
    head = "| 조건 | " + " | ".join(f"{g} arm / early / grip / abs dt / miss" for g in groups) + " |"
    lines += [head, "|" + "---|" * (len(groups) + 1)]
    table = {}
    for cond, rs in rows.items():
        cells = []
        for g, sel in groups.items():
            sub = [r for r in rs if sel(r)]
            if not sub:
                cells.append("-")
                continue
            dts = [abs(r["grip_close_dt"]) for r in sub if r["grip_close_dt"] is not None]
            has_grasp = [r for r in sub if r["grip_close_gt"] is not None]
            miss = 1 - len(dts) / len(has_grasp) if has_grasp else float("nan")
            vals = [stat(sub, "mae_arm"), stat(sub, "mae_arm_early"), stat(sub, "mae_grip"),
                    float(np.mean(dts)) if dts else float("nan"), miss * 100]
            table[(cond, g)] = vals
            cells.append(" / ".join(fmt(v) for v in vals[:4]) + f" / {fmt(vals[4])}%")
        lines.append(f"| {cond} | " + " | ".join(cells) + " |")

    # 시작 자세 새로움 구간별 시작 2 초 오차
    test_eps = sorted({r["episode"] for rs in rows.values() for r in rs})
    nov_all = {c: novelty(c, info, test_eps, scale) for c in rows}
    pooled = np.concatenate([list(v.values()) for v in nov_all.values()])
    edges = np.quantile(pooled, [1 / 3, 2 / 3])
    lines += ["", f"## 시작 자세가 학습 데이터와 얼마나 먼가 -> 시작 2 초 팔 오차 (구간 경계 {edges.round(2).tolist()}, 실물 시작 표준편차 단위)", "",
              "| 조건 | 가까움 | 중간 | 멂 | 기울기 (오차/거리) |", "|---|---|---|---|---|"]
    for cond, rs in rows.items():
        nov = nov_all[cond]
        x = np.array([nov[r["episode"]] for r in rs])
        y = np.array([r["mae_arm_early"] for r in rs])
        ok = ~np.isnan(y)
        b = np.digitize(x, edges)
        cells = [f"{np.nanmean(y[b == i]):5.1f} (n={int((b == i).sum())})" if (b == i).any() else "-" for i in range(3)]
        slope = np.polyfit(x[ok], y[ok], 1)[0] if ok.sum() > 2 else float("nan")
        lines.append(f"| {cond} | " + " | ".join(cells) + f" | {slope:+.2f} |")

    lines += ["", "## 읽는 법", "",
              "- real vs sim_real : 시뮬을 더하면 실물 시험 오차가 주는가 (sim 은 시뮬만으로 실물을 얼마나 하는가)",
              "- real+sim_narrow vs real+sim_diverse : 시뮬 개수/작업은 같고 시작 자세 분포만 다르다. 이 둘의 차이가 '시작 자세 다양화' 효과",
              "  - 'sim_test/diverse' 의 early 와 '멂' 구간에서 diverse 가 낮으면 낯선 시작에 강해진 것",
              "  - 'real_test' 에서 diverse 가 narrow 보다 나쁘지 않으면 원래 분포 성능을 잃지 않은 것",
              "- real+fs_diverse vs real+fs_narrow : 둘 다 고정 시작 + 시작 자세로 복귀, 물체 위치만 다양 / 거의 고정",
              "  - 'fs_test/pos_diverse' 에서 narrow 가 크게 나쁘면 위치 오버피팅. 'pos_fixed' 에서는 narrow 가 유리한 게 정상",
              "- real+sim_narrow / real+sim_diverse / real+fs_diverse : 같은 크기, 시작 자세만 실물분포 / 다양 / 고정",
              "  - fs 조건은 시작이 한 점이라 'sim_test/diverse' 와 '멂' 구간에서 가장 나쁠 것으로 예상",
              "- 오프라인 오차는 실제 성공률의 대리 지표다. 최종 판단은 README 4 장의 실물 시험으로"]
    md = "\n".join(lines)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"compare@{args.ckpt}.md").write_text(md)
    print(md)
    print(f"\n저장: {RESULTS}/compare@{args.ckpt}.md")


if __name__ == "__main__":
    main()
