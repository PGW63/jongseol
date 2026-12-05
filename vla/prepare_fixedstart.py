"""고정 시작 시뮬 데이터 두 세트를 vla_all 뒤에 붙여 vla_all_fs 를 만들고, splits.json 에 그룹을 더한다.

    vla_all_fs = vla_all (에피소드 0~496 그대로) + fs_diverse 8 작업 + fs_narrow 8 작업
    meta/stats.json 은 vla_all 것을 복사한다 -> 예전 5 조건과 정규화가 같다
    splits.json 에 더하는 그룹 (기존 그룹/에피소드는 그대로)
        fs_diverse_test / fs_narrow_test   : 작업별 5 개, 어떤 조건에서도 학습에 안 씀
        fs_diverse_train / fs_narrow_train : 작업별 개수를 sim_diverse 와 똑같이 맞춤 (real+sim_* 와 같은 크기)

python vla/prepare_fixedstart.py            # 합치기 + splits
python vla/prepare_fixedstart.py --splits   # splits 만
"""

import argparse
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FS_DIR, MERGED, MERGED_FS, SIM_SETS, SPLITS  # noqa: E402
from prepare_data import merge  # noqa: E402

TEST_PER_TASK = 5
SEED = 1


def sources() -> list[tuple[str, Path]]:
    return [("vla_all", MERGED)] + [(f"{k}_{t}", d / t) for k, d in FS_DIR.items() for t in SIM_SETS]


def add_splits() -> None:
    import pandas as pd
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    s = json.loads(SPLITS.read_text())
    s["episodes"] = [e for e in s["episodes"] if not e["set"].startswith("fs_")]  # 다시 돌려도 같게
    s["groups"] = {k: v for k, v in s["groups"].items() if not k.startswith("fs_")}
    base_n = len(s["episodes"])
    merged = LeRobotDatasetMetadata("local/vla_all_fs", root=MERGED_FS)
    em = merged.episodes
    info = {e["episode"]: e for e in s["episodes"]}
    per_task = Counter(info[i]["set"] for i in s["groups"]["sim_diverse"])
    rng = np.random.default_rng(SEED)
    offset = base_n
    new_groups = defaultdict(list)
    for name, root in sources()[1:]:
        meta = LeRobotDatasetMetadata("local/" + name, root=root)
        modes = [x["start_mode"] for x in json.loads((root / "meta/autogen_sources.json").read_text())]
        data = pd.concat(pd.read_parquet(f) for f in sorted((root / "data").glob("*/*.parquet")))
        first = data.groupby("episode_index").first()
        idx = []
        for e in range(meta.total_episodes):
            g = offset + e
            assert int(em["length"][g]) == int(meta.episodes["length"][e]), (name, e)
            s["episodes"].append({
                "episode": g, "source": "sim", "set": name, "task": em["tasks"][g][0],
                "start_mode": modes[e], "length": int(meta.episodes["length"][e]),
                "start_state": np.round(np.asarray(first.loc[e, "observation.state"], float), 2).tolist(),
            })
            idx.append(g)
        offset += meta.total_episodes
        a, b, task = name.split("_", 2)  # fs_diverse_open_the_drawer -> fs, diverse, open_the_drawer
        kind = f"{a}_{b}"
        test = rng.choice(idx, TEST_PER_TASK, replace=False).tolist()
        rest = [i for i in idx if i not in test]
        train = rng.choice(rest, per_task[task], replace=False).tolist()
        new_groups[f"{kind}_test"] += test
        new_groups[f"{kind}_train"] += train
    assert offset == merged.total_episodes, (offset, merged.total_episodes)
    for k, v in new_groups.items():
        s["groups"][k] = sorted(int(i) for i in v)
    s["dataset_fs"] = str(MERGED_FS)
    tmp = SPLITS.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, ensure_ascii=False, indent=1))
    os.replace(tmp, SPLITS)  # 평가가 도중에 읽어도 깨지지 않게
    info = {e["episode"]: e for e in s["episodes"]}
    for k in sorted(new_groups):
        v = s["groups"][k]
        print(f"  {k:16s} {len(v):4d} 에피소드 {sum(info[i]['length'] for i in v) / 1500:5.1f} 분 {dict(Counter(info[i]['set'].split('_', 2)[2] for i in v))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", action="store_true")
    args = ap.parse_args()
    if not args.splits:
        merge(sources(), dst=MERGED_FS, repo="local/vla_all_fs")
        shutil.copy(MERGED / "meta/stats.json", MERGED_FS / "meta/stats.json")
        print("[stats] vla_all 정규화 통계 복사")
    add_splits()


if __name__ == "__main__":
    main()
