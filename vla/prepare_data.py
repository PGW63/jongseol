"""실물 + 시뮬레이션 데이터셋을 하나로 합치고, 학습 조건별 에피소드 목록(splits.json)을 만든다.

    1. 실물 (real_gomsy/pick_*) : 영상이 다 있는 에피소드만 남긴 부분집합을 vla_work/ 에 만든다
       (Gom-sy 저장소가 gated 라 일부만 받아져 있다. 다 받으면 이 단계는 그냥 통과)
    2. 실물 6 개 + 시뮬 8 개 -> vla_all (영상 코덱이 h264 / av1 로 달라서 영상 파일은 이어 붙이지 않는다)
    3. 작업 문장을 배포용(TEMP/src/config/task.json)과 같게 고친다
    4. splits.json : 에피소드마다 출처/작업/시작 자세 방식, 그리고 그룹
         real_train / real_test   : 실물을 작업별로 20 % 시험용으로 뺀다 (모든 조건에서 학습에 안 씀)
         sim_train  / sim_test    : 시뮬을 작업별로 5 개 시험용으로 뺀다 (시작 자세 방식을 섞어서)
         sim_narrow / sim_diverse : sim_train 중 실물 시작 자세 분포에서 시작한 것 / 그 밖의 방식 (작업별로 개수를 맞춤)

python vla/prepare_data.py            # 전부
python vla/prepare_data.py --splits   # 합친 데이터는 그대로 두고 splits.json 만 다시
"""

import argparse
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MERGED, REAL_DIR, REAL_SETS, SIM_DIR, SIM_SETS, SPLITS, TASK_FIX, WORK  # noqa: E402

REAL_TEST_FRAC = 0.2
SIM_TEST_PER_TASK = 5
SEED = 0


def complete_episodes(meta, root: Path) -> list[int]:
    return [e for e in range(meta.total_episodes)
            if all((root / meta.get_video_file_path(e, k)).exists() for k in meta.video_keys)]


def real_sources() -> list[tuple[str, Path]]:
    """실물 데이터셋마다 (이름, 쓸 폴더). 영상이 빠진 에피소드가 있으면 빼고 새로 만든다."""
    from lerobot.datasets.dataset_tools import delete_episodes
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    out = []
    for name in REAL_SETS:
        root = REAL_DIR / name
        meta = LeRobotDatasetMetadata("local/" + name, root=root)
        ok = complete_episodes(meta, root)
        if len(ok) == meta.total_episodes:
            print(f"[real] {name}: {len(ok)} 에피소드 전부 있음")
            out.append((name, root))
            continue
        dst = WORK / name
        if dst.exists():
            got = json.loads((dst / "meta/info.json").read_text())["total_episodes"]
            if got == len(ok):
                print(f"[real] {name}: 부분집합 재사용 ({got}/{meta.total_episodes})")
                out.append((name, dst))
                continue
            shutil.rmtree(dst)
        print(f"[real] {name}: 영상 있는 {len(ok)}/{meta.total_episodes} 에피소드만 남긴다 -> {dst}")
        ds = LeRobotDataset("local/" + name, root=root, episodes=ok)
        missing = [e for e in range(meta.total_episodes) if e not in ok]
        delete_episodes(ds, missing, output_dir=dst, repo_id="local/" + name)
        out.append((name, dst))
    return out


def merge(sources: list[tuple[str, Path]], dst: Path = MERGED, repo: str = "local/vla_all") -> None:
    from lerobot.datasets import aggregate
    from lerobot.datasets.dataset_tools import modify_tasks
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    # 실물/시뮬은 robot_type (so_follower / so101_mujoco) 과 영상 코덱 (h264 / av1) 만 다르다. 관절 이름, 단위, 카메라,
    # 해상도, fps 는 같다. 합치기 검사에서 이 둘만 빼고 본다 (원본 데이터는 안 건드림. 디코더는 파일마다 코덱을 읽는다)
    check, same = aggregate.validate_all_metadata, aggregate.features_equal_for_merge

    def no_codec(f: dict) -> dict:
        return {k: v | {"info": {i: x for i, x in v["info"].items() if i != "video.codec"}} if "info" in v else v
                for k, v in f.items()}

    def validate_loose(all_metadata):
        for m in all_metadata[1:]:
            m.info.robot_type = all_metadata[0].robot_type
        return check(all_metadata)

    aggregate.validate_all_metadata = validate_loose
    aggregate.features_equal_for_merge = lambda a, b: same(no_codec(a), no_codec(b))
    aggregate_datasets = aggregate.aggregate_datasets

    if dst.exists():
        shutil.rmtree(dst)
    aggregate_datasets(
        repo_ids=["local/" + n for n, _ in sources],
        aggr_repo_id=repo,
        roots=[p for _, p in sources],
        aggr_root=dst,
        concatenate_videos=False,  # h264 (실물) 과 av1 (시뮬) 을 한 mp4 로 이으면 깨진다
    )
    ds = LeRobotDataset(repo, root=dst)
    have = set(ds.meta.tasks.index)
    fix = {k: v for k, v in TASK_FIX.items() if k in have}
    if fix:
        modify_tasks(ds, task_replacements=fix)
        print("[merge] 작업 문장 고침:", fix)


def make_splits(sources: list[tuple[str, Path]]) -> dict:
    """합친 데이터셋 에피소드 번호 -> 출처 정보. aggregate 는 입력 순서대로 에피소드를 붙인다."""
    import pandas as pd
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    merged = LeRobotDatasetMetadata("local/vla_all", root=MERGED)
    eps_meta = merged.episodes
    rng = np.random.default_rng(SEED)
    episodes, offset = [], 0
    for name, root in sources:
        meta = LeRobotDatasetMetadata("local/" + name, root=root)
        modes = None
        src_file = root / "meta/autogen_sources.json"
        if src_file.exists():
            modes = [x["start_mode"] for x in json.loads(src_file.read_text())]
        data = pd.concat(pd.read_parquet(f) for f in sorted((root / "data").glob("*/*.parquet")))
        first = data.groupby("episode_index").first()
        for e in range(meta.total_episodes):
            g = offset + e
            assert int(eps_meta["length"][g]) == int(meta.episodes["length"][e]), (name, e)
            episodes.append({
                "episode": g,
                "source": "sim" if modes is not None else "real",
                "set": name,
                "task": eps_meta["tasks"][g][0],
                "start_mode": modes[e] if modes is not None else "real",
                "length": int(meta.episodes["length"][e]),
                "start_state": np.round(np.asarray(first.loc[e, "observation.state"], float), 2).tolist(),
            })
        offset += meta.total_episodes
    assert offset == merged.total_episodes

    groups = defaultdict(list)
    by_task = defaultdict(list)
    for ep in episodes:
        by_task[(ep["source"], ep["task"])].append(ep)
    for (src, task), eps in sorted(by_task.items()):
        idx = [e["episode"] for e in eps]
        if src == "real":
            n_test = max(1, int(round(len(idx) * REAL_TEST_FRAC)))
            test = set(rng.choice(idx, n_test, replace=False).tolist())
            groups["real_test"] += sorted(test)
            groups["real_train"] += [i for i in idx if i not in test]
        else:
            # 시험용: 실물 분포 시작 2 개 + 다른 방식 3 개 (시작 자세 일반화도 볼 수 있게)
            narrow = [e["episode"] for e in eps if e["start_mode"] == "real"]
            wide = [e["episode"] for e in eps if e["start_mode"] != "real"]
            test = set(rng.choice(narrow, 2, replace=False).tolist() + rng.choice(wide, SIM_TEST_PER_TASK - 2, replace=False).tolist())
            groups["sim_test"] += sorted(test)
            train = [i for i in idx if i not in test]
            groups["sim_train"] += train
            n_tr = [i for i in train if i in narrow]
            w_tr = [i for i in train if i in wide]
            k = min(len(n_tr), len(w_tr))
            groups["sim_narrow"] += sorted(rng.choice(n_tr, k, replace=False).tolist())
            groups["sim_diverse"] += sorted(rng.choice(w_tr, k, replace=False).tolist())
    groups = {k: sorted(int(i) for i in v) for k, v in groups.items()}
    out = {"dataset": str(MERGED), "seed": SEED, "groups": groups, "episodes": episodes}
    SPLITS.write_text(json.dumps(out, ensure_ascii=False, indent=1))

    info = {e["episode"]: e for e in episodes}
    print(f"\n[splits] {SPLITS}")
    for k, v in groups.items():
        frames = sum(info[i]["length"] for i in v)
        print(f"  {k:12s} {len(v):4d} 에피소드 {frames / 25 / 60:5.1f} 분  작업 {dict(Counter(info[i]['task'][:24] for i in v))}")
        if k.startswith("sim"):
            print(f"  {'':12s} 시작 자세 {dict(Counter(info[i]['start_mode'] for i in v))}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", action="store_true", help="splits.json 만 다시 만든다")
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    sources = real_sources() + [(n, SIM_DIR / n) for n in SIM_SETS]
    if not args.splits:
        merge(sources)
    make_splits(sources)


if __name__ == "__main__":
    main()
