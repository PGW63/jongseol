"""실물 평가용 시작 자세: 만들기(make)와 팔로워를 그 자세로 옮기기(goto).

시작 자세 다양화 효과를 실물에서 보려면, 모든 조건을 '같은 시작 자세 세트' 에서 돌려야 한다.
    in_dist  : 실물 시험 에피소드의 시작 자세 (사람이 텔레옵으로 시작하던 분포)
    workspace / near_object : 시뮬 시험 에피소드의 시작 자세 (실물 데이터에는 거의 없는 낯선 시작)
값은 데이터셋과 같은 실물 관절 단위 (도, 그리퍼 0~100).

python vla/robot_poses.py make                     # -> vla/robot_eval_poses.json
python vla/robot_poses.py list
python vla/robot_poses.py goto in_dist_0           # 팔로워를 천천히 그 자세로 (토크 유지)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HERE, SPLITS  # noqa: E402

POSES = HERE / "robot_eval_poses.json"
REPO = HERE.parent
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def make(per_cat: int, seed: int) -> None:
    s = json.loads(SPLITS.read_text())
    info = {e["episode"]: e for e in s["episodes"]}
    rng = np.random.default_rng(seed)
    out = []
    cats = {
        "in_dist": [e for e in s["groups"]["real_test"]],
        "workspace": [e for e in s["groups"]["sim_test"] if info[e]["start_mode"] == "workspace"],
        "near_object": [e for e in s["groups"]["sim_test"] + s["groups"]["sim_train"] if info[e]["start_mode"] == "near_object"],
    }
    for cat, eps in cats.items():
        for i, e in enumerate(rng.choice(eps, min(per_cat, len(eps)), replace=False)):
            out.append({"name": f"{cat}_{i}", "category": cat, "from_episode": int(e),
                        "joints_deg": info[int(e)]["start_state"]})
    POSES.write_text(json.dumps(out, indent=1))
    print(f"{len(out)} 자세 -> {POSES}")


def goto(name: str, seconds: float, port: str) -> None:
    from lerobot.robots.so_follower import SOFollower, SOFollowerConfig

    target = {p["name"]: p for p in json.loads(POSES.read_text())}[name]["joints_deg"]
    cfg = SOFollowerConfig(port=port, id="follower", calibration_dir=REPO, use_degrees=True,
                           disable_torque_on_disconnect=False)  # 끊어도 자세 유지 (바로 rollout 이 이어받음)
    robot = SOFollower(cfg)
    robot.connect(calibrate=False)
    try:
        obs = robot.get_observation()
        q0 = np.array([obs[f"{j}.pos"] for j in JOINTS])
        q1 = np.array(target)
        n = int(seconds * 25)
        for k in range(1, n + 1):
            a = 0.5 - 0.5 * np.cos(np.pi * k / n)  # 부드럽게 출발/정지
            robot.send_action({f"{j}.pos": float(v) for j, v in zip(JOINTS, q0 + a * (q1 - q0))})
            time.sleep(1 / 25)
        time.sleep(0.5)
        obs = robot.get_observation()
        err = np.array([obs[f"{j}.pos"] for j in JOINTS]) - q1
        print(f"{name}: 도착 오차(도) {np.round(err, 1).tolist()}")
    finally:
        robot.disconnect()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--per-cat", type=int, default=4)
    m.add_argument("--seed", type=int, default=0)
    sub.add_parser("list")
    g = sub.add_parser("goto")
    g.add_argument("name")
    g.add_argument("--seconds", type=float, default=4.0)
    g.add_argument("--port", default="/dev/so101_follower")
    a = ap.parse_args()
    if a.cmd == "make":
        make(a.per_cat, a.seed)
    elif a.cmd == "list":
        for p in json.loads(POSES.read_text()):
            print(f"{p['name']:16s} {p['category']:12s} {p['joints_deg']}")
    else:
        goto(a.name, a.seconds, a.port)


if __name__ == "__main__":
    main()
