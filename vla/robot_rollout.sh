#!/usr/bin/env bash
# 학습한 SmolVLA 를 실물 SO-101 에서 돌린다 (lerobot-rollout, 녹화 없이).
#
#   vla/robot_rollout.sh <조건> "<작업 문장>" [시간초] [체크포인트]
#   vla/robot_rollout.sh real+sim_diverse "Pick up the stick and place it on the light wood tray." 40
#
# 카메라 번호는 환경변수로 (기본값은 예시, lerobot-find-cameras opencv 로 확인):
#   CAM_TOP=/dev/video0 CAM_WRIST=/dev/video2 CAM_LEFT=/dev/video4 vla/robot_rollout.sh ...
#
# 학습 데이터와 반드시 같아야 하는 것
#   fps 25            : lerobot-rollout 기본값은 30. 30 으로 돌리면 청크가 20% 빨리 재생된다
#   use_degrees=true  : 데이터셋 관절 단위가 도
#   카메라 이름/해상도 : top / wrist / left, 640x480 -> rename_map 으로 camera1/2/3
#   작업 문장          : 학습 문장과 글자까지 같게 (TEMP/src/config/task.json)
set -euo pipefail
COND=${1:?조건 이름 (real, sim, sim_real, real+sim_narrow, real+sim_diverse)}
TASK=${2:?작업 문장}
DUR=${3:-40}
CKPT=${4:-last}
ROOT="/media/gw/새 볼륨/jongseol"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
POLICY="$ROOT/vla_runs/$COND/checkpoints/$CKPT/pretrained_model"
export HF_HOME="$ROOT/hf_home"

CAMS="{ top: {type: opencv, index_or_path: ${CAM_TOP:-/dev/video0}, width: 640, height: 480, fps: 25}, \
wrist: {type: opencv, index_or_path: ${CAM_WRIST:-/dev/video2}, width: 640, height: 480, fps: 25}, \
left: {type: opencv, index_or_path: ${CAM_LEFT:-/dev/video4}, width: 640, height: 480, fps: 25} }"

exec "$ROOT/envs/vla/bin/lerobot-rollout" \
  --strategy.type=base \
  --policy.path="$POLICY" \
  --robot.type=so101_follower \
  --robot.port="${PORT:-/dev/so101_follower}" \
  --robot.id=follower \
  --robot.calibration_dir="$REPO" \
  --robot.use_degrees=true \
  --robot.cameras="$CAMS" \
  --rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2", "observation.images.left": "observation.images.camera3"}' \
  --fps=25 \
  --task="$TASK" \
  --duration="$DUR"
