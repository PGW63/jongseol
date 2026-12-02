#!/usr/bin/env bash
# [서버] A: GR00T 서버 + progress PUB(6001). 로그인 노드에서 실행:  bash launch/A_server.sh [잡ID=9736] [GPU=3]
#   기존 gr00t_infer 스텝(15556)이 있으면 끄고, 같은 자리에 피처 서버를 띄운다. 터널: 15556, 6001 -> 로그인 노드
#   로그: runs/infer/feat_server.log   끄기: scancel <잡ID>.<스텝>  (squeue -s -u $USER 로 확인)
set -u
J=${1:-9736}; GPU=${2:-3}
R=/shared/home/futurecar/sygom
D=$(cd "$(dirname "$0")/../src/server" && pwd)   # 이 저장소의 A 코드
CKPT=${CKPT:-$R/runs/so101_vla_n16_tri_atomic8v2_progact/checkpoint-60000}
LOG=$R/runs/infer/feat_server.log
OLD=$(squeue -h -s -u $USER -o "%i %j" | awk -v j="$J" '$2=="gr00t_infer" && index($1, j".")==1 {print $1}')
if [ -n "$OLD" ]; then echo "기존 서버 스텝 종료: $OLD"; scancel $OLD; sleep 5; fi
nohup srun --jobid=$J --overlap --ntasks=1 --cpus-per-task=4 --mem=40G -J gr00t_infer bash -c "
  source $R/env.sh >/dev/null 2>&1
  export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 PYTHONPATH=$R/Isaac-GR00T-so101
  ( while :; do ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
      -R 15556:127.0.0.1:15556 -R 6001:127.0.0.1:6001 futurecar@165.246.75.159; echo '### 터널 끊김 - 5초 뒤 재접속'; sleep 5; done ) &
  cd $D && exec $R/Isaac-GR00T-n1.6/.venv/bin/python -u run_so101_server_feat.py --model-path $CKPT --expect mu3 \
    --host 127.0.0.1 --port 15556 --feature-port 6001 --feature-bind 127.0.0.1 --feature-log $R/runs/infer/feat_rollout
" > $LOG 2>&1 < /dev/null &
echo "시작함 (로그 $LOG). 준비 대기..."
for _ in $(seq 1 90); do grep -q "Server is ready" $LOG && { grep -E "\[verify\] OK|\[feature\]|Server is ready" $LOG; exit 0; }; sleep 2; done
echo "!! 3분 안에 준비되지 않음. 로그를 확인하세요: tail -50 $LOG"; exit 1
