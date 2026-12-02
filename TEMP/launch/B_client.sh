#!/usr/bin/env bash
# [서버] B: 완료 판정(GR00T progress >= 0.9) + 지시문 전송 (src/client/client_progress.py --serve). MLP/학습 없음.
#   로그인 노드에서:  FOLLOWER2_HOST=<컴퓨터2 IP> bash launch/B_client.sh [잡ID=9736]
# GPU 노드에서 돈다 (로그인 노드에서 python 금지). 연결은 A 와 같은 방식으로 GPU 노드 -> 로그인 노드 ssh 터널:
#   -L 6000  : B -> 로그인 노드 6000 -> (컴퓨터1 이 연 -R 6000) -> 컴퓨터1 의 C
#   -R 6003  : 컴퓨터1 STT -> (컴퓨터1 이 연 -L 6003) -> 로그인 노드 6003 -> B
#   A 의 progress(6001) 는 같은 GPU 노드라 127.0.0.1 로 바로 받는다.
# 그래서 컴퓨터1 터널은: ssh -N -L 15556:127.0.0.1:15556 -L 6003:127.0.0.1:6003 -R 6000:127.0.0.1:6000 futurecar@165.246.75.159
# 컴퓨터2(6002, 신호)는 GPU 노드에서 FOLLOWER2_HOST:6002 로 직접 붙는다. 안 붙으면 신호만 빠지고 로봇은 계속 돈다.
# B 를 시작하기 전에 컴퓨터1 의 터널과 C 가 켜져 있어야 한다 (B 가 시작할 때 C 에 연결되는지 확인한다).
set -u
J=${1:-9736}
R=/shared/home/futurecar/sygom
LOGIN=${LOGIN:-futurecar@165.246.75.159}
TEMP=${TEMP:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${PY:-$R/Isaac-GR00T-n1.6/.venv/bin/python}; DEPS=${DEPS:-$R/jongseol_ref/jongseol/pydeps}  # anthropic 설치 위치 (서버)
[ -f "$TEMP/.env" ] || [ -n "${ANTHROPIC_API_KEY:-}" ] || echo "참고: API 키 없음 - --serve 는 STT 가 계획을 보내므로 괜찮다"
RUN="
  ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
      -L 6000:127.0.0.1:6000 -R 6003:127.0.0.1:6003 $LOGIN &
  TUN=\$!; trap 'kill \$TUN 2>/dev/null' EXIT; sleep 2
  cd $TEMP && PYTHONPATH=$DEPS SERVER_HOST=127.0.0.1 ROBOT_HOST=127.0.0.1 FOLLOWER2_HOST=${FOLLOWER2_HOST:-127.0.0.1} \
    $PY -u src/client/client_progress.py --serve --threshold ${THRESHOLD:-0.9} --k ${K:-1}"
if [ "$(hostname)" = login-n1 ]; then
  exec srun --jobid=$J --overlap --ntasks=1 --cpus-per-task=2 --mem=8G -J b_client --pty bash -c "$RUN"
else
  bash -c "$RUN"
fi
