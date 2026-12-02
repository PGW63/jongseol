# 실행 (컴퓨터1 / 서버 / 컴퓨터2)

완료 판정 = GR00T get_action 의 `progress` 출력 >= 0.9 (MLP 안 씀, 학습 없음).

| 컴퓨터 | 할 일 |
|---|---|
| **서버** (클러스터, 로그인 노드 터미널) | `bash launch/A_server.sh` -> (컴퓨터1 준비 후) `FOLLOWER2_HOST=<컴퓨터2 IP> bash launch/B_client.sh` |
| **컴퓨터1** (로봇 노트북) | 터널 1개, `launch\C_robot.bat`, `python src/voice/TTS.py`, `SERVER_HOST=127.0.0.1 python src/voice/STT.py` |
| **컴퓨터2** | `python src/follower2/signal_receiver.py` |

## 순서
1. 서버: `bash launch/A_server.sh`  (기존 GR00T 서버 스텝을 끄고 progress PUB 판으로 다시 띄운다. "Server is ready" 까지 기다림)
2. 컴퓨터1, 창 1 (터널, 계속 켜 둔다):
   `ssh -N -L 15556:127.0.0.1:15556 -L 6003:127.0.0.1:6003 -R 6000:127.0.0.1:6000 futurecar@165.246.75.159`
3. 컴퓨터1, 창 2: `launch\C_robot.bat`  (처음엔 `set DRY=--dry-run` 먼저)
4. 컴퓨터2: `python src/follower2/signal_receiver.py`
5. 서버: `FOLLOWER2_HOST=<컴퓨터2 IP> bash launch/B_client.sh`
6. 컴퓨터1, 창 3·4: `python src/voice/TTS.py`, `SERVER_HOST=127.0.0.1 python src/voice/STT.py`

## 연결
```
컴퓨터1 C  --15556 (터널)-->  서버 A (GR00T)       --progress 6001-->  서버 B
서버 B     --6000 (터널)--->  컴퓨터1 C (지시문/stop)
컴퓨터1 STT --6003 (터널)-->  서버 B (Subtask 목록)
서버 B     --6002--------->  컴퓨터2 (신호)
```

## 파일
- `src/robot/` (컴퓨터1): `so101_gr00t_client_3cam_instr.py` (C: 6000 으로 지시문 수신) + 기존 클라이언트/contract/constants
- `src/server/` (서버): `run_so101_server_feat.py` + `feature_tap.py` (A: 6001 로 {id, instruction, feat, progress} PUB) + 기존 서버
- `src/client/client_progress.py` (서버): B. `client.py` 를 그대로 쓰고 판정만 progress 로
- 컴퓨터1 패키지: `requirements.txt` + C 용 `opencv-python`, `lerobot` (기존 로봇 클라이언트 환경)
