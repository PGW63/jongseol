# 음성 → 계획 → Subtask 실행

"누렁아" 로 깨워 누구 약인지 말하면 인스트럭션을 만들고, Subtask 를 하나씩 로봇에 보내며 완료를 판정한다.
전체 구조는 `docs/VLA_아키텍처.png`.

| 폴더 | 역할 | 실행하는 파일 |
|---|---|---|
| `src/config/` | 사람이 고치는 설정: `task.json` (학습한 Subtask 8 개), `person.json` (사람별 약), `follower2_rollout.json` (컴퓨터2 ACT 명령) | |
| `src/voice/` | 음성: 듣기(STT, DEALER), 말하기(TTS, ROUTER), 이름 맞추기, 약 → 인스트럭션 | `STT.py`, `TTS.py`, `whisper_stt.py` |
| `src/client/` | 아키텍처 B: 지시 분해, ZMQ, Subtask 루프, 계획 받기(`--serve`) / 시험용 가짜 A, C / A·C 점검 | `client.py`, `fake_server.py`, `probe.py` |
| `src/follower2/` | 컴퓨터2: 신호를 받아 follower2 ACT 시작 (`config/follower2_rollout.json` 의 명령) | `signal_receiver.py` |
| `src/completion/` | 완료 판정 MLP: 구조, 데이터, 학습, 추론 | `train_mlp.py`, `infer_mlp.py`, `make_fake_features.py` |
| `src/common/` | 같이 쓰는 것: Claude Haiku 호출, 폴더 위치, ZMQ 포트 | |
| `tests/` | 자동 테스트 | |
| `outputs/` | 실행하면 생기는 것: 계획, 학습 결과, 가짜 피처 (git 제외) | |
| `docs/` | 그림, 서버(A-4, C, 피처 추출) 구현 프롬프트 `서버_구현_프롬프트.md` | |

음성은 API 없이 돈다: 이름은 자모 편집거리로 맞추고 (`name_match.py`), 이름이 그대로 들리지 않았으면 맞는지 되묻는다.
API 키는 `client.py` 가 글로 받은 지시를 나눌 때만 쓴다. `.env` 에 `ANTHROPIC_API_KEY=...` 로 적는다 (git 제외).

## 실행 (이 폴더에서)

```bash
pip install -r requirements.txt            # Linux 마이크: sudo apt install libportaudio2

# 음성
python src/voice/TTS.py                        # 터미널 1
python src/voice/STT.py                        # 터미널 2 -> outputs/voice_plan.json

# 시험 서버로 Subtask 루프 돌리기 (계획 파일로)
python src/completion/make_fake_features.py
python src/completion/train_mlp.py --data outputs/features_fake --out outputs/runs/fake
python src/client/fake_server.py --keys        # 터미널 1 (d 완료, n 미완료, p 멈춤, q 끝)
python src/client/client.py --plan outputs/voice_plan.json --mlp outputs/runs/fake/mlp.pt    # 터미널 2
python src/client/client.py "서랍 열어줘" --plan-only     # 지시 분해만

# 시험 서버로 음성 -> B(--serve) -> 신호 수신기 까지 (한 컴퓨터, 터미널 5개)
python src/client/fake_server.py               # A, C 흉내 (6002 도 받으므로 수신기는 다른 포트로)
python src/follower2/signal_receiver.py --bind tcp://127.0.0.1:6102 --dry-run
python src/client/client.py --serve --mlp outputs/runs/fake/mlp.pt --signal tcp://127.0.0.1:6102
python src/voice/TTS.py
python src/voice/STT.py                        # "누렁아" -> 이름 -> B 가 실행

python -m unittest discover -s tests       # 테스트
```

## ZMQ 포트

번호는 `src/common/ports.py` 한 곳에 있다.

| 포트 | 연결 | bind |
|---|---|---|
| 6000 | client PUSH → 로봇(C) PULL: 지시문, stop | C (컴퓨터1) |
| 6001 | VLA 서버(A) PUB → client SUB: 피처 | A (서버) |
| 6002 | client PUSH → 신호 수신기 PULL: 0 tray 끝 / 1 cup 끝 / 2 전부 완료 | 수신기 (컴퓨터2) |
| 6003 | STT DEALER ↔ client(`--serve`) ROUTER: Subtask 리스트 → 받았는지 답 | client (서버) |
| 6010 | STT DEALER ↔ TTS ROUTER | TTS (컴퓨터1) |

## 여러 컴퓨터에서 실행

```
메인 팔로워 ─ 컴퓨터1 ─────────── 서버 ─────────────────── 컴퓨터2 ─ follower2
              C, STT/TTS          A(GR00T), B(--serve)      signal_receiver.py → lerobot-rollout
```

connect 하는 쪽은 상대 IP 를 환경변수나 `.env` 에 적는다 (없으면 127.0.0.1):

| 컴퓨터 | `.env` | 실행 |
|---|---|---|
| 서버 | `ROBOT_HOST=<컴퓨터1>`, `FOLLOWER2_HOST=<컴퓨터2>` | A (`--feature-port 6001`), `client.py --serve --mlp ...` |
| 컴퓨터1 | `SERVER_HOST=<서버>` | C (`--instruction-port 6000`), `TTS.py`, `STT.py` |
| 컴퓨터2 | (없음) | `signal_receiver.py` (pyzmq 만 필요) |

- 흐름: STT 가 Subtask 리스트를 B 에 보냄 → B 가 받았다고 답하면 "준비해 드리겠습니다" → B 가 Subtask 를 하나씩 C 에 보내며 A 의 피처로 완료 판정 → 마지막까지 완료되면 신호 2 → 컴퓨터2 가 follower2 ACT 실행 (`--duration` 초 뒤 끝).
- B 가 실행 중일 때 온 계획은 바로 거절되고 STT 가 "다른 약을 준비하고 있어요" 라고 말한다. 타임아웃이나 오류로 끝나면 신호 2 는 가지 않는다.
- bind 하는 쪽은 0.0.0.0 에 bind 한다. 인증이 없으니 내부망에서만 쓰고 방화벽은 위 포트만 연다.
- A-4 와 C 는 GR00T 쪽 코드를 고쳐야 한다: `docs/서버_구현_프롬프트.md`. 고친 뒤 `probe.py watch` (A 의 피처), `probe.py send` (C 에 지시문) 로 따로 확인한다.
