# 음성 → 계획 → Subtask 실행

"누렁아" 로 깨워 누구 약인지 말하면 인스트럭션을 만들고, Subtask 를 하나씩 로봇에 보내며 완료를 판정한다.
전체 구조는 `docs/VLA_아키텍처.png`.

| 폴더 | 역할 | 실행하는 파일 |
|---|---|---|
| `src/config/` | 사람이 고치는 설정: `task.json` (학습한 Subtask 8 개), `person.json` (사람별 약) | |
| `src/voice/` | 음성: 듣기(STT, DEALER), 말하기(TTS, ROUTER), 이름 맞추기, 약 → 인스트럭션 | `STT.py`, `TTS.py`, `whisper_stt.py` |
| `src/client/` | 아키텍처 B: 지시 분해, ZMQ, Subtask 루프 / 시험용 가짜 A, C | `client.py`, `fake_server.py` |
| `src/completion/` | 완료 판정 MLP: 구조, 데이터, 학습, 추론 | `train_mlp.py`, `infer_mlp.py`, `make_fake_features.py` |
| `src/common/` | 같이 쓰는 것: Claude Haiku 호출, 폴더 위치, ZMQ 포트 | |
| `tests/` | 자동 테스트 | |
| `outputs/` | 실행하면 생기는 것: 계획, 학습 결과, 가짜 피처 (git 제외) | |
| `docs/` | 그림 | |

음성은 API 없이 돈다: 이름은 자모 편집거리로 맞추고 (`name_match.py`), 이름이 그대로 들리지 않았으면 맞는지 되묻는다.
API 키는 `client.py` 가 글로 받은 지시를 나눌 때만 쓴다. `.env` 에 `ANTHROPIC_API_KEY=...` 로 적는다 (git 제외).

## 실행 (이 폴더에서)

```bash
pip install -r requirements.txt            # Linux 마이크: sudo apt install libportaudio2

# 음성
python src/voice/TTS.py                        # 터미널 1
python src/voice/STT.py                        # 터미널 2 -> outputs/voice_plan.json

# 시험 서버로 Subtask 루프 돌리기
python src/completion/make_fake_features.py
python src/completion/train_mlp.py --data outputs/features_fake --out outputs/runs/fake
python src/client/fake_server.py --keys        # 터미널 1 (d 완료, n 미완료, p 멈춤, q 끝)
python src/client/client.py --plan outputs/voice_plan.json --mlp outputs/runs/fake/mlp.pt    # 터미널 2
python src/client/client.py "서랍 열어줘" --plan-only     # 지시 분해만

python -m unittest discover -s tests       # 테스트
```

## ZMQ 포트

번호는 `src/common/ports.py` 한 곳에 있다.

| 포트 | 연결 | bind |
|---|---|---|
| 6000 | client PUSH → 로봇(C) PULL: 지시문, stop | C |
| 6001 | VLA 서버(A) PUB → client SUB: 피처 | A |
| 6002 | client PUSH → 신호 수신측 PULL: 0/1 (임시) | 수신측 |
| 6010 | STT DEALER ↔ TTS ROUTER | TTS |
