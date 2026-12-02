이 컴퓨터는 SO-101 로봇 팔(follower2)과 카메라 3대가 연결된 Windows 노트북이다 (역할 이름: "컴퓨터1", 로봇 클라이언트 C).
원격 GPU 서버에서 GR00T 추론 서버(A)와 진행 판정 클라이언트(B)가 돌고, 이 노트북은 SSH 터널로 서버에 붙는다.
나를 도와 아래 순서대로 설치와 실행을 진행해 줘. 각 단계는 실행 전에 무엇을 하는지 한 줄로 말하고, 오류가 나면 원인을 찾아 알려 줘.
코드는 고치지 말고, 포트·카메라 번호 같은 설정만 필요하면 바꿔라.

## 1. 설치 (처음 한 번)
- 기존에 로봇을 돌리던 파이썬 환경(lerobot, opencv-python 이 설치된 conda/venv)을 찾아서 활성화한다. 어떤 환경인지 모르면 `conda env list` 등으로 찾아 나에게 확인받아라.
- 저장소 받기:
  git clone -b server-progress https://github.com/PGW63/jongseol.git
  cd jongseol\TEMP
  pip install -r requirements.txt
- 확인: `python -c "import lerobot, cv2, zmq, msgpack, faster_whisper, sounddevice, supertonic, anthropic; print('ok')"` 가 ok 를 출력해야 한다.
- `ssh` 가 있는지 확인한다 (Windows 10 이상 기본 내장).

## 2. 하드웨어 확인
- 로봇 시리얼 포트: 기본값 COM10. 장치 관리자나 `python -m serial.tools.list_ports` 로 실제 포트를 확인하고, 다르면 실행 전에 `set COM=COMx` 를 한다.
- 카메라 번호: 기본값 top=2, wrist=1, left=3. OpenCV 로 0~5번을 하나씩 열어서 각각 어느 카메라인지 확인하게 도와 줘. 다르면 `TEMP\launch\C_robot.bat` 의 `--top-cam/--wrist-cam/--left-cam` 값만 고친다.

## 3. 실행 (서버 쪽에서 A_server.sh 가 "Server is ready" 를 띄운 뒤)
cmd 창을 4개 쓴다. 이 순서를 지킨다.

창 1. 터널 (계속 켜 둔다, 비밀번호를 물으면 내가 직접 입력):
  ssh -N -L 15556:127.0.0.1:15556 -L 6003:127.0.0.1:6003 -R 6000:127.0.0.1:6000 futurecar@165.246.75.159

창 2. 로봇 클라이언트 C:
  cd jongseol\TEMP
  set DRY=--dry-run        (처음 시험할 때만. 모터는 움직이지 않는다)
  launch\C_robot.bat
  -> "지시문 대기" 가 나오면 성공. dry-run 으로 문제가 없으면 `set DRY=` 로 비우고 다시 실행한다.

  (이 시점에 컴퓨터2 신호 수신기와 서버 B_client.sh 가 켜진다. 서버에 "계획 대기 중" 이 뜨면 다음으로 간다)

창 3. TTS:
  cd jongseol\TEMP
  python src\voice\TTS.py

창 4. STT:
  cd jongseol\TEMP
  set SERVER_HOST=127.0.0.1
  python src\voice\STT.py

이제 마이크에 말로 지시하면 STT 가 Subtask 목록을 서버 B 로 보낸다. B 는 GR00T progress 가 0.9 이상이 되면 다음 지시문을 로봇에 보낸다.

## 4. 연결 구조 (디버깅 참고)
- C -> 서버 A (GR00T): localhost 15556 (터널 -L)
- 서버 B -> C (지시문/stop): 이 노트북 6000 (터널 -R)
- STT -> 서버 B (계획): localhost 6003 (터널 -L)

## 5. 자주 나는 오류
- 창 2 "server unreachable": 서버 A 가 아직 안 떴거나 창 1 터널이 끊겼다.
- 서버 B 쪽 "C에 연결하지 못했습니다": 창 1 또는 창 2 가 꺼져 있다.
- 마이크/스피커 오류: sounddevice 로 장치 목록(`python -m sounddevice`)을 보고 기본 장치를 확인한다.
- 끌 때는 각 창에서 Ctrl-C.

세 컴퓨터를 실제로 연결해 본 적은 아직 없다. 오류가 나면 전체 메시지를 보여 주고, 서버 쪽 문제로 보이면 그렇게 말해 줘.

- 터널 명령에 서버 IP와 계정 이름이 들어 있습니다. 이미 push한 launch 파일에 있는 값과 같습니다.
- 서버 쪽 ①(A_server.sh)과 ⑤(B_client.sh)는 이 서버에서 직접 실행하면 됩니다.
