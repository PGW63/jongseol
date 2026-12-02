@echo off
REM [컴퓨터1] C: 로봇 클라이언트. 저장소의 TEMP\launch\C_robot.bat 을 그대로 실행 (src\robot 코드를 쓴다).
REM   먼저 다른 창에서 터널 (서버 GR00T 15556, B 의 계획 6003, B -> 이 노트북 6000):
REM     ssh -N -L 15556:127.0.0.1:15556 -L 6003:127.0.0.1:6003 -R 6000:127.0.0.1:6000 futurecar@165.246.75.159
REM   처음에는 모터 명령 없이:  set DRY=--dry-run   그리고 C_robot.bat
REM   시리얼 포트/카메라 번호가 다르면: set COM=COM8 / 아래 --top-cam 등 수정
if "%COM%"=="" set COM=COM10
cd /d "%~dp0..\src\robot"
python so101_gr00t_client_3cam_instr.py --port %COM% --robot-id follower2 --top-cam 2 --wrist-cam 1 --left-cam 3 ^
  --host 127.0.0.1 --server-port 15556 --instruction-port 6000 %DRY%
