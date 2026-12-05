# 현재 폴더에 들어갈 것.

## `teleop_mj.py`
- 리더암과 무조코 실제 환경에 연결
- 인자로 --headless를 주면 gui없이 실행

## `data_mj.py`
- lerobot format으로 top view, wrist view, robot state의 데이터 취득
- gui를 통해 top view와 wrist view를 보여준다.
- 화면을 세로로 2분할을 한다.
- 밑의 화면을 3분할하고, 1-2는 view를 보여준다.
- 밑의 화면 3에는 지금까지 dataset을 보여준다.
- 위의 화면을 2분할 한다.
- 위의 화면에는 로봇의 앞쪽 뷰 두개를 추가하여 로봇을 바라본다.
- '1'을 누를 시 데이터 취득 시작
- '2'를 누를 시 데이터 취득 정지
- '3'을 누를 시 환경 초기화.
- '4'를 누를 시 가장 최근 데이터 삭제
- 환경 초기화시, models/automatic.json 을 읽고 이거에 맞게 환경을 랜덤하게 초기화한다.
## `image_to_3d/`
- 사진 한 장으로 물체 mesh 만들기. 설치와 사용법은 [IMAGE_TO_3D.md](../IMAGE_TO_3D.md)
- `run_triposg.py`: TripoSG 를 8GB GPU 에서 돌리는 실행 스크립트 (→ GLB)
- `glb_to_mj.py`: GLB 를 씬 규약(OBJ, cm, Z-up, 바닥 중심)으로 변환

## `teleop/traj_compare.py`
- 빈 월드에 SO-101 만 띄우고, 정해진 끝점 궤적(line / circle / square / figure8)을 화면에 그린다
- `run --mode teleop`: 리더암으로, `run --mode keyboard`: 키보드(w/s a/d q/e) + IK 로 궤적을 따라간다
- 궤적마다 기록을 `results/traj_compare/*.npz` 로 저장 (기준점, 끝점, 관절)
- `plot`: 모은 기록으로 궤적별 tracking / path RMSE 막대그래프 + 경로 겹쳐 그리기 + 시간별 오차를 한 장에

## `teleop/pnp_compare.py`
- 빈 월드에 큐브와 목표 구역을 놓은 씬(`models/scene/scene_pnp.xml`)에서 pick & place
- `run --mode teleop | keyboard`: 같은 seed 면 큐브/목표 배치가 같아 두 모드를 같은 조건에서 비교
- 키보드 모드는 그리퍼가 항상 아래를 보게 하는 IK + 손목 회전(z/x) + 그리퍼(space)
- 시행마다 `results/pnp_compare/*.npz` 로 저장, `plot` 으로 성공률 / 시간 / 이동 거리 / jerk / 들어 올린 횟수 비교

## `teleop/real_sim_compare.py`
- 실물 텔레옵 데이터(IDM 캐시 `arrays.npz`)의 액션을 빈 월드 SO-101 에 그대로 재생하고, 실물 관절 state 와 RMSE 비교 (정규화 단위 + 도)
- 관절마다 median(실물 - 시뮬) 을 영점(제로 캘리브레이션) 차이로 보고 액션에 더해 다시 재생 → 보정 전/후 RMSE
- 그리퍼는 실물이 물체를 쥔 구간(실물이 3 이상 더 열린 상태가 0.5 초 넘게)을 빼고 따로 RMSE
- `results/real_sim_compare/` 에 `real_vs_sim.png`(관절별 sim(파랑)/real(주황) 궤적 + 전체 real - sim 분포 한 장), `rmse.json`

## `autogen_mj.py` + `autogen/` (자동 데이터 생성)
- 리더암 없이 스크립트 전문가로 **원자 작업(atomic task)** 단위 에피소드를 만들고, 저장될 때마다 CI 처럼 검증한다
- `autogen/scene.py`: 에피소드마다 MjSpec 으로 씬을 새로 컴파일 (물체 넓게 재배치/일부 제거, 소품 1~5개 추가, 서랍 열림, 바닥/색/조명/카메라/물리 랜덤화). 범위는 `models/autogen.json`
- `autogen/start_pose.py`: 시작 자세 = workspace(작업 공간에서 고르게) / random / near_object(다른 물체 근처, 앞 작업이 끝난 자리처럼) / home / rest
- `--tasks atomic --per-task 50`: 트롤리 원자 작업 8 개(서랍 열기/닫기, 파우치·크림·안약·stick → 트레이, 발포정 → 컵). 배치는 `models/atomic_tasks.json`. `--split` 이면 작업마다 폴더를 나눠 저장
- `autogen/tasks.py`: pick, pick_place, place_in(컵·트레이), open_drawer, close_drawer, press_bell. 잡기 후보(피치 0~70도) 탐색 + 경로 충돌 미리 확인
- `autogen/expert.py`, `autogen/noise.py`: min-jerk 구간 실행 + 관절 노이즈 (빠른 손떨림 + 느린 자세 흐름, OU 과정, 정밀 구간에서 줄임)
- `autogen/episode.py`: 에피소드 하나 = 작은 LeRobot 데이터셋 + `sim/trace.npz`(매 틱 관절·물체·접촉) + `sim/meta.json`
- `autogen/checks.py`: 시간 안에 잡았는가 / 제대로 집었는가(두 조 접촉 비율, 손 안 미끄러짐) / 제대로 옮겼는가(목표 오차, 기울기, 놓았는가) + 충돌·다른 물체·관절 한계·명령 속도 + 저장 데이터(디코딩, 프레임 수, 범위, timestamp)
- `autogen/pipeline.py`: 생성 워커 N 개 + 검증 프로세스 M 개 (또는 inline), 작업별 통과 수를 맞춰 배분, 통과한 것만 병합
