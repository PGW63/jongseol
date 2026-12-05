# 시뮬레이션 · 실물 로봇

MuJoCo 트롤리 씬, 리더암 텔레옵, 카메라 캘리브레이션, 데이터 취득 코드입니다. 전체 프로젝트 소개는 [최상위 README](../README.md)를 보세요.

> [!NOTE] 아래 명령은 모두 `simulation/` 폴더에서 실행합니다. 가상환경도 `simulation/.venv` 에 만들어집니다.
>
> ```
> cd simulation
> ```

## 실제 로봇 연결
### 환경 설치
[자동 설치](scripts/auto_install.sh)

```
./scripts/auto_install.sh
```
## 캘리브레이션
### arm 정규화
```
.venv/bin/lerobot-calibrate \
  --teleop.type=so101_leader \
  --teleop.port=$HOME/dev/so101_leader_mj \
  --teleop.id=so101_leader_mj
```
> [!warning] udev 포트 다름 주의
> 
> 가이드에 나오는 udev이름이 다르니 알잘딱 필요


[가이드 영상](https://www.youtube.com/watch?v=vDS5eLKd9lM&t=5s)

[가이드 문서](https://wikidocs.net/328749)

### camera intrinsic calibration
모든 카메라의 포트 번호는 [config파일](src/camera-cali/)에서 각각 지정해주어야 한다.
- head
```
.venv/bin/python src/camera-cali/intrinsic_cali.py top --board 9x6 --square 0.025
```

- wrist
```
.venv/bin/python src/camera-cali/intrinsic_cali.py wrist --board 9x6 --square 0.025
```

- belly
```
.venv/bin/python src/camera-cali/intrinsic_cali.py belly --board 9x6 --square 0.025
```

### head cam to robot base extrinsic calibration 
모든 카메라의 포트 번호는 [config파일](src/camera-cali/)에서 각각 지정해주어야 한다.
```
.venv/bin/python src/camera-cali/headCam_to_Base.py --board 9x6 --square 0.025 --origin 0.30 0.20 --yaw 0
```
## 시뮬레이션 환경

### 모델링
![modeling manual](assets/modeling_manual.png)
1. mesh 생성 - Fusion, TripoSG
   - 사진 한 장으로 만들기: [Image → 3D (TripoSG)](IMAGE_TO_3D.md)
2. texture 입히기 - Blender or MuJoCo
3. Joint 생성(서랍같은 녀석들) - MuJoCo


### 환경 배치 Randomization
- 물건들의 Transformation
- 조명변화
- 바닥 Textrue
```
.venv/bin/python src/tests/randomize_env.py
```
![env-randomization](assets/env_randomize.gif)


### 연결 확인
```
.venv/bin/python src/tests/check_connection_with_leader.py
```
![test](assets/check_calib_mj.gif)

### 시뮬레이션 띄워보기
```
cd <시뮬레이션 환경>
.venv/bin/python -m mujoco.viewer --mjcf=models/scene/scene_trolley.xml
```

### 데이터 취득
> [!NOTE] 기본 instructions
>
> Check the medication pouch. Then, take the medication from the drawer and place it on the left tray. Place the ointment from the top of the drawer on the left tray, followed by the pill bottle. Put the eye-drop bottle in front of the drawer into the cup. Pour the medicine from the bottle on the right tray into the cup, then stir the contents. Press the bell, then hand over the left tray, followed by the cup.

시뮬레이션 키기 & 텔레옵 연결
```
.venv/bin/python   src/teleop_mj.py --headless
```

데이터 취득 (저장소 최상위 `datasets/so101_trolley/` 에 저장. 이름은 `--repo-id`, 경로는 `--root` 로 바꿀 수 있음)
```
.venv/bin/python src/data_mj.py --task "작업 설명"
```
### 자동 데이터 생성 (원자 작업, 리더암 없이)
리더암 텔레옵 대신 **스크립트 전문가**가 원자 작업(atomic task) 단위로 에피소드를 만들고, 에피소드가 저장될 때마다 **CI 처럼 자동 검증**한다. 통과한 것만 합쳐 `data_mj.py` 와 같은 형식(top/belly/wrist/left 640x480, 캘리브레이션한 주점·왜곡 적용, 6차원 state/action (팔은 도, 그리퍼 0~100), 기본 20 fps)의 LeRobot 데이터셋을 만든다.

```
# 300 개가 통과할 때까지 생성 (생성 6 프로세스 + 검증 2 프로세스 병렬)
.venv/bin/python src/autogen_mj.py run --name so101_atomic --episodes 300 --workers 6 --validate parallel --validators 2

# 저장 직후 같은 워커가 바로 검증 (순차)
.venv/bin/python src/autogen_mj.py run --name so101_atomic --episodes 50 --workers 4 --validate inline

# 에피소드 하나를 영상(top | wrist | 옆)으로 보고 검증 결과 출력
.venv/bin/python src/autogen_mj.py preview --task pick_place --seed 3
```

**트롤리 아토믹 작업 8 개 (실물 물체, 지시문 고정)**: 배치 범위는 [atomic_tasks.json](models/atomic_tasks.json)
```
# 작업마다 50 개씩 (총 400). --split: so101_trolley_atomic/<작업 이름>/ 이 각각 독립 데이터셋
# 중간에 끊겨도 같은 명령으로 이어서 채운다
MALLOC_ARENA_MAX=1 .venv/bin/python src/autogen_mj.py run --root "/media/gw/새 볼륨/jongseol/datasets" \
  --name so101_trolley_atomic --tasks atomic --per-task 50 --workers 4 --validate inline --noise 0.15 --fps 25 --split
```
| 이름 | 지시문 |
|---|---|
| `open_the_drawer` | Open the Drawer. (상단) |
| `close_the_drawer` | Close the Drawer. (상단) |
| `pouch_to_tray` | Pick up the medicine pouch and place it on the light wood tray. (medicine3) |
| `sachet_to_tray` | Pick up the long liquid medicine sachet and place it on the light wood tray. (medicine2) |
| `cream_to_tray` | Pick up the yellow cream container and place it on the light wood tray. (medicine1) |
| `eyedrop_to_tray` | Pick up the yellow and white eye drop bottle and place it on the light wood tray. (medicine5) |
| `tablet_to_cup` | Pick up the small round white effervescent tablet and place it in the cup. (medicine4) |
| `stick_to_tray` | Pick up the stick and place it on the light wood tray. |

> [!warning] 워커 하나가 1.3~1.8 GB 를 쓴다. 15 GB 메모리에서는 4 개까지. `systemd-run --user --scope -p MemoryMax=9G ...` 로 상한을 걸면 넘쳐도 이 작업만 죽는다.

**일반 작업 (소품)**

| 원자 작업 | 내용 | 검증 (작업별) |
|---|---|---|
| `pick` | 소품/컵을 집어 들어 올린다 | 시간 안에 잡았는가, 두 조로 계속 쥐었는가·손 안에서 미끄러지지 않았는가, 들려 있는가 |
| `pick_place` | 집어서 트롤리 위 빈 자리로 옮긴다 | + 목표 오차 3.5 cm 이하, 똑바로 섰는가, 놓고 손을 뗐는가, 멈췄는가 |
| `place_in` | 소품을 컵/트레이 안에 넣는다 | + 용기 안, 림 아래, 손을 뗐는가 |
| `open_drawer` / `close_drawer` | 손잡이를 잡고 당긴다 / 앞면을 민다 | 손잡이를 잡았는가, 열림 ≥ 6 cm / 닫힘 ≤ 1.5 cm, 손을 뗐는가 |
| `press_bell` | 벨을 위에서 누른다 | 3 mm 이상 눌렸는가, 다시 올라왔는가 |

공통 검증: 시뮬레이션 안정, 시간 제한, 집게 아닌 팔 링크 충돌, 관통 깊이, 다른 물체를 건드렸는가, 관절 범위, 명령 속도(실물 서보 한계) + 저장 데이터(프레임 수, 비디오 디코딩, 빈 화면, timestamp, action/state 범위와 대응, task 문자열). 기준값은 `--thresholds` JSON 으로 바꾼다 (`src/autogen/checks.py` 의 `DEFAULTS`).

- **시작 자세**: workspace(작업 공간에서 방향·거리·높이·손 기울기를 고르게) / random(관절 무작위) / near_object(다른 물체 근처, 앞 작업이 거기서 끝난 것처럼) / home / rest 를 섞는다 (`--start-mix`)
- **관절 노이즈**: 빠른 손떨림 + 느린 자세 흐름 (OU 과정), 잡기·놓기 구간에서는 줄인다. 속도·경유점·멈칫함도 에피소드마다 다르다 (`--noise`, 0 이면 끔)
- **환경 다양화** (`models/autogen.json`): 물체를 넓게 재배치/회전, 일부 물체 제거, 약병·안약·연고·블록 소품 1~5개(크기·색·질량), 서랍 열림, 바닥 재질·밝기, 트롤리·물체 색, 조명 개수·위치·색·그림자, 카메라 외부 파라미터, 마찰·질량·게인·감쇠
- 에피소드는 `datasets/<name>_work/episodes/` 에 하나씩 저장되고(`report.json` 에 검증 결과), 통과한 것만 `datasets/<name>/` 로 합쳐진다. 다시 실행하면 이어서 센다
- `validate` (다시 검증), `merge` (다시 합치기), `report` (작업별 통과율) 하위 명령도 있다

## 구현 reference
1. [so101-simstudio](https://github.com/rocPAI-Forge/so101-simstudio)
2. [robo-suite](https://github.com/ARISE-Initiative/robosuite)
