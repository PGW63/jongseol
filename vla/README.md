# SmolVLA 학습 / 추론 / 비교 실험

질문: **atomic task 데이터를 만들 때 시작 자세를 다양하게 하는 것이 효과가 있는가?**

`lerobot/smolvla_base` 를 같은 설정으로 미세조정하고, 학습 에피소드만 바꿔서 비교한다.

| 조건 | 학습 데이터 | 보는 것 |
|---|---|---|
| `real` | 실물 train | 기준선 |
| `sim` | 시뮬 train 전부 | 시뮬만으로 실물이 되는가 |
| `sim_real` | 실물 train + 시뮬 train | 시뮬을 더하면 좋아지는가 |
| `real+sim_narrow` | 실물 train + 시뮬 중 **실물 분포 시작** | ┐ 시뮬 개수, 작업 구성 같음 |
| `real+sim_diverse` | 실물 train + 시뮬 중 **다양한 시작** (workspace / near_object / random) | ┘ 차이 = 시작 자세 다양화 효과 |

| `real+fs_diverse` | 실물 train + **고정 시작** 시뮬, 끝에 시작 자세로 복귀, 물체 위치 다양 | ┐ 위 둘과 같은 크기. 시작 자세: 실물분포 / 다양 / 고정 |
| `real+fs_narrow` | 실물 train + 고정 시작 시뮬, 물체 위치 **작업별 거의 고정** (±1 cm, ±5°) | ┘ fs_diverse 와 차이 = 물체 위치 다양화 효과 (위치 오버피팅) |

`real` / `sim` / `sim_real` 만 비교하면 "시뮬 데이터 효과" 와 "시작 자세 효과" 가 섞인다. 아래 두 조건이 시작 자세만 다르게 한 대조군이다.

## 파일

| 파일 | 하는 일 |
|---|---|
| `common.py` | 경로, 카메라 이름 매핑, 조건 정의 |
| `prepare_data.py` | 실물 6 + 시뮬 8 작업을 `vla_all` 하나로 합치고 `splits.json` (시험 에피소드 고정) 생성 |
| `prepare_fixedstart.py` | 고정 시작 시뮬 두 세트를 `vla_all` 뒤에 붙여 `vla_all_fs` 생성 + `splits.json` 에 `fs_*` 그룹 추가 |
| `train.py` | 조건별 `lerobot-train` 실행 (systemd 유닛 `vla-train`, 메모리 상한) |
| `eval_offline.py` | 시험 에피소드 open-loop 평가 (관절 오차, 시작 2 초 오차, 잡는 시점, 입력 지우기) |
| `eval_sim.py` | 시뮬 closed-loop 평가: 정책을 MuJoCo 씬에서 직접 돌려 작업 성공률 (시작 자세 real / diverse / fixed) |
| `compare.py` | 조건별 결과 표 + 시작 자세 '새로움' 구간별 오차 |
| `robot_poses.py` | 실물 평가용 시작 자세 12 개 만들기 / 팔로워를 그 자세로 옮기기 |
| `robot_rollout.sh` | 실물에서 정책 실행 (`lerobot-rollout`, 25 fps) |

큰 파일은 외장 디스크 `/media/gw/새 볼륨/jongseol/` 에 있다.
`envs/vla` (가상환경, torch 2.10 cu126: 드라이버 535 에서 GPU 됨), `datasets/vla_all`, `vla_runs/<조건>`, `hf_home`.

```bash
PY="/media/gw/새 볼륨/jongseol/envs/vla/bin/python"
```

## 1. 데이터

```bash
$PY vla/prepare_data.py          # 합치기 + splits.json
$PY vla/prepare_data.py --splits # splits.json 만 다시
```

- 실물 `Gom-sy/pick_*` 는 **gated** 저장소라 지금 계정(Gunwoo63)으로는 내려받기가 막혀 있다. 로컬에는 앞쪽 6~20 에피소드만 영상이 있어
  그것만 쓴다 (실물 97 에피소드: train 78 / test 19). 접근 승인을 받은 뒤 `real_gomsy/<이름>` 을 `snapshot_download` 로 채우고 위 명령을 다시 돌리면 전부 들어간다.
- 실물 서랍 열기/닫기 데이터는 찾지 못했다. HF 의 `Gunwoo63/so101_trolley_{open,close}_the_drawer` 는 시뮬 데이터 (로컬 `so101_trolley_atomic` 과 같음).
  그래서 서랍 작업은 시뮬에만 있다.
- 실물(h264) 과 시뮬(av1) 은 코덱과 robot_type 만 달라서 그 검사만 풀고 합친다. 시뮬 작업 문장 `Open the Drawer.` 는 배포 문장 `Open the drawer.` 로 고친다.
- 시험 에피소드: 실물 작업별 20 %, 시뮬 작업별 5 개 (실물 분포 시작 2 + 다양한 시작 3). 어떤 조건에서도 학습에 안 쓴다.
- 모든 조건이 같은 정규화 통계 (합친 데이터 전체) 를 쓴다.

### 고정 시작 시뮬 (`so101_trolley_fixedstart_{diverse,narrow}`, 작업별 50 개)

```bash
cd simulation
C="--root '/media/gw/새 볼륨/jongseol/datasets' --tasks atomic --per-task 50 --split --fps 25 --fixed-start real_mean --return-to start --workers 2 --validate inline"
eval python src/autogen_mj.py run --name so101_trolley_fixedstart_diverse $C                                          # 위치 다양
eval python src/autogen_mj.py run --name so101_trolley_fixedstart_narrow --config models/atomic_tasks_narrow.json $C  # 위치 고정
$PY vla/prepare_fixedstart.py
```

- 시작 자세 `real_mean` = 실물 시작 자세 평균. 시뮬에서 `rest` 자세는 트롤리와 부딪혀 못 쓴다.
- `atomic_tasks_narrow.json` 의 `anchor.layouts`: 작업마다 성공한 에피소드 하나의 배치를 고정하고 ±1 cm / ±5° 만 흔든다.
- `vla_all_fs` 는 에피소드 0~496 과 정규화 통계가 `vla_all` 과 똑같다 (평가는 모두 `vla_all_fs` 로).
- 시험: `fs_diverse_test`, `fs_narrow_test` 작업별 5 개씩. 학습: 작업별 개수를 `sim_diverse` 와 똑같이 (156 개).

## 2. 학습

```bash
$PY vla/train.py real sim sim_real real+sim_narrow real+sim_diverse --steps 20000   # 차례로 (조건당 ~2 시간)
$PY vla/train.py real+fs_diverse real+fs_narrow --steps 20000 --mem 8G               # 고정 시작 두 조건
$PY vla/train.py real --steps 60 --save-freq 60 --tag smoke                          # 빠른 시험
tail -f "/media/gw/새 볼륨/jongseol/vla_runs/logs/queue.log"
systemctl --user stop vla-train
```

배치 8, 카메라 3 개 (top / wrist / left -> camera1/2/3, belly 는 안 씀), 이미지 증강 켬. RTX 4060 Ti 에서 2.9 step/s, VRAM 3.7 GB.

## 3. 오프라인 평가 / 비교

```bash
$PY vla/compare.py --eval                 # 끝난 조건을 평가하고 표 -> vla/results/compare@last.md
$PY vla/eval_offline.py --policy <...>/pretrained_model --split real_test --ablate --out vla/results/x   # 하나만, 입력 지우기 포함
```

- `early` (시작 2 초 오차): 시작 자세에서 물체로 출발하는 구간. 시작 자세 효과가 가장 먼저 나타나는 곳.
- `sim_test/diverse`: 실물 데이터에는 없는 낯선 시작에서의 오차.
- 새로움 구간표: 시험 시작 자세가 그 조건 학습 시작 자세들과 얼마나 먼지에 따른 오차. diverse 로 학습한 모델은 '멂' 구간에서 덜 나빠져야 한다.
- 입력 지우기 (`--ablate`): 카메라/상태/문장을 지워도 오차가 안 변하면 그 입력을 안 쓰는 것 (예: 문장 무시 -> 물체 헷갈림).

## 3-2. 시뮬 closed-loop 평가 (성공률)

오프라인 평가는 녹화 장면에서 동작을 맞히는지만 본다. 여기서는 정책 명령으로 시뮬 팔이 움직이고 그 화면을 다시 정책이 본다.

```bash
$PY vla/eval_sim.py --trials 5                         # 5 조건 x 8 작업 x 시작 3 종 x 5 = 600 판, 약 3 시간
$PY vla/eval_sim.py --conds sim --tasks pouch_to_tray --starts diverse --trials 1   # 하나만
$PY vla/eval_sim.py --report                           # 표만 -> vla/results/sim_closed/summary@last.md
```

- 씬/물체 배치/시작 자세는 데이터 생성 코드(`simulation/src/autogen`)로 만들고, 같은 seed 라 모든 조건이 같은 씬을 받는다 (표 끝에 일치 확인).
- 시작 자세: `real` 실물 시작 분포 / `diverse` workspace·near_object·random / `fixed` 실물 시작 평균 한 점.
- 25 fps, 청크 50 개(2 초) 실행 후 다시 예측, 명령 지연 0.07~0.13 s. 판정은 `checks.py` 기준 (용기 안 + 손 뗌이 1 초 유지, 서랍 열림/닫힘).
- 단계: reach (집게가 물체 4 cm 안) / grasp (두 조) / lift / place, 그리고 wrong (엉뚱한 물체를 잡음).
- 영상: `vla_runs/sim_eval/<조건>@<ckpt>/<작업>_<시작>_<시행>.mp4` (top | wrist | left, 왼쪽 위에 단계 표시).
- 주의: 실물만 학습한 `real` 은 시뮬 화면이 낯설어 거의 0 % 가 정상이다. 시작 자세 효과는 시뮬이 들어간 조건끼리 비교한다.

## 4. 실물 평가 (최종 판단)

오프라인 오차는 대리 지표다. 실물에서는 **같은 시작 자세 세트** 로 모든 조건을 돌린다.

```bash
$PY vla/robot_poses.py list                       # in_dist 4 / workspace 4 / near_object 4
$PY vla/robot_poses.py goto workspace_2           # 팔로워를 시작 자세로
CAM_TOP=... CAM_WRIST=... CAM_LEFT=... vla/robot_rollout.sh real+sim_diverse "Pick up the stick and place it on the light wood tray." 40
```

기록할 것 (조건 x 시작 자세 x 작업, 시도마다):

| 항목 | 기준 |
|---|---|
| reach | 40 초 안에 그리퍼가 물체에 닿음 |
| grasp | 물체를 들어 올림 |
| place | 목표(트레이/컵)에 놓음 = 성공 |
| 시간 | 시작부터 놓을 때까지 초 |
| 실패 단계 | approach / grasp / lift / place / 엉뚱한 물체 |

`in_dist` 와 `workspace`, `near_object` 의 성공률 차이가 조건마다 어떻게 다른지가 답이다.
`real+sim_diverse` 가 낯선 시작에서 성공률이 덜 떨어지고 `in_dist` 에서 `real+sim_narrow` 만큼 하면 "시작 자세 다양화가 효과 있음".

배포 때 학습과 반드시 같아야 하는 것: fps 25 (`lerobot-rollout` 기본 30), 관절 단위 도, 카메라 이름과 위치, 640x480, 작업 문장 글자.
