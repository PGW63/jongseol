# 종합설계

SO-101 로봇팔로 트롤리 위 약 전달 작업(약 파우치 확인, 서랍에서 약 꺼내기, 컵에 붓고 젓기, 벨 누르기, 트레이·컵 건네기)을 학습시키는 프로젝트입니다.

MuJoCo 시뮬레이션에서 리더암 텔레옵과 스크립트 전문가(원자 작업 자동 생성)로 시연 데이터를 모으고, IDM(Inverse Dynamics Model)으로 액션이 없는 영상(비디오 생성 모델 결과 등)에 액션 라벨을 붙여 정책 학습 데이터를 늘립니다.
모은 데이터로 SmolVLA 를 미세조정해 실물/시뮬/섞은 데이터, 시작 자세 다양화의 효과를 비교합니다 (`vla/`).

## 폴더 구조

```
jongseol/
├── README.md       # 이 문서 (전체 소개)
├── simulation/     # MuJoCo 씬, 리더암 텔레옵, 카메라 캘리브레이션, 데이터 취득
├── IDM/            # Inverse Dynamics Model 학습 · 평가 · 추론
├── vla/            # SmolVLA 학습 · 오프라인/시뮬 closed-loop 평가 · 실물 배포 스크립트
└── datasets/       # LeRobot 포맷 데이터셋 (git 제외). simulation 이 저장하고 IDM 이 읽는다
```

| 폴더 | 내용 | 가상환경 | 문서 |
|---|---|---|---|
| `simulation/` | 트롤리 씬과 SO-101 모델, 환경 랜덤화, 리더암 연결, 카메라 캘리브레이션, `data_mj.py` 데이터 취득 | `simulation/.venv` (MuJoCo, LeRobot) | [simulation/README.md](simulation/README.md) |
| `IDM/` | 두 프레임으로 16스텝 액션을 예측하는 IDM. 학습, held-out 평가, 라벨 없는 영상 추론 | `IDM/.venv` (torch) | [IDM/README.md](IDM/README.md), [IDM/REPORT.md](IDM/REPORT.md) |
| `vla/` | SmolVLA 조건별 미세조정 (real / sim / sim_real / 시작 자세 narrow·diverse / 고정 시작), 오프라인 평가, 시뮬 closed-loop 성공률, 실물 rollout | 외장 디스크 `envs/vla` (torch cu126, LeRobot 0.6.1, MuJoCo) | [vla/README.md](vla/README.md) |
| `datasets/` | 녹화한 데이터셋 또는 외부에서 받은 데이터셋 | | |

`simulation`, `IDM`, `vla` 는 torch 버전이 달라서 가상환경을 따로 씁니다. `simulation` 과 `IDM` 의 명령은 그 폴더 안에서, `vla` 의 명령은 저장소 최상위에서 실행합니다.

`vla` 의 큰 파일(가상환경, 합친 데이터셋, 체크포인트, HF 캐시, 평가 영상)은 루트 디스크가 부족해 외장 디스크 `/media/gw/새 볼륨/jongseol/` 에 둡니다 (`vla/common.py` 의 `ROOT`).

## 설치

```bash
cd simulation && ./scripts/auto_install.sh   # simulation/.venv
cd ../IDM && ./install.sh                     # IDM/.venv

# vla (외장 디스크에 가상환경. GPU 드라이버 535 = CUDA 12.2 라 cu126 torch 를 쓴다)
ROOT="/media/gw/새 볼륨/jongseol"
export UV_CACHE_DIR="$ROOT/uv_cache"
uv venv --python 3.12 "$ROOT/envs/vla"
uv pip install --python "$ROOT/envs/vla/bin/python" torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python "$ROOT/envs/vla/bin/python" "lerobot[smolvla,dataset]==0.6.1" torchcodec==0.10.0 matplotlib mujoco==3.17.0
```

## 전체 흐름

1. **데이터 취득** (`simulation/`): 리더암으로 시뮬레이션 속 SO-101을 조작해 녹화합니다. 결과는 `datasets/<이름>/` 에 LeRobot 포맷으로 저장됩니다.
   ```bash
   cd simulation
   .venv/bin/python src/data_mj.py --task "작업 설명"
   ```
   외부 데이터셋을 쓸 때도 `datasets/` 아래에 두면 됩니다 (LeRobot v3, 6차원 `action`/`observation.state`).

2. **IDM 학습** (`IDM/`): top 카메라 영상과 액션으로 학습합니다.
   ```bash
   cd IDM
   .venv/bin/python src/prepare_data.py --root ../datasets/<데이터셋> --camera observation.images.top --out data/cache/ours_top
   .venv/bin/python src/train.py --model resnet --data data/cache/ours_top --out runs/ours_top_resnet \
     --n-test 10 --bs 64 --lr 3e-4 --wd 1e-4 --steps 6000 --eval-every 500 --save
   .venv/bin/python src/evaluate.py --run runs/ours_top_resnet
   ```

3. **라벨 없는 영상 추론** (`IDM/`): mp4 폴더나 LeRobot 데이터셋에 pseudo-label 을 붙입니다.
   ```bash
   .venv/bin/python src/infer.py --run runs/ours_top_resnet --input <mp4 폴더 또는 ../datasets/<데이터셋>> \
     [--camera observation.images.top] --out <출력 폴더>
   ```

4. **SmolVLA 학습 / 평가** (`vla/`, 저장소 최상위에서): 실물 + 시뮬을 합치고, 조건별로 학습해 비교합니다.
   ```bash
   PY="/media/gw/새 볼륨/jongseol/envs/vla/bin/python"
   $PY vla/prepare_data.py                                            # 실물 + 시뮬 합치기, splits.json
   $PY vla/train.py real sim sim_real real+sim_narrow real+sim_diverse --steps 20000
   $PY vla/compare.py --eval                                          # 오프라인 평가 표
   $PY vla/eval_sim.py --trials 5                                     # 시뮬 closed-loop 성공률 표
   ```

자세한 옵션과 주의사항(카메라·fps 맞추기, 캘리브레이션 유지 등)은 각 폴더의 README를 보세요.

## 참고

1. [so101-simstudio](https://github.com/rocPAI-Forge/so101-simstudio)
2. [robosuite](https://github.com/ARISE-Initiative/robosuite)
3. [DreamGen](https://arxiv.org/abs/2505.12705)
