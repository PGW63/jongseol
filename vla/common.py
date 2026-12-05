"""vla/ 스크립트들이 같이 쓰는 경로와 설정.

큰 파일(데이터, 체크포인트, 가상환경, HF 캐시)은 모두 외장 디스크에 둔다 (루트 디스크가 거의 가득 참).
"""

import os
from pathlib import Path

ROOT = Path("/media/gw/새 볼륨/jongseol")
DATASETS = ROOT / "datasets"
REAL_DIR = DATASETS / "real_gomsy"            # Gom-sy/pick_* (실물 텔레옵, 25 fps, 도)
SIM_DIR = DATASETS / "so101_trolley_atomic"   # 자동 생성 시뮬레이션 데이터 (작업별 폴더, autogen_sources.json 에 시작 자세 방식)
WORK = DATASETS / "vla_work"                  # 중간 산출물 (실물 부분집합)
MERGED = DATASETS / "vla_all"                 # 실물 + 시뮬 합친 데이터셋 하나 (조건별 학습은 에피소드 목록으로 고른다)
# vla_all 뒤에 고정 시작 시뮬(so101_trolley_fixedstart_{diverse,narrow})을 붙인 것. 에피소드 0~496 은 vla_all 과 같고
# 정규화 통계도 vla_all 것을 그대로 복사해 둔다 (예전 조건과 같은 정규화). prepare_fixedstart.py 가 만든다
MERGED_FS = DATASETS / "vla_all_fs"
FS_DIR = {"fs_diverse": DATASETS / "so101_trolley_fixedstart_diverse",   # 고정 시작 + 시작으로 복귀, 물체 위치 다양
          "fs_narrow": DATASETS / "so101_trolley_fixedstart_narrow"}     # 고정 시작 + 시작으로 복귀, 작업별 고정 배치 ±1 cm/5°
RUNS = ROOT / "vla_runs"                      # 학습 결과 (체크포인트, 로그)
VLA_PY = ROOT / "envs/vla/bin/python"         # torch cu126 + lerobot[smolvla] 가상환경
HERE = Path(__file__).resolve().parent
SPLITS = HERE / "splits.json"                 # 에피소드 나누기 (prepare_data.py 가 만든다, git 에 남겨 재현)
RESULTS = HERE / "results"

# HF 캐시도 외장 디스크로 (smolvla_base, SmolVLM2 가중치 ~2 GB)
os.environ.setdefault("HF_HOME", str(ROOT / "hf_home"))
os.environ.setdefault("HF_LEROBOT_HOME", str(ROOT / "hf_home/lerobot"))

REAL_SETS = [
    "pick_liquid_sachet",
    "pick_medicine_pouch",
    "pick_the_stick",
    "pick_white_small_round_effervescent_tablet",
    "pick_yellow_cream_container",
    "pick_yellow_white_eye_drop_bottle",
]
SIM_SETS = [
    "open_the_drawer", "close_the_drawer", "sachet_to_tray", "pouch_to_tray",
    "stick_to_tray", "cream_to_tray", "eyedrop_to_tray", "tablet_to_cup",
]
# 배포(TEMP/src/config/task.json)와 똑같은 문장으로 맞춘다. 시뮬은 'Open the Drawer.' 처럼 대문자가 다르다
TASK_FIX = {"Open the Drawer.": "Open the drawer.", "Close the Drawer.": "Close the drawer."}

# smolvla_base 는 카메라 3 개 (camera1~3) 로 사전학습됐다. 위/손목/왼쪽을 쓰고 belly 는 뺀다
RENAME = {
    "observation.images.top": "observation.images.camera1",
    "observation.images.wrist": "observation.images.camera2",
    "observation.images.left": "observation.images.camera3",
}

# 학습 조건: 이름 -> splits.json 의 에피소드 그룹 합집합
CONDITIONS = {
    "real": ["real_train"],
    "sim": ["sim_train"],
    "sim_real": ["real_train", "sim_train"],
    # 시작 자세 다양화 효과 (같은 개수, 시작 자세 분포만 다름)
    "real+sim_narrow": ["real_train", "sim_narrow"],
    "real+sim_diverse": ["real_train", "sim_diverse"],
    # 고정 시작 자세 + 끝에 시작 자세로 복귀 (vla_all_fs 필요). 시뮬 개수/작업 구성은 위 두 조건과 같다
    "real+fs_diverse": ["real_train", "fs_diverse_train"],   # 물체 위치 다양
    "real+fs_narrow": ["real_train", "fs_narrow_train"],     # 물체 위치 거의 고정 (위치 오버피팅)
}
FS_CONDITIONS = {"real+fs_diverse", "real+fs_narrow"}
