"""폴더 위치. 다른 코드는 여기 있는 것만 쓴다."""

from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parent
CONFIG = SRC / "config"
OUTPUTS = ROOT / "outputs"
TASK_FILE = CONFIG / "task.json"
PERSON_FILE = CONFIG / "person.json"
ENV_FILE = ROOT / ".env"
PLAN_FILE = OUTPUTS / "plan.json"
VOICE_PLAN_FILE = OUTPUTS / "voice_plan.json"
