"""person.json 의 약 목록으로 로봇 인스트럭션을 만든다.

무슨 약인지는 LLM 이 아니라 person.json 만 정한다. LLM 은 '누구인지' 만 고른다 (STT.py).
"""

import json
from dataclasses import dataclass
from pathlib import Path

from common.paths import PERSON_FILE, TASK_FILE

OPEN, CLOSE = "Open the drawer.", "Close the drawer."
# person.json 에 쓰는 이름 -> (말할 때 '~고' 앞, 문장 끝, task.json 의 Subtask)
ITEMS = {
    "물약": ("물약 스틱포를 트레이에 놓", "놓아줘", "Pick up the long liquid medicine sachet and place it on the light wood tray."),
    "약 파우치": ("약 파우치를 트레이에 놓", "놓아줘", "Pick up the medicine pouch and place it on the light wood tray."),
    "막대": ("막대를 트레이에 놓", "놓아줘", "Pick up the stick and place it on the light wood tray."),
    "노란 크림": ("노란 크림을 트레이에 놓", "놓아줘", "Pick up the yellow cream container and place it on the light wood tray."),
    "안약": ("안약을 트레이에 놓", "놓아줘",
           "Pick up the yellow and white eye drop bottle and place it on the light wood tray."),
    "발포정": ("발포정을 컵에 넣", "넣어줘", "Pick up the small round white effervescent tablet and place it in the cup."),
}
DRAWER = {OPEN: ("서랍을 열", "열어줘"), CLOSE: ("서랍을 닫", "닫아줘")}


class PersonError(RuntimeError):
    pass


@dataclass
class Person:
    id: str
    name: str
    aliases: list[str]
    medicines: list[str]


def load_people(path: Path = PERSON_FILE, task_file: Path = TASK_FILE) -> tuple[list[Person], list[str]]:
    """(사람들, 서랍에 든 물건들). 잘못된 내용이 있으면 시작할 때 바로 PersonError."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        tasks = json.loads(task_file.read_text(encoding="utf-8"))
        people = [Person(p["id"], p["name"], list(p.get("aliases", [])), list(p["medicines"])) for p in data["people"]]
        drawer = list(data.get("drawer", []))
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise PersonError(f"{path} 를 읽을 수 없습니다: {type(e).__name__} {e}") from e
    
    if not people or len({p.id for p in people}) != len(people):
        raise PersonError("people 이 비었거나 id 가 겹칩니다.")
    
    names = [n for p in people for n in {p.name, *p.aliases}]

    if len(set(names)) != len(names):
        raise PersonError(f"서로 다른 사람이 같은 이름이나 별명을 씁니다: {sorted(n for n in set(names) if names.count(n) > 1)}")
    
    for p in people:
        if len(set(p.medicines)) != len(p.medicines):
            raise PersonError(f"{p.name}: 같은 약이 두 번 적혀 있습니다.")
        
    unknown = {m for p in people for m in p.medicines} | set(drawer)

    if unknown - set(ITEMS):
        raise PersonError(f"모르는 약 이름입니다: {sorted(unknown - set(ITEMS))}  (쓸 수 있는 이름: {list(ITEMS)})")
    
    missing = [t for t in (OPEN, CLOSE, *(v[2] for v in ITEMS.values())) if t not in tasks]

    if missing:
        raise PersonError(f"task.json 과 맞지 않습니다: {missing}")
    
    return people, drawer


def build(person: Person, drawer: list[str]) -> dict:
    """{"person", "medicines", "instruction", "subtasks"}. 서랍에 든 약을 먼저 꺼내고 닫은 뒤 나머지를 한다."""
    if not person.medicines:
        raise PersonError(f"{person.name} 님에게 등록된 약이 없습니다.")
    inside = [m for m in person.medicines if m in drawer]
    outside = [m for m in person.medicines if m not in drawer]
    steps = ([(*DRAWER[OPEN], OPEN)] + [ITEMS[m] for m in inside] + [(*DRAWER[CLOSE], CLOSE)] if inside else [])
    steps += [ITEMS[m] for m in outside]
    head = [f"{stem}고" for stem, _, _ in steps[:-1]]
    stem, end, _ = steps[-1]
    return {"person": person.name, "medicines": person.medicines, "instruction": ", ".join([*head, stem[:-1] + end]) + ".",
            "subtasks": [s[2] for s in steps]}
