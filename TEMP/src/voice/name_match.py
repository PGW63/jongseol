"""Whisper 가 잘못 들은 이름을 소리로 맞춘다 (LLM 없음). 한글을 자모로 풀어 편집거리로 비교한다.

누구의 약인지 고르는 규칙 (잘못된 약을 고르느니 되묻는다)
    이름이나 별명이 그대로 들리고 "○○ 약 줘" 꼴이면   SURE     바로 진행
    소리가 비슷하거나 다른 말이 섞여 있으면             CONFIRM  "○○ 님의 약이 맞나요?"
    이름이 없거나 여러 명이면                           UNCLEAR  "어느 분의 약을 준비할까요?"
    그만두라는 말이면 CANCEL, 나머지 (부정, 약 이야기가 아님, 특정 물건 하나) 는 OTHER
"""

import re
from typing import NamedTuple

from voice.instruction import ITEMS, Person

TRIGGER = "누렁아"
TRIGGER_FORMS = (TRIGGER, "누렁이야", "누렁야")
TRIGGER_MIN = 0.8  # 누런아 0.86, 누룽지야 0.78
NAME_MIN = 0.7  # 이보다 안 비슷하면 이름으로 보지 않는다
MARGIN = 0.1  # 1 등과 2 등의 차이가 이보다 작으면 여러 명으로 본다
SECOND_MAX = 0.8  # 2 등도 이만큼 비슷하면 여러 명으로 본다

SURE, CONFIRM, UNCLEAR, CANCEL, OTHER = "sure", "confirm", "unclear", "cancel", "other"

CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONG = " ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"

FILLER = r"(?:저기|있잖아|우리|지금|오늘|이제|빨리|얼른|혹시|아침|점심|저녁|먹을|드실|그럼|좀|음|어|그|저|네|응|누렁아)"
PARTICLE = r"(?:이|님|씨|께서|께|한테|에게|의|가|꺼|거|것|드실|드릴|먹을|좀)"
REQUEST = re.compile(r"줘|줄수|주세|주라|줄래|주실|달라|드려|드릴|준비|챙겨|챙기|가져|갖다|갖고|꺼내|부탁|필요|해주")
# 부탁하는 말 없이 "할머니 약", "할머니 약이요" 로 끝나도 부탁으로 본다
BARE = re.compile(r"(?:약)(?:좀|을|이요|요|이에요|이야|입니다)*")
NOT_MEDICINE = re.compile(r"약속|약국|약간|약사|예약|계약|요약|절약|만약|취약|약점|약도")
CANCEL_RE = re.compile(r"취소|그만|(?:아니|아냐|이제|필요)*(?:요|야)?(?:됐어|됐다|됐습니다|없어)요?$")
NEGATION = re.compile(r"말고|지마|지말|빼고|아니|아냐|안(?:줘|주|챙|가져|해|돼|되|필요)|필요없|싫|못")
# 어절 머리에서만 찾는다 ("김지안 약" 은 안약이 아니다)
ITEM_RE = re.compile("(?<![가-힣])(?:" + "|".join(item.replace(" ", r"\s*") for item in ITEMS) + ")")
ONLY_NAME = re.compile(r"(?:이요|요|이에요|예요|이야|입니다|약|을|할아버지|할머니)*")
# "네", "응" 과 그 비슷한 말. "어" 는 머뭇거리는 소리이기도 해서 혼자일 때는 받지 않는다 ("어 맞아" 는 받는다)
YES_WORD = (r"(?:네|넵|넹|넴|예|응|엉|웅|맞아|맞네|맞지|맞죠|맞습니다|맞아요|맞고요|그래|그렇지|그렇죠|그렇습니다|그럼|당연하지|"
            r"좋아|좋습니다|오케이|ok|okay|알았어|알겠어|그분|그거|이요|요|"
            r"(?:준비|그렇게|빨리|얼른|좀)?(?:해|해줘|해주세요|해줄래|해주라)|챙겨줘|챙겨주세요|가져와|가져다줘|"
            r"부탁해|부탁해요|부탁합니다|부탁드려요|부탁드립니다|주세요|줘)")
YES = re.compile(f"(?:어|아)*{YES_WORD}(?:어|아|{YES_WORD})*")
NO = re.compile(r"^(?:아니|아냐|아뇨|틀렸|틀려|안맞|노)(?:요|야|에요|어)?")


class Decision(NamedTuple):
    kind: str
    person: Person | None = None


def compact(text: str) -> str:
    return re.sub(r"[^가-힣a-z0-9]", "", text.lower())


def jamo(text: str) -> str:
    out = []
    for c in text:
        n = ord(c) - 0xAC00
        if 0 <= n < 11172:
            out += [CHO[n // 588], JUNG[n % 588 // 28], JONG[n % 28].strip()]
        else:
            out.append(c)
    return "".join(out)


def similarity(a: str, b: str) -> float:
    """0 (다름) ~ 1 (같음). 자모 편집거리."""
    x, y = jamo(a), jamo(b)
    if not x or not y:
        return 0.0
    row = list(range(len(y) + 1))
    for i, p in enumerate(x, 1):
        prev, row[0] = row[0], i
        for j, q in enumerate(y, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (p != q))
    return 1 - row[-1] / max(len(x), len(y))


def has_trigger(text: str) -> bool:
    """부르는 말이 있는지. 어절 머리에서 시작하고, ㄴ 으로 시작해 아/야 로 끝나는 것만 (구렁이, 누렁이는 X)."""
    words = [w for w in map(compact, text.split()) if w]
    for i in range(len(words)):
        tail = "".join(words[i:])
        for form in TRIGGER_FORMS:
            w = tail[:len(form)]
            if len(w) == len(form) and jamo(w)[0] == "ㄴ" and jamo(w)[-1] in "ㅏㅑ" and similarity(w, form) >= TRIGGER_MIN:
                return True
    return False


def best_score(text: str, person: Person) -> float:
    """text 에서 이 사람의 이름이나 별명과 가장 비슷한 구간의 점수."""
    best = 0.0
    for name in map(compact, (person.name, *person.aliases)):
        for size in {max(2, len(name) - 1), len(name), len(name) + 1}:
            for i in range(len(text) - size + 1):
                best = max(best, similarity(text[i:i + size], name))
    return best


def find_person(text: str, people: list[Person]) -> tuple[str, Person | None]:
    """(CONFIRM, 가장 비슷한 사람) / (UNCLEAR, None): 여러 명 / (OTHER, None): 아무도 없음"""
    ranked = sorted(((best_score(text, p), p) for p in people), key=lambda x: -x[0])
    score, person = ranked[0]
    if score < NAME_MIN:
        return OTHER, None
    if len(ranked) > 1 and (ranked[1][0] >= SECOND_MAX or score - ranked[1][0] < MARGIN):
        return UNCLEAR, None
    return CONFIRM, person


def names_re(person: Person) -> str:
    names = sorted(map(compact, (person.name, *person.aliases)), key=len, reverse=True)
    return "(?:" + "|".join(map(re.escape, names)) + ")"


def decide(raw: str, people: list[Person], asked: bool = False) -> Decision:
    """asked: 누구 약인지 물어본 뒤인지 (그때는 "할머니" 처럼 이름만 말해도 된다)."""
    text = compact(raw)
    if CANCEL_RE.search(text):
        return Decision(CANCEL)
    if NEGATION.search(text) or ITEM_RE.search(raw):
        return Decision(OTHER)

    found, person = find_person(text, people)
    medicine = NOT_MEDICINE.sub("", text)
    if "약" not in medicine:
        if asked and found == UNCLEAR:
            return Decision(UNCLEAR)
        if not asked or person is None:
            return Decision(OTHER)
        if re.fullmatch(f"{FILLER}*(?:{names_re(person)}{PARTICLE}*)+{ONLY_NAME.pattern}", text):
            return Decision(SURE, person)
        # 잘못 들은 이름만 말한 짧은 답
        return Decision(CONFIRM, person) if len(text) <= 8 else Decision(OTHER)

    after = medicine[medicine.rindex("약"):]
    if not REQUEST.search(text) and not BARE.fullmatch(after):
        return Decision(OTHER)  # "할머니 약 드셨어?"
    if found == UNCLEAR:
        return Decision(UNCLEAR)
    if person is None:
        # 한 명뿐이면 그 사람이겠지만, 다른 이름을 말했을 수도 있으니 확인한다
        return Decision(CONFIRM, people[0]) if len(people) == 1 else Decision(UNCLEAR)
    # 모르는 말이 이름 앞뒤에 붙으면 다른 사람일 수 있다 ("박순자 할머니 약", "할머니 친구 약")
    plain = re.match(f"{FILLER}*(?:{names_re(person)}{PARTICLE}*)+{FILLER}*약", text)
    # "챙겨줬어?" 처럼 지난 일을 묻는 말은 확인한다 ("줄 수 있어" 는 괜찮다)
    past = any(jamo(c)[-1] == "ㅆ" and c not in "있겠" for c in text)
    return Decision(SURE if plain and not past else CONFIRM, person)


def decide_reply(raw: str, pending: Person, people: list[Person]) -> Decision:
    """"○○ 님의 약이 맞나요?" 의 답. SURE: 그 사람으로 진행, CONFIRM: 다시 확인, UNCLEAR: 아니라고 함, OTHER: 모르겠음."""
    text = compact(raw)
    if CANCEL_RE.search(text):
        return Decision(CANCEL)
    if YES.fullmatch(text):
        return Decision(SURE, pending)
    no = NO.match(text)
    rest = text[no.end():] if no else re.sub(r"^(?:네|예|응|맞아요?)+|(?:맞아|맞아요|맞습니다)$", "", text)
    d = decide(rest, people, asked=True) if rest else Decision(OTHER)
    if no:  # "아니, 할아버지 약"
        return d if d.kind == CANCEL or d.person is not None and d.person is not pending else Decision(UNCLEAR)
    return d
