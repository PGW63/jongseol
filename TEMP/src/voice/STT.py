"""음성 명령 받기 (ZMQ DEALER). "누렁아" 로 깨우면 누구 약인지 묻고, 이름을 듣고, person.json 으로 로봇 인스트럭션을 만든다.

    python src/voice/TTS.py        # 터미널 1
    python src/voice/STT.py        # 터미널 2

상태 (처음: Running = True, StartTrigger = False)
    Running       True 일 때만 듣는다. TTS 가 말하는 동안은 False 라서 자기 목소리를 듣지 않는다.
    StartTrigger  "누렁아" 를 들었는지.

흐름
    1. 말소리 1마디마다: Whisper 로 글자로 바꾼다 (LLM 은 쓰지 않는다)
    2. StartTrigger 가 False: "누렁아" 와 비슷한 소리가 있으면 TTS 에 시작 트리거, Running = False, StartTrigger = True
    3. TTS 가 다 말하면 done -> Running = True
    4. StartTrigger && Running: 다시 듣고 누구의 약인지 이름의 소리로 고른다 (name_match.py).
       이름이 그대로 들리지 않았으면 맞는지 물어보고, "네" 라고 해야 진행한다
    5. person.json 에서 그 사람의 약을 읽어 인스트럭션 생성 -> voice_plan.json 저장, 결과를 JSON 한 줄로 stdout 에
    6. Subtask 리스트를 서버의 B(client.py --serve)에 보낸다 (client/plan_link.py). B 가 받았다고 답해야 "준비해 드리겠습니다"
       그다음 StartTrigger = False 로 돌아가 다시 "누렁아" 를 기다린다
--no-server 면 6 을 건너뛴다. 그때는 만든 계획을 client/client.py --plan outputs/voice_plan.json 으로 직접 실행한다.
"""

import argparse
import json
import queue
import signal
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 이 파일을 바로 실행해도 다른 폴더를 찾게 한다
from voice.instruction import Person, PersonError, build, load_people  # noqa: E402
from common.paths import PERSON_FILE, VOICE_PLAN_FILE  # noqa: E402
from common.ports import PLAN_ADDR, TTS_ADDR  # noqa: E402
from client.plan_link import BUSY, NO_ROBOT, NO_SERVER, TIMEOUT, PlanClient  # noqa: E402
from voice.name_match import CANCEL, CONFIRM, SURE, TRIGGER, UNCLEAR, decide, decide_reply, has_trigger  # noqa: E402
from voice.voice_link import SPEAK, START_TRIGGER, TTSClient  # noqa: E402
from voice.whisper_stt import HINT, RATE, WhisperSTT, import_sounddevice, load_audio, log, mic_rate, resample  # noqa: E402

COMMAND_WAIT = 15.0  # 깨운 뒤 이 시간 동안 말이 없으면 다시 잠든다
MAX_RETRY = 3  # 못 알아들었을 때 다시 묻거나 맞는지 확인하는 횟수


class Endpointer:
    """마이크 조각을 모아 말 1마디를 잘라 낸다 (Silero VAD)."""

    def __init__(self, rate: int, end_silence: float = 0.5, max_seconds: float = 15.0):
        self.rate, self.end_silence, self.max_seconds = rate, end_silence, max_seconds
        self.reset()

    def reset(self) -> None:
        self.buf, self.fresh = np.zeros(0, np.float32), 0

    def push(self, chunk: np.ndarray) -> np.ndarray | None:
        """말이 끝났으면 그 부분 (16 kHz), 아니면 None."""
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        self.buf = np.concatenate([self.buf, chunk])
        self.fresh += len(chunk)
        if self.fresh < self.rate * 0.1:
            return None
        self.fresh = 0
        x = resample(self.buf, self.rate)
        speech = get_speech_timestamps(x, VadOptions(min_silence_duration_ms=500, min_speech_duration_ms=200, speech_pad_ms=0))
        if not speech:
            self.buf = self.buf[-self.rate:]  # 말 앞머리가 잘리지 않게 1 초만 남긴다
            return None
        start, end = speech[0]["start"], speech[-1]["end"]
        if len(x) - end < self.end_silence * RATE and len(x) < self.max_seconds * RATE:
            return None
        self.reset()
        pad = int(0.3 * RATE)
        return x[max(0, start - pad):end + pad]


class Mic:
    def __init__(self, device: int | str | None = None):
        sd = import_sounddevice()
        rate = mic_rate(sd, device)
        self.ep = Endpointer(rate)
        # 처리하는 동안 쌓이는 소리는 10 초까지만 (오래된 것부터 버린다)
        self.q: queue.Queue[np.ndarray] = queue.Queue(maxsize=100)
        self.stream = sd.InputStream(samplerate=rate, channels=1, dtype="float32", device=device,
                                     blocksize=rate // 10, callback=self._on_audio)
        self.stream.start()

    def _on_audio(self, data, frames, when, status) -> None:
        if self.q.full():
            try:
                self.q.get_nowait()
            except queue.Empty:
                pass
        self.q.put_nowait(data[:, 0].copy())

    def flush(self) -> None:
        while not self.q.empty():
            self.q.get_nowait()
        self.ep.reset()

    def listen(self, timeout: float | None) -> np.ndarray | None:
        """말 1마디. timeout 초 동안 말이 시작되지 않으면 None (말하는 중이면 끝까지 기다린다)."""
        end = None if timeout is None else time.monotonic() + timeout
        while True:
            try:
                out = self.ep.push(self.q.get(timeout=0.5))
            except queue.Empty:
                out = None
            if out is not None:
                return out
            talking = len(self.ep.buf) > self.ep.rate * 1.5
            if end is not None and time.monotonic() > end and not talking:
                return None

    def close(self) -> None:
        self.stream.close()


class VoiceApp:
    """mic: listen(timeout), flush() / stt: transcribe(audio) / tts: say(kind, text)
    planner: send(person, subtasks) -> (받았는지, 이유). None 이면 파일에만 저장한다."""

    def __init__(self, mic, stt, tts, people: list[Person], drawer: list[str], out: Path = VOICE_PLAN_FILE, planner=None):
        self.mic, self.stt, self.tts, self.drawer, self.out, self.planner = mic, stt, tts, drawer, out, planner
        self.people, self.pending = people, None  # pending: 맞는지 물어보고 답을 기다리는 사람
        self.running, self.start_trigger, self.retry = True, False, 0

    def say(self, kind: str, text: str = "") -> None:
        self.running = False
        try:
            if not self.tts.say(kind, text):  # TTS 의 done 을 기다린다
                log(f"  주의: 소리를 내지 못함 ({text or kind})")
        finally:
            self.mic.flush()  # 말하는 동안 마이크에 들어온 자기 목소리를 버린다
            self.running = True

    def sleep(self) -> None:
        self.start_trigger, self.retry, self.pending = False, 0, None

    def ask_again(self, text: str) -> None:
        self.retry += 1
        if self.retry > MAX_RETRY:
            self.sleep()
            self.say(SPEAK, "잘 알아듣지 못했어요. 필요하면 다시 불러 주세요.")
        else:
            self.say(SPEAK, text)

    def step(self) -> dict | None:
        """말 1마디 처리. 인스트럭션이 만들어지면 돌려준다."""
        audio = self.mic.listen(COMMAND_WAIT if self.start_trigger else None)
        if audio is None:
            log("  말이 없어 대기 상태로 돌아감")
            self.sleep()
            return None
        start = time.perf_counter()
        raw = self.stt.transcribe(audio)
        log(f"  {len(audio) / RATE:.1f} 초 음성, 인식 {time.perf_counter() - start:.2f} 초")
        if not raw:
            return None
        return self.on_command(raw) if self.start_trigger else self.on_idle(raw)

    def on_idle(self, raw: str) -> None:
        log(f"  들음: {raw}")
        if has_trigger(raw):
            self.start_trigger, self.retry = True, 0
            log("  [시작 트리거]")
            self.say(START_TRIGGER)

    def on_command(self, raw: str) -> dict | None:
        if self.pending:
            d = decide_reply(raw, self.pending, self.people)
        else:
            d = decide(raw, self.people, asked=True)  # 인사말이 누구 약인지 묻는다
        log(f"  들음: {raw}  [{d.kind}{' ' + d.person.name if d.person else ''}]")
        if d.kind == SURE:
            return self.make(d.person, raw)
        if d.kind == CANCEL:
            self.sleep()
            self.say(SPEAK, "네, 취소할게요.")
        elif d.kind == CONFIRM:
            self.pending = d.person
            self.ask_again(f"{d.person.name} 님의 약이 맞나요?")
        elif d.kind == UNCLEAR:
            self.pending = None
            self.ask_again("어느 분의 약을 준비할까요?")
        elif self.pending:
            self.ask_again(f"{self.pending.name} 님의 약이 맞나요? 네, 아니요로 말씀해 주세요.")
        else:
            self.ask_again("누구의 약을 준비할지 말씀해 주세요.")
        return None

    def make(self, person: Person, raw: str) -> dict | None:
        self.out.unlink(missing_ok=True)  # 실패했을 때 지난번 계획이 남지 않게 한다
        self.sleep()
        try:
            result = {"heard": raw, **build(person, self.drawer)}
        except PersonError as e:
            log(f"  {e}")
            self.say(SPEAK, str(e))
            return None
        self.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(result["subtasks"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.out)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if self.planner is not None:
            ok, reason = self.planner.send(person.name, result["subtasks"])
            result["sent"] = ok
            if not ok:
                log(f"  서버가 계획을 받지 않음: {reason}")
                self.say(SPEAK, REFUSED.get(reason, REFUSED[""]))
                return result
            log("  서버가 계획을 받음")
        meds = ", ".join(person.medicines)
        self.say(SPEAK, f"{person.name} 님의 약, {meds}{object_particle(meds)} 준비해 드리겠습니다.")
        return result


# 서버(B)가 계획을 받지 않았을 때 하는 말 (이유는 client/plan_link.py)
REFUSED = {
    BUSY: "지금 다른 약을 준비하고 있어요. 끝나면 다시 불러 주세요.",
    NO_ROBOT: "로봇이 연결되어 있지 않아 시작하지 못했어요.",
    NO_SERVER: "로봇 서버에 연결되지 않아 시작하지 못했어요.",
    TIMEOUT: "로봇 서버가 답하지 않아 시작하지 못했어요.",
    "": "로봇 서버가 요청을 받지 않았어요.",
}


def object_particle(word: str) -> str:
    """받침이 있으면 '을', 없으면 '를'."""
    last = word.rstrip()[-1:]
    return "을" if "가" <= last <= "힣" and (ord(last) - 0xAC00) % 28 else "를"


class FileMic:
    """마이크 대신 오디오 파일들을 순서대로 들려준다 (시험용)."""

    def __init__(self, files: list[Path]):
        self.files = list(files)

    def listen(self, timeout):
        if not self.files:
            raise EOFError
        return load_audio(self.files.pop(0))

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--person", type=Path, default=PERSON_FILE)
    ap.add_argument("--out", type=Path, default=VOICE_PLAN_FILE)
    ap.add_argument("--tts", default=TTS_ADDR, help="TTS 서버 주소")
    ap.add_argument("--server", default=PLAN_ADDR, help="계획을 보낼 B(client.py --serve) 주소 (기본: SERVER_HOST)")
    ap.add_argument("--no-server", action="store_true", help="계획을 보내지 않고 파일에만 저장")
    ap.add_argument("--mic", help="마이크 번호 또는 이름 (whisper_stt.py --list-devices)")
    ap.add_argument("--device", default="auto", help="Whisper: auto, cuda, cpu, mps")
    ap.add_argument("--compute-type")
    ap.add_argument("--files", type=Path, nargs="+", help="마이크 대신 쓸 오디오 파일들 (시험용)")
    args = ap.parse_args()

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        people, drawer = load_people(args.person)
    except PersonError as e:
        sys.exit(f"시작 실패: {e}")
    log("Whisper 준비 중...")
    names = ", ".join(n for p in people for n in [p.name, *p.aliases])
    stt = WhisperSTT(device=args.device, compute_type=args.compute_type, hint=f"{TRIGGER}, {names}, {HINT}")
    log(f"Whisper 준비됨: {stt.device} ({stt.compute_type})")
    tts = TTSClient(args.tts)
    mic = FileMic(args.files) if args.files else Mic(int(args.mic) if args.mic and args.mic.isdigit() else args.mic)
    planner = None if args.no_server else PlanClient(args.server)
    if planner:
        log(f"계획을 보낼 곳: {args.server}")
    app = VoiceApp(mic, stt, tts, people, drawer, args.out, planner)
    log(f"'{TRIGGER}' 라고 불러 주세요. 끝내려면 Ctrl-C")
    try:
        while True:
            app.step()
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        mic.close()
        tts.close()
        if planner:
            planner.close()


if __name__ == "__main__":
    main()
