"""TTS 서버 (ZMQ ROUTER). 시작 트리거나 글을 받으면 Supertonic 으로 말하고, 다 말하면 STT 에 done 을 보낸다.

    python src/voice/TTS.py                       # 먼저 켜 두고 STT.py 를 켠다
    python src/voice/TTS.py --say "안녕하세요"      # 소리만 시험

Supertonic 은 Supertone 의 오프라인 TTS 라 API 키가 필요 없다. 처음 실행할 때 모델 (약 400 MB) 을 받는다.
"""

import argparse
from pathlib import Path
import sys
import signal
import time

import numpy as np
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 이 파일을 바로 실행해도 다른 폴더를 찾게 한다
from common.ports import TTS_ADDR  # noqa: E402
from voice.voice_link import DONE, SPEAK, START_TRIGGER, decode  # noqa: E402

GREETING = "네, 어떤 분의 약을 준비해드릴까요?"


class Speaker:
    def __init__(self, voice: str = "F1", speed: float = 1.05, volume: float = 1.0, device: int | str | None = None):
        from supertonic import TTS
        from voice.whisper_stt import import_sounddevice

        self.sd, self.tts = import_sounddevice(), TTS(auto_download=True)
        self.style = self.tts.get_voice_style(voice_name=voice)
        self.speed, self.volume, self.device = speed, volume, device
        self.cache: dict[str, np.ndarray] = {}

    def synth(self, text: str) -> np.ndarray:
        """한 번 만든 말은 다시 만들지 않는다. 앞 무음 (약 0.4 초) 은 잘라 바로 들리게 한다."""
        if text not in self.cache:
            wav, _ = self.tts.synthesize(text, voice_style=self.style, total_steps=5, lang="ko", speed=self.speed)
            wav = wav.reshape(-1)
            loud = np.flatnonzero(np.abs(wav) > 0.01)
            if len(loud):
                wav = wav[max(0, loud[0] - int(0.05 * self.tts.sample_rate)):]
            if len(self.cache) >= 100:
                self.cache.pop(next(iter(self.cache)))
            self.cache[text] = np.clip(wav * self.volume, -1, 1)
        return self.cache[text]

    def speak(self, text: str) -> None:
        """다 말할 때까지 돌아오지 않는다."""
        wav = self.synth(text)
        self.sd.play(wav, self.tts.sample_rate, device=self.device)
        # sd.wait() 는 스피커가 멈추면 (절전, 블루투스 끊김) 영영 안 돌아온다
        end = time.monotonic() + len(wav) / self.tts.sample_rate + 3.0
        while self.sd.get_stream().active:
            if time.monotonic() > end:
                self.sd.get_stream().abort()
                raise TimeoutError("스피커가 재생을 끝내지 못했습니다.")
            time.sleep(0.02)


class TTSServer:
    def __init__(self, speak, addr: str = TTS_ADDR, greeting: str = GREETING):
        self.speak, self.greeting, self.running = speak, greeting, True
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.ROUTER)
        self.sock.bind(addr)
        self.addr = self.sock.getsockopt_string(zmq.LAST_ENDPOINT)

    def handle(self, m: dict) -> bool:
        text = self.greeting if m["type"] == START_TRIGGER else m.get("text") if m["type"] == SPEAK else None
        if not isinstance(text, str) or not text.strip():
            print(f"  말할 것이 없는 메시지: {m}", flush=True)
            return False
        start = time.perf_counter()
        try:
            self.speak(text)
        except Exception as e:  # 소리를 못 내도 STT 가 멈춰 있지 않게 답은 보낸다
            print(f"  음성 출력 실패: {type(e).__name__} {e}", flush=True)
            return False
        print(f"  말함 ({time.perf_counter() - start:.1f} 초): {text}", flush=True)
        return True

    def run(self) -> None:
        try:
            while self.running:
                if not self.sock.poll(200):
                    continue
                frames = self.sock.recv_multipart()
                m = decode(frames[-1])
                if len(frames) != 2 or m is None:
                    print("  형식이 다른 메시지라 무시", flush=True)
                    continue
                ok = self.handle(m)
                self.sock.send_multipart([frames[0], b'{"type": "%s", "id": %d, "ok": %s}'
                                          % (DONE.encode(), m["id"], b"true" if ok else b"false")])
        except KeyboardInterrupt:
            pass
        finally:
            self.ctx.destroy(linger=500)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--addr", default=TTS_ADDR)
    ap.add_argument("--voice", default="F1", help="F1~F5, M1~M5")
    ap.add_argument("--speed", type=float, default=1.05)
    ap.add_argument("--volume", type=float, default=1.0)
    ap.add_argument("--speaker", help="스피커 번호 또는 이름")
    ap.add_argument("--greeting", default=GREETING, help="시작 트리거를 받았을 때 할 말")
    ap.add_argument("--say", help="이 글만 말하고 끝낸다")
    a = ap.parse_args()

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    print("TTS 모델 준비 중...", flush=True)
    sp = Speaker(a.voice, a.speed, a.volume, int(a.speaker) if a.speaker and a.speaker.isdigit() else a.speaker)
    if a.say:
        sp.speak(a.say)
        return
    sp.synth(a.greeting)  # 첫 대답이 늦지 않게 미리 만들어 둔다
    server = TTSServer(sp.speak, a.addr, a.greeting)
    print(f"대기 중 ({a.addr}). 끝내려면 Ctrl-C", flush=True)
    server.run()


if __name__ == "__main__":
    main()
