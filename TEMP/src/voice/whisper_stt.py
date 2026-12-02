"""마이크 음성을 Whisper large-v3-turbo 로 글자로 바꾼다 (Linux / macOS, 인터넷 없이 이 컴퓨터에서 처리).

    python src/voice/whisper_stt.py                 # Enter 로 녹음 시작, 다시 Enter 로 끝
    python src/voice/whisper_stt.py --loop          # 여러 번 (Ctrl-C 로 끝)
    python src/voice/whisper_stt.py --file a.wav    # 마이크 대신 오디오 파일 (wav, mp3, m4a ...)

인식한 글자만 stdout 으로 나가고 안내는 stderr 로 나간다. 다른 코드에서는
    from voice.whisper_stt import WhisperSTT, record
    text = WhisperSTT().transcribe(record())
처음 실행할 때 모델 (약 1.6 GB) 을 받아 둔다. 말소리가 없으면 빈 문자열이다.

엔진은 faster-whisper (CTranslate2) 다. NVIDIA GPU 는 cuda (float16), 애플 실리콘 Mac 은 mps (float16), 둘 다 없으면 cpu (int8) 로 돈다.
Linux 에서 마이크를 쓰려면: sudo apt install libportaudio2
"""

import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np

MODEL = "large-v3-turbo"
RATE = 16000
MAX_SECONDS = 60.0
# 자주 나오는 낱말을 알려 주면 비슷한 소리와 덜 헷갈린다 (task.json 의 물건들)
HINT = "서랍, 트레이, 물약 스틱포, 약 파우치, 막대, 노란 크림통, 안약, 발포정, 컵."


def log(*a) -> None:
    print(*a, file=sys.stderr, flush=True)


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    import ctranslate2

    if ctranslate2.get_cuda_device_count() > 0:
        return "cuda"
    try:  # 애플 실리콘 Mac 의 GPU. M4 에서 1 마디에 cpu 5.3 초, mps 1.8 초
        if sys.platform == "darwin" and ctranslate2.get_supported_compute_types("mps"):
            return "mps"
    except ValueError:  # mps 를 모르는 ctranslate2
        pass
    return "cpu"


class WhisperSTT:
    def __init__(self, model: str = MODEL, language: str | None = "ko", device: str = "auto",
                 compute_type: str | None = None, hint: str = HINT):
        from faster_whisper import WhisperModel

        self.device = pick_device(device)
        self.compute_type = compute_type or ("int8" if self.device == "cpu" else "float16")
        try:
            self.model = WhisperModel(model, device=self.device, compute_type=self.compute_type)
        except (RuntimeError, ValueError) as e:
            if device != "auto" or self.device != "mps":
                raise
            log(f"  Mac GPU 를 쓸 수 없어 CPU 로 돌림 (느림): {e}")
            self.device, self.compute_type = "cpu", "int8"
            self.model = WhisperModel(model, device="cpu", compute_type="int8")
        self.language, self.hint = language, hint

    def transcribe(self, audio: np.ndarray) -> str:
        """audio: 16 kHz 모노 float32 (-1~1)."""
        audio = np.asarray(audio, np.float32).reshape(-1)
        if not np.isfinite(audio).all():
            raise ValueError("오디오에 NaN 또는 inf 가 있습니다.")
        if audio.size == 0:
            return ""
        # vad_filter: 말소리 구간만 남긴다. Whisper 는 무음에서 없는 말을 지어내는데, 말소리가 없으면 결과가 비게 된다
        segments, _ = self.model.transcribe(
            audio, language=self.language, initial_prompt=self.hint or None, vad_filter=True,
            condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segments).strip()


def load_audio(path: Path) -> np.ndarray:
    from faster_whisper.audio import decode_audio

    if not path.exists():
        raise SystemExit(f"파일이 없습니다: {path}")
    return decode_audio(str(path), sampling_rate=RATE)


def import_sounddevice():
    try:
        import sounddevice
    except OSError as e:  # Linux 에서 PortAudio 라이브러리가 없을 때
        raise SystemExit(f"마이크를 쓸 수 없습니다. Linux 면 sudo apt install libportaudio2 ({e})") from e
    return sounddevice


def resample(x: np.ndarray, rate: int) -> np.ndarray:
    """rate -> 16 kHz. 내릴 때는 먼저 고주파를 잘라 잡음이 접혀 들어오지 않게 한다."""
    if rate == RATE or not len(x):
        return x.astype(np.float32)
    n = round(len(x) * RATE / rate)
    spec = np.fft.rfft(x)[:n // 2 + 1]
    return (np.fft.irfft(spec, n) * n / len(x)).astype(np.float32)


def mic_rate(sd, device: int | str | None) -> int:
    """Linux(ALSA) 마이크는 16 kHz 로 안 열리는 것이 많아서, 안 되면 그 마이크의 기본값으로 열고 바꾼다."""
    try:
        sd.check_input_settings(device=device, channels=1, dtype="float32", samplerate=RATE)
        return RATE
    except (sd.PortAudioError, ValueError):
        try:
            return int(sd.query_devices(device, "input")["default_samplerate"])
        except (sd.PortAudioError, ValueError) as e:
            raise SystemExit(f"마이크를 찾지 못했습니다. whisper_stt.py --list-devices 로 확인하세요. ({e})") from e


def record(max_seconds: float = MAX_SECONDS, device: int | str | None = None) -> np.ndarray:
    """Enter 로 시작, Enter 로 끝. 16 kHz 모노 float32."""
    sd = import_sounddevice()
    rate = mic_rate(sd, device)
    log("Enter 를 누르고 말하세요...")
    input()
    chunks, total, full = [], 0, threading.Event()

    def on_audio(data, frames, when, status):
        nonlocal total
        if status:
            log("  녹음 경고:", status)
        if full.is_set():
            return
        chunks.append(data[:, 0].copy())
        total += frames
        if total >= max_seconds * rate:
            full.set()
            log(f"  최대 {max_seconds:.0f} 초에 닿아 녹음을 멈췄습니다. Enter 를 누르세요.")

    try:
        with sd.InputStream(samplerate=rate, channels=1, dtype="float32", device=device, callback=on_audio):
            log("녹음 중... 다 말했으면 Enter")
            input()
    except sd.PortAudioError as e:
        raise SystemExit(f"마이크를 열지 못했습니다. --list-devices 로 확인하세요. ({e})") from e
    return resample(np.concatenate(chunks), rate) if chunks else np.zeros(0, np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--file", type=Path, help="마이크 대신 쓸 오디오 파일")
    ap.add_argument("--loop", action="store_true", help="계속 반복")
    ap.add_argument("--language", default="ko", help="ko, en ... 또는 auto (기본 ko)")
    ap.add_argument("--no-hint", action="store_true", help="낱말 힌트를 쓰지 않는다")
    ap.add_argument("--device", default="auto", help="auto, cuda, mps, cpu")
    ap.add_argument("--compute-type", help="기본 cuda, mps=float16, cpu=int8")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--mic", help="마이크 번호 또는 이름")
    ap.add_argument("--list-devices", action="store_true", help="마이크 목록")
    args = ap.parse_args()
    if args.list_devices:
        for i, d in enumerate(import_sounddevice().query_devices()):
            if d["max_input_channels"] > 0:
                print(i, d["name"])
        return
    mic = int(args.mic) if args.mic and args.mic.isdigit() else args.mic
    log("모델 준비 중... (처음에는 다운로드 약 1.6 GB)")
    stt = WhisperSTT(args.model, None if args.language == "auto" else args.language, args.device, args.compute_type,
                     "" if args.no_hint else HINT)
    log(f"준비됨: {args.model}, {stt.device} ({stt.compute_type})")
    try:
        while True:
            audio = load_audio(args.file) if args.file else record(device=mic)
            start = time.perf_counter()
            text = stt.transcribe(audio)
            log(f"  {len(audio) / RATE:.1f} 초 음성, 인식 {time.perf_counter() - start:.2f} 초")
            if text:
                print(text, flush=True)
            else:
                log("  말소리를 찾지 못했습니다. 마이크와 마이크 권한을 확인하세요.")
            if args.file or not args.loop:
                sys.exit(0 if text else 1)
    except (KeyboardInterrupt, EOFError):
        sys.exit(130)


if __name__ == "__main__":
    main()
