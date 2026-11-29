import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from voice.instruction import CLOSE, ITEMS, OPEN, Person, PersonError, build, load_people
from common.llm import LLMError
from voice.STT import VoiceApp, has_trigger
from voice.TTS import TTSServer
from voice.voice_link import SPEAK, START_TRIGGER, TTSClient

P1 = Person("p1", "김영희", ["할머니"], ["약 파우치", "안약"])


class Script:
    """(말, 판단) 대본. None 은 침묵."""

    def __init__(self, lines):
        self.lines, self.said, self.flushed, self.app, self.running_while_talking = list(lines), [], 0, None, []

    def listen(self, timeout):
        self.timeout = timeout
        self.cur = self.lines.pop(0)
        return self.cur

    def transcribe(self, audio):
        return audio[0]

    def fix(self, raw):
        if self.cur[1] == "error":
            raise LLMError("x")
        return self.cur[1] or raw

    def command(self, raw):
        if self.cur[1] == "error":
            raise LLMError("x")
        return raw, self.cur[1]

    def say(self, kind, text=""):
        self.running_while_talking.append(self.app.running)
        self.said.append((kind, text))
        return True

    def flush(self):
        self.flushed += 1


class TestApp(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.out = Path(self.dir.name) / "plan.json"

    def run_app(self, lines, people=(P1,)):
        s = Script(lines)
        app = s.app = VoiceApp(s, s, s, s, list(people), [], self.out)
        self.assertEqual((app.running, app.start_trigger), (True, False))
        return app, s, [app.step() for _ in lines]

    def test_full_flow(self):
        app, s, r = self.run_app([("안녕", None), ("누런아", "누렁아"), ("할머니 약 챙겨줘", "p1")])
        self.assertEqual(s.said[0], (START_TRIGGER, ""))
        self.assertEqual(r[2]["subtasks"], [ITEMS["약 파우치"][2], ITEMS["안약"][2]])
        self.assertEqual(json.loads(self.out.read_text()), r[2]["subtasks"])
        self.assertEqual((app.running, app.start_trigger), (True, False))
        self.assertEqual((s.running_while_talking, s.flushed), ([False, False], 2))

    def test_no_command_before_trigger(self):
        _, s, _ = self.run_app([("할머니 약 챙겨줘", None)] * 3)
        self.assertEqual(s.said, [])
        self.assertFalse(self.out.exists())

    def test_waits_for_command_after_trigger(self):
        app, s, _ = self.run_app([("누렁아", None)])
        self.assertIsNone(s.timeout)
        self.assertEqual((app.running, app.start_trigger), (True, True))
        app, s, _ = self.run_app([("누렁아", None), None])
        self.assertFalse(app.start_trigger)
        self.assertEqual(s.timeout, 15.0)

    def test_retry_then_sleep(self):
        app, s, _ = self.run_app([("누렁아", None), ("약 줘", "unclear_person"), ("음", "other")])
        self.assertTrue(app.start_trigger)
        app, s, _ = self.run_app([("누렁아", None)] + [("음", "other")] * 3)
        self.assertFalse(app.start_trigger)

    def test_cancel_and_llm_error_make_no_plan(self):
        for d in ("cancel", "error"):
            self.run_app([("누렁아", None), ("할머니 약", d)])
            self.assertFalse(self.out.exists())

    def test_trigger_works_without_llm(self):
        app, _, _ = self.run_app([("누렁아", "error")])
        self.assertTrue(app.start_trigger)

    def test_empty_medicines_removes_old_plan(self):
        self.out.write_text("[]")
        _, s, _ = self.run_app([("누렁아", None), ("할머니 약", "p1")], [Person("p1", "김영희", [], [])])
        self.assertFalse(self.out.exists())
        self.assertIn("등록된 약이 없", s.said[-1][1])

    def test_running_restored_when_tts_breaks(self):
        app, s, _ = self.run_app([])

        def boom(*a):
            raise RuntimeError
        s.say = boom
        with self.assertRaises(RuntimeError):
            app.say(SPEAK, "x")
        self.assertTrue(app.running)

    def test_trigger_words(self):
        for t in ("누렁아", "누렁아!", "야, 누렁 아."):
            self.assertTrue(has_trigger(t), t)
        for t in ("누룽지", "누렁이", ""):
            self.assertFalse(has_trigger(t), t)


class TestInstruction(unittest.TestCase):
    def test_example_file(self):
        people, drawer = load_people()
        for p in people:
            build(p, drawer)

    def test_drawer(self):
        r = build(P1, ["안약"])
        self.assertEqual(r["subtasks"], [OPEN, ITEMS["안약"][2], CLOSE, ITEMS["약 파우치"][2]])
        self.assertEqual(r["instruction"], "서랍을 열고, 안약을 트레이에 놓고, 서랍을 닫고, 약 파우치를 트레이에 놓아줘.")
        self.assertTrue(build(P1, ["약 파우치", "안약"])["instruction"].endswith("서랍을 닫아줘."))

    def test_bad_files(self):
        ok = {"id": "a", "name": "A", "aliases": ["x"], "medicines": ["안약"]}
        bad = [{}, {"people": []}, {"people": [ok, ok]}, {"people": [ok, {**ok, "id": "b", "name": "B"}]},
               {"people": [{**ok, "medicines": ["없는약"]}]}, {"people": [{**ok, "medicines": ["안약", "안약"]}]},
               {"people": [ok], "drawer": ["없는약"]}, {"people": [{"id": "a"}]}]
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "p.json"
            for b in bad:
                f.write_text(json.dumps(b))
                with self.subTest(b), self.assertRaises(PersonError):
                    load_people(f)
            with self.assertRaises(PersonError):
                load_people(Path(d) / "none.json")


class TestZmq(unittest.TestCase):
    def serve(self, speak):
        s = TTSServer(speak, "tcp://127.0.0.1:*", "인사")
        th = threading.Thread(target=s.run)
        th.start()

        def stop():
            s.running = False
            th.join()
        self.addCleanup(stop)
        return s

    def test_roundtrip(self):
        said = []
        s = self.serve(said.append)
        a, b = TTSClient(s.addr), TTSClient(s.addr)
        self.assertTrue(a.say(START_TRIGGER))
        self.assertTrue(b.say(SPEAK, "둘"))
        self.assertTrue(a.say(SPEAK, "셋"))
        self.assertFalse(a.say(SPEAK, " "))
        self.assertFalse(a.say("dance"))
        self.assertEqual(said, ["인사", "둘", "셋"])
        a.sock.send(b"junk")
        self.assertTrue(a.say(SPEAK, "넷"))
        a.close(), b.close()

    def test_speaker_error_still_replies(self):
        def boom(t):
            raise OSError("no speaker")
        s = self.serve(boom)
        c = TTSClient(s.addr, timeout=5)
        self.assertFalse(c.say(START_TRIGGER))
        c.close()

    def test_timeout_then_old_reply_ignored(self):
        gate = threading.Event()
        s = self.serve(lambda t: gate.wait(5) if t == "느림" else None)
        c = TTSClient(s.addr, timeout=0.3)
        self.assertFalse(c.say(SPEAK, "느림"))
        gate.set()
        c.timeout = 5
        self.assertTrue(c.say(SPEAK, "다음"))
        c.close()

    def test_no_server(self):
        c = TTSClient("tcp://127.0.0.1:1")
        self.assertFalse(c.say(START_TRIGGER))
        c.close()


if __name__ == "__main__":
    unittest.main()
