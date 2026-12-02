import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from voice.instruction import CLOSE, ITEMS, OPEN, Person, PersonError, build, load_people
from voice.name_match import CANCEL, CONFIRM, OTHER, SURE, UNCLEAR, decide, decide_reply, has_trigger
from voice.STT import VoiceApp
from voice.TTS import TTSServer
from voice.voice_link import SPEAK, START_TRIGGER, TTSClient

P1 = Person("p1", "김영희", ["할머니"], ["약 파우치", "안약"])
PEOPLE = [Person("p1", "김지한", ["할머니", "지한 할머니"], ["약 파우치", "안약"]),
          Person("p2", "한승수", ["할아버지", "승수 할아버지"], ["물약", "발포정"])]


class Script:
    """말 대본. None 은 침묵."""

    def __init__(self, lines):
        self.lines, self.said, self.flushed, self.app, self.running_while_talking = list(lines), [], 0, None, []

    def listen(self, timeout):
        self.timeout = timeout
        self.cur = self.lines.pop(0)
        return self.cur

    def transcribe(self, audio):
        return audio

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
        app = s.app = VoiceApp(s, s, s, list(people), [], self.out)
        self.assertEqual((app.running, app.start_trigger), (True, False))
        return app, s, [app.step() for _ in lines]

    def test_full_flow(self):
        app, s, r = self.run_app(["안녕", "누런아", "할머니 약 챙겨줘"])
        self.assertEqual(s.said[0], (START_TRIGGER, ""))
        self.assertEqual(r[2]["subtasks"], [ITEMS["약 파우치"][2], ITEMS["안약"][2]])
        self.assertEqual(json.loads(self.out.read_text()), r[2]["subtasks"])
        self.assertEqual((app.running, app.start_trigger), (True, False))
        self.assertEqual((s.running_while_talking, s.flushed), ([False, False], 2))

    def test_no_command_before_trigger(self):
        _, s, _ = self.run_app(["할머니 약 챙겨줘"] * 3)
        self.assertEqual(s.said, [])
        self.assertFalse(self.out.exists())

    def test_waits_for_command_after_trigger(self):
        app, s, _ = self.run_app(["누렁아"])
        self.assertIsNone(s.timeout)
        self.assertEqual((app.running, app.start_trigger), (True, True))
        app, s, _ = self.run_app(["누렁아", None])
        self.assertFalse(app.start_trigger)
        self.assertEqual(s.timeout, 15.0)

    def test_retry_then_sleep(self):
        app, s, _ = self.run_app(["누렁아", "약 줘", "음"], PEOPLE)
        self.assertTrue(app.start_trigger)
        app, s, _ = self.run_app(["누렁아"] + ["음"] * 4, PEOPLE)
        self.assertFalse(app.start_trigger)

    def test_misheard_name_needs_yes(self):
        app, s, r = self.run_app(["누렁아", "김지안 약 챙겨줘", "네, 맞아요"], PEOPLE)
        self.assertIsNone(r[1])
        self.assertEqual(s.said[1], (SPEAK, "김지한 님의 약이 맞나요?"))
        self.assertEqual(r[2]["person"], "김지한")
        self.assertIsNone(app.pending)

    def test_name_only_after_greeting(self):
        _, s, r = self.run_app(["누렁아", "할머니"], PEOPLE)
        self.assertEqual(r[1]["person"], "김지한")
        self.assertEqual(s.said[1], (SPEAK, "김지한 님의 약, 약 파우치, 안약을 준비해 드리겠습니다."))
        _, s, r = self.run_app(["누렁아", "승수 할아버지요"], PEOPLE)
        self.assertEqual(s.said[1], (SPEAK, "한승수 님의 약, 물약, 발포정을 준비해 드리겠습니다."))
        _, s, r = self.run_app(["누렁아", "김지안"], PEOPLE)
        self.assertEqual(s.said[1], (SPEAK, "김지한 님의 약이 맞나요?"))

    def test_no_then_other_name(self):
        _, s, r = self.run_app(["누렁아", "김지안 약 챙겨줘", "아니요", "할아버지"], PEOPLE)
        self.assertEqual(s.said[2], (SPEAK, "어느 분의 약을 준비할까요?"))
        self.assertEqual(r[3]["person"], "한승수")

    def test_unanswered_confirm_makes_no_plan(self):
        for end in (None, "취소해줘"):
            app, _, _ = self.run_app(["누렁아", "김지안 약 챙겨줘", end], PEOPLE)
            self.assertFalse(self.out.exists())
            self.assertEqual((app.start_trigger, app.pending), (False, None))
        app, _, r = self.run_app(["누렁아", "김지안 약 챙겨줘", "글쎄", "음", "음", "네"], PEOPLE)
        self.assertEqual(r, [None] * 6)

    def test_empty_medicines_removes_old_plan(self):
        self.out.write_text("[]")
        _, s, _ = self.run_app(["누렁아", "할머니 약 줘"], [Person("p1", "김영희", ["할머니"], [])])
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


class TestNames(unittest.TestCase):
    def check(self, want, pid, *texts, **kw):
        for t in texts:
            with self.subTest(t):
                d = decide(t, PEOPLE, **kw)
                self.assertEqual((d.kind, d.person and d.person.id), (want, pid))

    def test_trigger_words(self):
        for t in ("누렁아", "누렁아!", "야, 누렁 아.", "누런아", "누룽아", "누렁이야", "느렁아"):
            self.assertTrue(has_trigger(t), t)
        for t in ("누룽지", "누룽지야", "누렁이", "누렁이가 왔다", "구렁이", "구렁이야", "구렁아", "누나야", "노란 약 줘", "누군가", ""):
            self.assertFalse(has_trigger(t), t)

    def test_exact(self):
        self.check(SURE, "p1", "할머니 약 챙겨줘", "김지한 님 약 준비해 주세요.", "지한 할머니 약 줘", "김지한 할머니 약 부탁해",
                   "저기 할머니 약 좀 줄 수 있어?", "할머니 약이요", "할머니 약")
        self.check(SURE, "p2", "할아버지 약 가져와 줘", "한 승 수 약 줘", "승수 할아버지 약 챙겨줘")

    def test_misheard_is_confirmed(self):
        self.check(CONFIRM, "p1", "김지안 약 챙겨줘", "김지안약 챙겨줘", "김치한 약 줘", "김지환 님 약 준비해줘", "할무니 약 줘", "기지한 약 줘", "김지하 약 좀 줘")
        self.check(CONFIRM, "p2", "한성수 약 줘", "한승주 약 챙겨줘", "안승수 약 줘", "하라버지 약 줘", "할아부지 약 줘", "환승수 약 줘")

    def test_maybe_someone_else_is_confirmed(self):
        self.check(CONFIRM, "p1", "박순자 할머니 약 줘", "할머니 친구 약 줘", "외할머니 약 줘", "할머니 약 챙겨줬어?")

    def test_unclear(self):
        self.check(UNCLEAR, None, "약 좀 챙겨줘", "할머니랑 할아버지 약 줘", "할머니랑 한성수 약 줘", "이민수 약 줘", "박철호 약 줘")

    def test_not_a_request(self):
        self.check(OTHER, None, "오늘 날씨 어때", "할머니 안녕", "할머니 약 드셨어?", "할머니 약 말고", "할머니 약 주지 마", "할머니 안약 줘",
                   "물약 가져와", "할머니 약속 챙겨줘")
        self.check(CANCEL, None, "취소", "그만해", "아니 됐어", "됐어요", "할머니 약 취소해줘")

    def test_name_only_after_question(self):
        self.check(OTHER, None, "할머니", "할머니요")
        self.check(SURE, "p1", "할머니", "할머니요.", "김지한 님이요", asked=True)
        self.check(CONFIRM, "p1", "김지안", asked=True)
        self.check(UNCLEAR, None, "할머니 할아버지", asked=True)

    def test_reply(self):
        p1 = PEOPLE[0]
        for t, want, pid in [("네", SURE, "p1"), ("응 맞아", SURE, "p1"), ("네 할머니 약 맞아요", SURE, "p1"), ("아니요", UNCLEAR, None),
                             ("아니 할아버지 약 줘", SURE, "p2"), ("네 할아버지요", SURE, "p2"), ("아니 한성수 약", CONFIRM, "p2"),
                             ("어", OTHER, None), ("어어", OTHER, None), ("어 잠깐만", OTHER, None), ("응 아니", OTHER, None), ("네 아니요", OTHER, None), ("안 맞아요", UNCLEAR, None), ("맞지 않아요", OTHER, None),
                             ("취소", CANCEL, None), ("네 감사합니다", OTHER, None)]:
            with self.subTest(t):
                d = decide_reply(t, p1, PEOPLE)
                self.assertEqual((d.kind, d.person and d.person.id), (want, pid))

    def test_yes_words(self):
        for t in ("네", "네네", "넵", "넹", "예!", "응", "응응", "엉", "웅", "어 맞아", "응 맞아", "맞아요", "그래요", "그렇지", "맞지",
                  "오케이", "OK", "좋아", "그럼", "당연하지", "준비해줘", "부탁해요", "네 부탁드려요", "네 그렇게 해주세요", "응 해줘",
                  "네 맞습니다", "네, 그분이요", "응 그거"):
            with self.subTest(t):
                self.assertEqual(decide_reply(t, PEOPLE[0], PEOPLE).kind, SURE)

    def test_single_person_without_name(self):
        self.assertEqual(decide("약 줘", [P1]), (CONFIRM, P1))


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
