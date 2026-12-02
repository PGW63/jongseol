"""STT -> B(--serve) -> C/A -> 신호 수신기 까지, 로봇과 GPU 없이."""

import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from client.client import load_tasks, serve_one
from client.fake_server import FakeServer
from client.link import Link, LinkError
from client.plan_link import BUSY, NO_ROBOT, NO_SERVER, TIMEOUT, PlanClient, PlanServer, decode_plan
from follower2.signal_receiver import SignalReceiver, decode_signal, load_command
from voice.instruction import ITEMS, Person
from voice.STT import REFUSED, VoiceApp

T = load_tasks(Path(__file__).resolve().parents[1] / "src" / "config" / "task.json")
OPEN, CLOSE, POUCH = T[0], T[1], T[3]


class DoneOnWork:
    """fake_server 의 '완료 방향' 성분만 본다 (test_loop.test_over_sockets 와 같은 방식)."""
    threshold, k = 0.5, 3

    def __init__(self, srv):
        self.srv = srv

    def make_detector(self):
        from completion.mlp import CompletionDetector
        return CompletionDetector(self.threshold, self.k)

    def predict(self, feat):
        s = self.srv
        if s.instruction is None:
            return 0.0
        d = s.done_dir
        base = s.task_vecs[s.tasks.index(s.instruction)] + s.episode_vec
        return float((feat - base) @ d / (d @ d) > 0.5)


def ask(addr, subtasks, out):
    c = PlanClient(addr, timeout=3.0)
    time.sleep(0.1)
    out.append(c.send("김지한", subtasks))
    c.close()


class TestPlanLink(unittest.TestCase):
    def test_decode(self):
        good = {"type": "plan", "id": 1, "person": "a", "subtasks": [OPEN]}
        self.assertEqual(decode_plan(json.dumps(good).encode()), good)
        for bad in (b"x", b"[]", json.dumps({**good, "id": "1"}).encode(), json.dumps({**good, "subtasks": [1]}).encode(),
                    json.dumps({**good, "type": "speak"}).encode()):
            self.assertIsNone(decode_plan(bad))

    def test_no_server(self):
        c = PlanClient("tcp://127.0.0.1:1", timeout=0.3)
        self.assertEqual(c.send("a", [OPEN]), (False, NO_SERVER))
        c.close()

    def test_timeout_when_server_never_answers(self):
        ctx = zmq.Context()
        s = ctx.socket(zmq.ROUTER)
        port = s.bind_to_random_port("tcp://127.0.0.1")
        c = PlanClient(f"tcp://127.0.0.1:{port}", timeout=0.3)
        time.sleep(0.1)
        self.assertEqual(c.send("a", [OPEN]), (False, TIMEOUT))
        c.close()
        ctx.destroy(linger=0)


class TestServe(unittest.TestCase):
    def setUp(self):
        self.srv = FakeServer(ports=(0, 0, 0), period=0.02, work=0.2)
        self.th = threading.Thread(target=self.srv.run)
        self.th.start()
        self.plans = PlanServer("tcp://127.0.0.1:0")
        self.addCleanup(self.stop)

    def stop(self):
        self.plans.close()
        self.srv.running = False
        self.th.join()

    def link(self):
        return Link(*self.srv.addrs)

    def test_runs_plan_and_rejects_while_busy(self):
        first, second = [], []
        t1 = threading.Thread(target=ask, args=(self.plans.addr, [OPEN, POUCH, CLOSE], first))
        t1.start()

        def late():  # 실행 중에 두 번째 요청
            time.sleep(0.4)
            ask(self.plans.addr, [OPEN], second)

        t2 = threading.Thread(target=late)
        t2.start()
        result = None
        for _ in range(20):
            result = serve_one(self.plans, self.link, DoneOnWork(self.srv), T, timeout=3.0)
            if result is not None:
                break
        t1.join()
        t2.join()
        self.assertEqual(result, "done")
        self.assertEqual(first, [(True, "")])
        self.assertEqual(second, [(False, BUSY)])
        time.sleep(0.2)
        self.assertEqual([m["text"] for m in self.srv.received], [OPEN, POUCH, CLOSE, "done"])
        self.assertEqual(self.srv.signals, [1, 0, 2])
        # 거절한 계획은 끝난 뒤에도 실행되지 않는다
        self.assertIsNone(serve_one(self.plans, self.link, DoneOnWork(self.srv), T, timeout=3.0, wait=0.3))

    def test_bad_plan_and_no_robot(self):
        for subtasks, make, want in (([OPEN, "Dance."], self.link, "bad_plan"), ([], self.link, "bad_plan"),
                                     ([OPEN], lambda: Link("tcp://127.0.0.1:1", "tcp://127.0.0.1:2", None, 0.3), NO_ROBOT)):
            got = []
            t = threading.Thread(target=ask, args=(self.plans.addr, subtasks, got))
            t.start()
            r = None
            for _ in range(20):
                r = serve_one(self.plans, make, DoneOnWork(self.srv), T, timeout=3.0)
                if r is not None:
                    break
            t.join()
            self.assertEqual(r, "rejected")
            self.assertFalse(got[0][0])
            self.assertTrue(got[0][1].startswith(want), got)
        self.assertEqual(self.srv.received, [])


class FakePlanner:
    def __init__(self, answer):
        self.answer, self.sent = answer, []

    def send(self, person, subtasks):
        self.sent.append((person, subtasks))
        return self.answer


class Script:
    def __init__(self, lines):
        self.lines, self.said = list(lines), []

    def listen(self, timeout):
        return self.lines.pop(0)

    def transcribe(self, audio):
        return audio

    def say(self, kind, text=""):
        self.said.append(text)
        return True

    def flush(self):
        pass


class TestVoiceSends(unittest.TestCase):
    def run_app(self, answer):
        p = Person("p1", "김영희", ["할머니"], ["약 파우치", "안약"])
        s, planner = Script(["누렁아", "할머니 약 챙겨줘"]), FakePlanner(answer)
        with tempfile.TemporaryDirectory() as d:
            app = VoiceApp(s, s, s, [p], [], Path(d) / "plan.json", planner)
            r = [app.step() for _ in range(2)][1]
        return r, s.said[-1], planner.sent

    def test_accepted(self):
        r, said, sent = self.run_app((True, ""))
        self.assertEqual(sent, [("김영희", [ITEMS["약 파우치"][2], ITEMS["안약"][2]])])
        self.assertTrue(r["sent"])
        self.assertIn("준비해 드리겠습니다", said)

    def test_refused(self):
        for reason in (BUSY, NO_ROBOT, NO_SERVER, TIMEOUT, "bad_plan: x"):
            r, said, _ = self.run_app((False, reason))
            self.assertFalse(r["sent"])
            self.assertEqual(said, REFUSED.get(reason, REFUSED[""]))


class TestReceiver(unittest.TestCase):
    def test_decode(self):
        self.assertEqual(decode_signal(b'{"signal": 2}'), 2)
        for bad in (b"x", b'{"signal": "2"}', b"[2]"):
            self.assertIsNone(decode_signal(bad))

    def test_load_command(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.json"
            p.write_text(json.dumps({"command": []}))
            with self.assertRaises(ValueError):
                load_command(p)
        default = load_command(Path(__file__).resolve().parents[1] / "src" / "config" / "follower2_rollout.json")
        self.assertIn("--robot.id=follower2", default)

    def test_runs_once_per_trigger(self):
        cmd = [sys.executable, "-c", "import time; time.sleep(0.5)"]
        r = SignalReceiver("tcp://127.0.0.1:0", cmd, {2})
        ctx = zmq.Context()
        push = ctx.socket(zmq.PUSH)
        push.connect(r.addr)
        try:
            for v in (0, 1, 2, 2):  # 0, 1 은 무시, 두 번째 2 는 실행 중이라 무시
                push.send_json({"signal": v})
            push.send(b"junk")
            for _ in range(5):
                r.step(0.1)
            self.assertEqual(r.runs, 1)
            self.assertTrue(r.running())
            time.sleep(0.7)
            self.assertFalse(r.running())
            push.send_json({"signal": 2})  # 끝난 뒤에는 다시 시작한다
            r.step(0.5)
            self.assertEqual(r.runs, 2)
        finally:
            r.close()
            ctx.destroy(linger=0)

    def test_from_loop_to_receiver(self):
        """B 의 Link 가 보낸 신호를 수신기가 받는다 (주소만 맞으면 된다)."""
        r = SignalReceiver("tcp://127.0.0.1:0", ["unused"], {2}, dry_run=True)
        srv = FakeServer(ports=(0, 0, 0))
        try:
            link = Link(srv.addrs[0], srv.addrs[1], r.addr)
            time.sleep(0.1)
            link.send_signal(2)
            r.step(1.0)
            link.close()
            self.assertEqual(r.runs, 1)
        finally:
            r.close()
            srv.ctx.destroy(linger=0)


if __name__ == "__main__":
    unittest.main()
