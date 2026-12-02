import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from client.client import PlanError, SubtaskLoop, load_plan, load_tasks
from client.fake_server import FakeServer
from client.link import Link, LinkError, pack_feature, unpack_feature
from completion.mlp import CompletionDetector

T = load_tasks(Path(__file__).resolve().parents[1] / "src" / "config" / "task.json")
OPEN, CLOSE, POUCH, TABLET = T[0], T[1], T[3], T[7]


class StubPredictor:
    """feat[0] 을 그대로 확률로 쓴다."""
    threshold, k = 0.5, 3

    def make_detector(self):
        return CompletionDetector(self.threshold, self.k)

    def predict(self, feat):
        if feat.size != 4 or not np.isfinite(feat).all():
            raise ValueError("bad feat")
        return float(feat[0])


class StubLink:
    """미리 정한 메시지를 하나씩 준다. 다 쓰면 시간이 흐른다."""

    def __init__(self, messages):
        self.messages, self.sent, self.signals, self.now = list(messages), [], [], 0.0

    def send_robot(self, kind, text):
        self.sent.append((kind, text))

    def send_signal(self, v):
        self.signals.append(v)
        return True

    def recv_feature(self, timeout):
        self.now += 0.1
        if not self.messages:
            return None
        m = self.messages.pop(0)
        if isinstance(m, BaseException):
            raise m
        return m


def feats(instr, probs, start):
    return [pack_feature(start + i, instr, [p, 0, 0, 0]) for i, p in enumerate(probs)]


def run(messages, plan):
    link = StubLink(messages)
    return SubtaskLoop(link, StubPredictor(), plan, 5.0, clock=lambda: link.now).run(), link


class TestLoop(unittest.TestCase):
    def test_sequence(self):
        r, l = run(feats(OPEN, [.1, .9, .9, .9], 1) + feats(POUCH, [.9, .9, .9], 10), [OPEN, POUCH])
        self.assertEqual(r, "done")
        self.assertEqual(l.sent, [("instruction", OPEN), ("instruction", POUCH), ("stop", "done")])

    def test_stale_instruction_ignored(self):
        r, l = run(feats(OPEN, [.9] * 3, 1) + feats(OPEN, [.9] * 5, 10) + feats(CLOSE, [.9] * 2, 20), [OPEN, CLOSE])
        self.assertEqual((r, l.sent[-1]), ("timeout", ("stop", "timeout")))

    def test_need_consecutive(self):
        self.assertEqual(run(feats(OPEN, [.9, .9, .1, .9, .9, .1], 1), [OPEN])[0], "timeout")

    def test_duplicate_id_and_bad_messages(self):
        one = feats(OPEN, [.9], 1)
        self.assertEqual(run(one * 5, [OPEN])[0], "timeout")
        bad = [b"junk", pack_feature(5, OPEN, [np.nan, 0, 0, 0]), pack_feature(6, OPEN, [1, 2])]
        self.assertEqual(run(feats(OPEN, [.9, .9], 1) + bad + feats(OPEN, [.9, .9], 10), [OPEN])[0], "timeout")

    def test_same_subtask_twice(self):
        self.assertEqual(run(feats(OPEN, [.9] * 10, 1), [OPEN, OPEN])[0], "timeout")
        self.assertEqual(run(feats(OPEN, [.9] * 3 + [.9, .1, .9, .9, .9], 1), [OPEN, OPEN])[0], "done")

    def test_stop_on_error(self):
        link = StubLink([KeyboardInterrupt()])
        with self.assertRaises(KeyboardInterrupt):
            SubtaskLoop(link, StubPredictor(), [OPEN], 5.0).run()
        self.assertEqual(link.sent[-1], ("stop", "error"))

    def test_signals(self):
        self.assertEqual(run([], [OPEN])[1].signals, [0, 1])
        self.assertEqual(run([], [POUCH])[1].signals, [1])
        r, l = run(feats(POUCH, [.9] * 3, 1) + feats(TABLET, [.9] * 3, 10), [POUCH, TABLET])
        self.assertEqual((r, l.signals), ("done", [0, 1, 2]))  # 2 는 전부 완료일 때만

    def test_load_plan(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "p.json"
            p.write_text(json.dumps([OPEN, "Dance."]))
            with self.assertRaises(PlanError):
                load_plan(p, T)


class TestZmq(unittest.TestCase):
    def test_wire(self):
        f = np.random.default_rng(0).normal(size=2048).astype(np.float32)
        i, s, g = unpack_feature(pack_feature(3, OPEN, f[None]))
        self.assertEqual((i, s), (3, OPEN))
        np.testing.assert_array_equal(f, g)
        with self.assertRaises(ValueError):
            unpack_feature(b"\x00\x01")

    def test_no_robot(self):
        with self.assertRaises(LinkError):
            Link("tcp://127.0.0.1:1", "tcp://127.0.0.1:2", None, connect_timeout=0.3)

    def test_latest_only(self):
        srv = FakeServer(ports=(0, 0, 0))
        link = Link(*srv.addrs)
        time.sleep(0.2)
        for i in range(50):
            srv.pub.send(pack_feature(i, OPEN, [0]))
        time.sleep(0.2)
        self.assertEqual(unpack_feature(link.recv_feature(1))[0], 49)
        self.assertIsNone(link.recv_feature(0.1))
        link.close()
        srv.ctx.destroy(linger=0)

    def test_over_sockets(self):
        class P(StubPredictor):
            def __init__(self, srv):
                self.srv = srv

            def predict(self, feat):  # 완료 방향 성분이 있는지만 본다
                d = self.srv.done_dir
                base = self.srv.task_vecs[self.srv.tasks.index(self.srv.instruction)] + self.srv.episode_vec
                return float((feat - base) @ d / (d @ d) > 0.5)

        for never, want in ((False, "done"), (True, "timeout")):
            srv = FakeServer(ports=(0, 0, 0), period=0.02, work=0.2, never_done=never)
            th = threading.Thread(target=srv.run)
            th.start()
            link = Link(*srv.addrs)
            r = SubtaskLoop(link, P(srv), [OPEN, POUCH, CLOSE], 1.0).run()
            link.close()
            time.sleep(0.2)
            srv.running = False
            th.join()
            self.assertEqual(r, want)
            texts = [m["text"] for m in srv.received]
            self.assertEqual(texts, [OPEN, POUCH, CLOSE, "done"] if not never else [OPEN, "timeout"])
            self.assertEqual(srv.signals, [1, 0, 2] if not never else [1])


if __name__ == "__main__":
    unittest.main()
