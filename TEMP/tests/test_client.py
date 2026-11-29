"""API 대신 가짜 서버를 붙여, SDK 가 실제로 보내는 요청과 응답 처리를 확인한다 (요금 없음)."""

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from client.client import MODEL, PlanError, RobotTaskClient, check_plan, load_tasks

TASKS = load_tasks(Path(__file__).resolve().parents[1] / "src" / "config" / "task.json")
OPEN, CLOSE, POUCH = TASKS[0], TASKS[1], TASKS[3]


class Fake(BaseHTTPRequestHandler):
    reply, stop, status, seen = "", "end_turn", 200, None

    def do_POST(self):
        Fake.seen = json.loads(self.rfile.read(int(self.headers["content-length"])))
        body = {"id": "m", "type": "message", "role": "assistant", "model": MODEL, "stop_sequence": None,
                "stop_reason": Fake.stop, "usage": {"input_tokens": 1, "output_tokens": 1},
                "content": [{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "text", "text": Fake.reply}]}
        if Fake.status != 200:
            body = {"type": "error", "error": {"type": "x", "message": "fake"}}
        data = json.dumps(body).encode()
        self.send_response(Fake.status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


class TestClient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def client(self, subtasks=(), unsupported=(), raw=None, stop="end_turn", status=200):
        Fake.reply = raw if raw is not None else json.dumps({"subtasks": list(subtasks), "unsupported": list(unsupported)})
        Fake.stop, Fake.status = stop, status
        return RobotTaskClient(api=anthropic.Anthropic(
            api_key="test", base_url=f"http://127.0.0.1:{self.server.server_port}", max_retries=0))

    def test_plan_and_request(self):
        c = self.client([OPEN, POUCH, CLOSE])
        self.assertEqual(c.plan("서랍 열고 파우치 놓고 닫아"), [OPEN, POUCH, CLOSE])
        self.assertEqual(c.subtasks, [OPEN, POUCH, CLOSE])
        self.assertEqual(Fake.seen["model"], "claude-haiku-5-5")
        schema = Fake.seen["output_config"]["format"]["schema"]
        self.assertEqual(schema["properties"]["subtasks"]["items"]["enum"], TASKS)
        self.assertTrue(all(t in Fake.seen["system"] for t in TASKS))
        self.assertEqual(Fake.seen["messages"][0]["content"], "서랍 열고 파우치 놓고 닫아")

    def test_unknown_subtask(self):
        with self.assertRaisesRegex(PlanError, "없는 Subtask"):
            self.client([OPEN, "Dance."]).plan("x")

    def test_unsupported_stops_unless_allowed(self):
        with self.assertRaisesRegex(PlanError, "춤춰"):
            self.client([OPEN], ["춤춰"]).plan("x")
        self.assertEqual(self.client([OPEN], ["춤춰"]).plan("x", allow_partial=True), [OPEN])

    def test_failure_clears_old_plan(self):
        c = self.client([OPEN])
        c.plan("x")
        Fake.reply = "not json"
        with self.assertRaises(PlanError):
            c.plan("y")
        self.assertEqual(c.subtasks, [])

    def test_bad_responses(self):
        for kw in ({"subtasks": []}, {"raw": "[]"}, {"raw": '{"subtasks": [1], "unsupported": []}'},
                   {"subtasks": [OPEN], "stop": "refusal"}, {"subtasks": [OPEN], "stop": "max_tokens"},
                   {"status": 401}, {"status": 403}, {"status": 404}, {"status": 429}, {"status": 500}):
            with self.subTest(kw), self.assertRaises(PlanError):
                self.client(**kw).plan("x")

    def test_empty_prompt_and_length(self):
        with self.assertRaises(PlanError):
            self.client([OPEN]).plan("  ")
        with self.assertRaises(PlanError):
            check_plan({"subtasks": [OPEN] * 31, "unsupported": []}, TASKS)
        self.assertEqual(len(check_plan({"subtasks": [OPEN, CLOSE, OPEN], "unsupported": []}, TASKS)), 3)


if __name__ == "__main__":
    unittest.main()
