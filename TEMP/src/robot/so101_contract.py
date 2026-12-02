"""SO-101 GR00T N1.6 robot<->server contract — numpy, msgpack, pyzmq, opencv only (no gr00t on the robot).

Imported by the robot client (Windows laptop) and the smoke test (any PC).
Ported from the Stretch deploy v2 `gr00t_contract.py` (2026-08-03):
  - Gr00tZmqClient: REQ socket, send/recv timeout, socket recreated on timeout (REQ pairing).
  - build_observation: video (1,1,480,480,3) uint8, state per key (1,1,1) float32,
    language {key: [[task]]}. Frames are letterboxed HERE exactly like the training conversion
    (640x480 -> 480x360 lanczos -> 60 px black top/bottom -> 480x480); the server processor
    does no letterbox for this checkpoint, so sending 640x480 would distort the image.
  - validate_chunk: NaN/Inf, shape (16,) per key, joint bounds (training min/max +- 10 deg)
    -> the whole chunk is discarded on any violation.
Actions returned by the server are ABSOLUTE joint targets (deg; gripper 0..100): the server
processor already undoes mu-law and RELATIVE->absolute. Never add the state again.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import msgpack
import numpy as np
import zmq

CONSTANTS = json.loads((Path(__file__).resolve().parent / "so101_constants.json").read_text(encoding="utf-8"))

TASK = CONSTANTS["task"]                      # default prompt; must match meta/tasks.jsonl character for character
TASKS = CONSTANTS.get("tasks", {})            # [11-29] dataset folder -> list of training prompts (multi-task checkpoint)
LANGUAGE_KEY = CONSTANTS["language_key"]
STATE_KEYS = CONSTANTS["state_keys"]          # 6 x 1-dim keys, training concat order
ACTION_KEYS = CONSTANTS["action_keys"]        # robot joints only (6) - what is sent to the motors
# [11-29] extra action dims the model predicts but the robot never receives (completion signal "progress")
AUX_KEYS = CONSTANTS.get("aux_action_keys", [])
SERVER_ACTION_KEYS = ACTION_KEYS + AUX_KEYS  # what the served checkpoint returns
PROGRESS = CONSTANTS.get("progress", {})      # {"key", "done_threshold", "done_consecutive", "valid_range"}
VIDEO_KEYS = CONSTANTS["video_keys"]          # ["top", "wrist", "left"] (3-camera checkpoint), training order
IMAGE_SIZE = CONSTANTS["image_size"]          # 480
FPS = CONSTANTS["fps"]                        # 20 Hz (training resample rate)
HORIZON = CONSTANTS["action_horizon"]         # 16
ACTION_BOUNDS = {k: tuple(v) for k, v in CONSTANTS["action_bounds_deg"].items()}
START_POSE = CONSTANTS["start_pose_deg"]
MAX_RELATIVE_TARGET = CONSTANTS["max_relative_target_deg"]   # per joint, from teleop |action - state| q99.9
FIRST_STEP_MAX_DEV = CONSTANTS["first_step_max_dev_deg"]     # joints only


# ------------------------------------------------------------------ msgpack (same wire format as gr00t)
def _encode_ndarray(obj):
    if isinstance(obj, np.ndarray):
        buf = io.BytesIO()
        np.save(buf, obj, allow_pickle=False)
        return {"__ndarray_class__": True, "as_npy": buf.getvalue()}
    return obj


def _decode_ndarray(obj):
    if isinstance(obj, dict) and "__ndarray_class__" in obj:
        return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
    if isinstance(obj, dict) and "__ModalityConfig_class__" in obj:
        return obj["as_json"]  # plain dict: gr00t is not installed on the robot side
    return obj


class Gr00tZmqClient:
    """Minimal msgpack/ZMQ client. On timeout the REQ socket is recreated, then the error is raised."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5555, timeout_ms: int = 15000):
        self.host, self.port, self.timeout_ms = host, port, timeout_ms
        self.context = zmq.Context()
        self._init_socket()

    def _init_socket(self):
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.connect(f"tcp://{self.host}:{self.port}")

    def _call(self, endpoint: str, data: dict | None = None):
        request = {"endpoint": endpoint}
        if data is not None:
            request["data"] = data
        try:
            self.socket.send(msgpack.packb(request, default=_encode_ndarray))
            message = self.socket.recv()
        except zmq.error.Again:
            self.socket.close(0)
            self._init_socket()
            raise TimeoutError(f"GR00T server timeout ({endpoint}) - socket recreated")
        response = msgpack.unpackb(message, object_hook=_decode_ndarray, raw=False)
        if isinstance(response, dict) and "error" in response:
            raise RuntimeError(f"GR00T server error: {response['error']}")
        return response

    def ping(self) -> bool:
        try:
            self._call("ping")
            return True
        except (TimeoutError, zmq.error.ZMQError):
            return False

    def reset(self):
        return self._call("reset", {"options": None})

    def get_action(self, observation: dict, jpeg: bool = False):
        """jpeg=True sends JPEG-compressed frames to the `get_action_jpeg` endpoint (slow links)."""
        if jpeg:
            observation = dict(observation)
            observation["video"] = {k: encode_jpeg(v[0, 0]) for k, v in observation["video"].items()}
            action, info = self._call("get_action_jpeg", {"observation": observation, "options": None})
        else:
            action, info = self._call("get_action", {"observation": observation, "options": None})
        return action, info

    def get_modality_config(self):
        return self._call("get_modality_config")

    def get_server_info(self):
        return self._call("get_server_info")

    def close(self):
        self.socket.close(0)
        self.context.term()


# ------------------------------------------------------------------ images
def letterbox(rgb: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Same transform as convert_v3_to_groot.py: fit the long side to `size` (lanczos), pad black, centred."""
    h, w = rgb.shape[:2]
    if (h, w) == (size, size):
        return rgb
    if w >= h:
        nw, nh = size, int(round(h * size / w / 2)) * 2
    else:
        nh, nw = size, int(round(w * size / h / 2)) * 2
    small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    out = np.zeros((size, size, 3), np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = small
    return out


def encode_jpeg(rgb: np.ndarray, quality: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok, "jpeg encode failed"
    return buf.tobytes()


def decode_jpeg(data: bytes) -> np.ndarray:
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------ observation / action
def resolve_task(name: str | None) -> str:
    """None -> default TASK; a dataset folder name -> its (single) prompt; "folder:i" -> i-th prompt; else the string itself."""
    if not name:
        return TASK
    folder, _, idx = name.partition(":")
    if folder in TASKS:
        return TASKS[folder][int(idx) if idx else 0]
    return name


def build_observation(joints_deg: dict, top_rgb: np.ndarray, wrist_rgb: np.ndarray,
                      left_rgb: np.ndarray | None = None, task: str = TASK) -> dict:
    """joints_deg: {key: value} in lerobot units (deg, gripper 0..100). Images: RGB, any size (letterboxed here).

    [11-29] one frame per VIDEO_KEYS entry; a camera the checkpoint needs but was not given raises ValueError.
    """
    frames = {"top": top_rgb, "wrist": wrist_rgb, "left": left_rgb}
    missing = [k for k in VIDEO_KEYS if frames.get(k) is None]
    if missing:
        raise ValueError(f"checkpoint needs cameras {VIDEO_KEYS}; no frame for {missing}")
    return {
        "video": {k: letterbox(frames[k])[None, None].astype(np.uint8) for k in VIDEO_KEYS},
        "state": {k: np.array([[[joints_deg[k]]]], np.float32) for k in STATE_KEYS},
        "language": {LANGUAGE_KEY: [[task]]},
    }


def parse_chunk(action: dict) -> np.ndarray:
    """Server action dict -> (H, 6) float64 in ACTION_KEYS order. Raises KeyError on a missing key."""
    return np.stack([np.asarray(action[k], np.float64).reshape(-1) for k in ACTION_KEYS], axis=1)


def validate_chunk(chunk: np.ndarray, state: dict | None = None) -> str | None:
    """Return a reason string if the chunk must be discarded, else None.

    state (current joints, deg): chunk[0] must stay near it on the RELATIVE joints; a big first-step
    jump means a wrong state/normalization, not a fast demonstration.
    """
    if chunk.ndim != 2 or chunk.shape != (HORIZON, len(ACTION_KEYS)):
        return f"shape {chunk.shape} != ({HORIZON}, {len(ACTION_KEYS)})"
    if not np.all(np.isfinite(chunk)):
        return "NaN/Inf in action"
    for j, k in enumerate(ACTION_KEYS):
        lo, hi = ACTION_BOUNDS[k]
        if chunk[:, j].min() < lo or chunk[:, j].max() > hi:
            return f"{k} out of bounds [{chunk[:, j].min():.1f}, {chunk[:, j].max():.1f}] vs [{lo}, {hi}]"
    if state is not None:
        for j, k in enumerate(ACTION_KEYS):
            if k in FIRST_STEP_MAX_DEV and abs(chunk[0, j] - state[k]) > FIRST_STEP_MAX_DEV[k]:
                return f"{k} first step jumps {chunk[0, j] - state[k]:+.1f} deg from the current state (> {FIRST_STEP_MAX_DEV[k]})"
    return None




# ------------------------------------------------------------------ completion signal (action-only "progress" dim)
def parse_progress(action: dict) -> np.ndarray | None:
    """Server action dict -> (H,) predicted progress, or None if this checkpoint has no progress key.

    Training target: 0.0, 0.1, ..., 0.9 staircase from the episode start, 1.0 for the last 7 % of the episode.
    It is a model OUTPUT only (never part of the state input, never sent to the robot).
    """
    key = PROGRESS.get("key")
    if not key or key not in action:
        return None
    return np.asarray(action[key], np.float64).reshape(-1)


def validate_progress(p: np.ndarray | None) -> str | None:
    if p is None:
        return None
    lo, hi = PROGRESS.get("valid_range", [-0.3, 1.3])
    if p.shape != (HORIZON,) or not np.all(np.isfinite(p)):
        return f"progress shape/NaN {p.shape}"
    if p.min() < lo or p.max() > hi:
        return f"progress out of range [{p.min():.2f}, {p.max():.2f}] vs [{lo}, {hi}]"
    return None


class ProgressGate:
    """Declares the task done when the predicted progress stays >= threshold for `consecutive` chunks.

    value used per chunk = progress at the last executed step of that chunk (clipped to [0, 1]).
    """

    def __init__(self, threshold: float | None = None, consecutive: int | None = None):
        self.threshold = float(PROGRESS.get("done_threshold", 0.93) if threshold is None else threshold)
        self.consecutive = int(PROGRESS.get("done_consecutive", 3) if consecutive is None else consecutive)
        self.reset()

    def reset(self):
        self.value, self.count, self.done, self.history = 0.0, 0, False, []

    def update(self, p: np.ndarray | None, n_exec: int) -> bool:
        if p is None:
            return False
        v = float(p[min(n_exec, len(p)) - 1])
        if not np.isfinite(v):  # [11-29 user] a bad progress value never discards the chunk; it is just not counted
            return False
        self.value = float(np.clip(v, 0.0, 1.0))
        self.history.append(self.value)
        self.count = self.count + 1 if self.value >= self.threshold else 0
        self.done = self.count >= self.consecutive
        return self.done


def modality_keys(mc: dict, modality: str):
    v = mc.get(modality)
    if v is None:
        return None
    return list(v.get("modality_keys", []) if isinstance(v, dict) else getattr(v, "modality_keys", []))


def check_contract(mc: dict) -> None:
    """Raise if the served model's modality contract differs from this client's."""
    for mod, want in (("state", STATE_KEYS), ("action", SERVER_ACTION_KEYS), ("video", VIDEO_KEYS), ("language", [LANGUAGE_KEY])):
        got = modality_keys(mc, mod)
        if got != want:
            raise RuntimeError(f"{mod} contract mismatch: server={got} expected={want}")
