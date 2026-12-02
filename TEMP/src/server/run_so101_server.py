"""GR00T N1.6 inference server for the SO-101 teleop_1015 policies (mu3 / q99).

Ported from the Stretch deploy v2 run_gr00t_server.py (2026-08-03). Differences:
  - The SO-101 checkpoints store use_percentiles=True / mu_scale / letterbox settings in
    processor_config.json (launch_finetune_so101.py), so the server VERIFIES instead of forcing:
    a mismatch means a training-config accident and the server refuses to start.
  - --expect mu3|q99 blocks serving the wrong variant (mulaw_keys = 5 joints vs []).
  - Extra endpoints: get_action_jpeg (JPEG frames for slow links), get_server_info.
  - kill endpoint only when --api-token is given; host defaults to 127.0.0.1
    (reach it through `ssh -L 5555:127.0.0.1:5555`, do not expose the port).

Run (Isaac-GR00T n1.6 venv, mu-law port applied):
  python run_so101_server.py --model-path <ckpt_dir> --expect mu3 [--port 5555]
"""
from dataclasses import dataclass
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gr00t.model  # noqa: F401,E402  (register model/processor classes)
from gr00t.data.embodiment_tags import EmbodimentTag  # noqa: E402
from gr00t.data.types import ActionRepresentation  # noqa: E402
from gr00t.policy.gr00t_policy import Gr00tPolicy  # noqa: E402
from gr00t.policy.server_client import PolicyServer  # noqa: E402
import tyro  # noqa: E402

from so101_contract import ACTION_KEYS, AUX_KEYS, IMAGE_SIZE, SERVER_ACTION_KEYS, STATE_KEYS, VIDEO_KEYS, decode_jpeg  # noqa: E402

MULAW_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def verify_processor(policy: Gr00tPolicy, expect: str) -> dict:
    """Check the loaded processor against the SO-101 training recipe. Raises on any mismatch."""
    proc = policy.processor
    sa = proc.state_action_processor
    mc = policy.modality_configs
    act = mc["action"]
    reps = [c.rep for c in act.action_configs]
    want_reps = [ActionRepresentation.RELATIVE] * 5 + [ActionRepresentation.ABSOLUTE] * (1 + len(AUX_KEYS))  # gripper + aux (progress)
    mulaw = list(getattr(act, "mulaw_keys", None) or [])
    info = {
        "use_percentiles": sa.use_percentiles,
        "mu_scale": getattr(sa, "mu_scale", None),
        "mulaw_keys": mulaw,
        "action_reps": [r.value if hasattr(r, "value") else str(r) for r in reps],
        "image_target_size": proc.image_target_size,
        "letter_box_transform": getattr(proc, "letter_box_transform", None),
        "state_keys": mc["state"].modality_keys,
        "action_keys": act.modality_keys,
        "video_keys": mc["video"].modality_keys,
        "action_horizon": len(act.delta_indices),
    }
    problems = []
    if sa.use_percentiles is not True:
        problems.append("use_percentiles is not True (normalization would be min/max, not q01/q99)")
    if mc["state"].modality_keys != STATE_KEYS or act.modality_keys != SERVER_ACTION_KEYS:
        problems.append(f"state/action keys {mc['state'].modality_keys} / {act.modality_keys} != {STATE_KEYS} / {SERVER_ACTION_KEYS}")
    if mc["video"].modality_keys != VIDEO_KEYS:
        problems.append(f"video keys {mc['video'].modality_keys} != {VIDEO_KEYS}")
    if reps != want_reps:
        problems.append(f"action reps {info['action_reps']} != RELATIVE x5 + ABSOLUTE")
    if list(proc.image_target_size or []) != [IMAGE_SIZE, IMAGE_SIZE]:
        problems.append(f"image_target_size {proc.image_target_size} != [{IMAGE_SIZE}, {IMAGE_SIZE}]")
    if expect == "mu3":
        if mulaw != MULAW_JOINTS or info["mu_scale"] != 3.0:
            problems.append(f"--expect mu3 but mulaw_keys={mulaw} mu_scale={info['mu_scale']}")
    elif expect == "q99":
        if mulaw:
            problems.append(f"--expect q99 but mulaw_keys={mulaw}")
    elif expect != "any":
        problems.append(f"unknown --expect {expect!r} (mu3 | q99 | any)")
    for k, v in info.items():
        print(f"[verify] {k:22s}: {v}")
    if problems:
        raise RuntimeError("[verify] processor does not match the SO-101 recipe:\n  - " + "\n  - ".join(problems))
    print("[verify] OK")
    return info


class SO101PolicyServer(PolicyServer):
    def __init__(self, policy, host, port, api_token, model_path, verify_info):
        super().__init__(policy, host=host, port=port, api_token=api_token)
        if api_token is None:
            self._endpoints.pop("kill", None)  # no unauthenticated remote shutdown
        self._info = {"model_path": model_path, "started": time.strftime("%F %T"), **verify_info}
        self.register_endpoint("get_action_jpeg", self._get_action_jpeg)
        self.register_endpoint("get_server_info", lambda: self._info, requires_input=False)

    def _get_action_jpeg(self, observation, options=None):
        obs = dict(observation)
        obs["video"] = {k: decode_jpeg(v)[None, None] for k, v in observation["video"].items()}
        return self.policy.get_action(obs, options)


@dataclass
class ServerConfig:
    model_path: str = ""
    expect: str = "mu3"
    """mu3 | q99 | any: refuse to serve a checkpoint of the other variant."""
    embodiment_tag: EmbodimentTag = EmbodimentTag.NEW_EMBODIMENT
    device: str = "cuda"
    host: str = "127.0.0.1"
    port: int = 5555
    strict: bool = True
    force_percentiles: bool = True
    """[11-29] Inha launcher checkpoints store use_percentiles=False although training used q01/q99
    (launch_finetune_teleop.py patches it at runtime): set it and recompute the anchors after loading."""
    api_token: str | None = None


def main(cfg: ServerConfig):
    if not cfg.model_path or not os.path.isdir(cfg.model_path):
        raise FileNotFoundError(f"--model-path is not a directory: {cfg.model_path!r}")
    print(f"[server] loading {cfg.model_path} on {cfg.device} (embodiment {cfg.embodiment_tag.value})")
    policy = Gr00tPolicy(embodiment_tag=cfg.embodiment_tag, model_path=cfg.model_path,
                         device=cfg.device, strict=cfg.strict)
    sa = policy.processor.state_action_processor
    if cfg.force_percentiles and sa.use_percentiles is not True:
        sa.use_percentiles = True
        sa._compute_normalization_parameters()
        print("[server] use_percentiles forced True and normalization anchors recomputed (training recipe: q01/q99)")
    info = verify_processor(policy, cfg.expect)
    server = SO101PolicyServer(policy, cfg.host, cfg.port, cfg.api_token, cfg.model_path, info)
    try:
        server.run()
    except KeyboardInterrupt:
        print("\n[server] shutting down.")


if __name__ == "__main__":
    main(tyro.cli(ServerConfig))
