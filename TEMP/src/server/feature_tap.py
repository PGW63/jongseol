"""A-4: GR00T backbone 피처를 get_action 마다 풀링해서 ZMQ PUB 로 내보낸다 (서버 쪽, 새 파일 / 기존 코드 무수정).

    from feature_tap import BackboneTap, FeaturePublishingPolicy, FeaturePublisher, FeatureLogger
    tap = BackboneTap(policy.model.backbone)
    policy = FeaturePublishingPolicy(policy, tap, FeaturePublisher("0.0.0.0", 6001), FeatureLogger(dir) or None)

어떤 텐서인가 (Isaac-GR00T-so101 코드를 읽고 확인한 것)
    Gr00tPolicy._get_action -> Gr00tN1d6.get_action (gr00t/model/gr00t_n1d6/gr00t_n1d6.py)
        backbone_outputs = self.backbone(backbone_inputs)          # <- 여기 1번만 불린다
        self.action_head.get_action(backbone_outputs, ...)
            _encode_features -> process_backbone_output:
                backbone_output["backbone_features"] = self.vlln(...)   # 같은 BatchFeature 의 키를 LayerNorm 결과로 '덮어쓴다'
            get_action_with_features: denoising 4 회 반복은 vl_embeds(이미 계산된 텐서)를 다시 쓸 뿐 backbone 을 다시 부르지 않는다.
    hook 위치: policy.model.backbone (gr00t.model.modules.eagle_backbone.EagleBackbone) 의 forward hook.
    출력 키: "backbone_features" [B, 토큰, 2048] (bf16, LLM select_layer 16 의 hidden state),
             "backbone_attention_mask" [B, 토큰] bool  (= input_ids 의 attention_mask == 1, True = 진짜 토큰, 패딩은 왼쪽)
    hook 은 vlln 이 키를 덮어쓰기 '전에' 텐서 참조를 잡아 두므로 vlln 이전 값이다 (vlln 은 in-place 가 아니라 원래 텐서는 그대로).

지켜야 할 것
    - 액션 결과/계산은 건드리지 않는다: hook 은 참조만 저장, 풀링·전송은 액션 계산이 끝난 뒤.
    - 풀링·CPU 복사·전송은 작업 스레드 1개에서 (get_action 응답 지연을 늘리지 않게). 큐에는 추론 1회분 참조만.
    - 피처 쪽 예외는 전부 잡아 로그만 (처음 1번 + log_every 번마다). get_action 은 원래대로 성공/실패한다.
    - PUB 은 NOBLOCK + SNDHWM 2: 받는 쪽이 없거나 느려도 막히지 않고 버린다.
    - 배치가 1이 아니면 보내지 않고 경고 1번.
"""
from __future__ import annotations

import os
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
import torch
import zmq

FEAT_DIM = 2048  # Gr00tN1d6 config.backbone_embedding_dim (Eagle-Block2A-2B-v2, select_layer 16)


# ---------------------------------------------------------------- TEMP/src/completion/mlp.py 의 pool_features 와 동일
def pool_features(features: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """backbone_features [B, 토큰, D], backbone_attention_mask [B, 토큰] (True = 진짜 토큰) -> [B, D]."""
    if features.ndim != 3 or attention_mask.shape != features.shape[:2]:
        raise ValueError(f"features {tuple(features.shape)} 와 mask {tuple(attention_mask.shape)} 의 모양이 맞지 않습니다.")
    mask = attention_mask.bool().unsqueeze(-1)
    count = mask.sum(dim=1)
    if (count == 0).any():
        raise ValueError("유효한 토큰이 하나도 없는 샘플이 있습니다.")
    return features.float().masked_fill(~mask, 0.0).sum(dim=1) / count


# ---------------------------------------------------------------- TEMP/src/client/link.py 의 pack_feature 와 동일
def pack_feature(msg_id: int, instruction: str, feat: np.ndarray) -> bytes:
    return msgpack.packb({"id": int(msg_id), "instruction": instruction,
                         "feat": np.asarray(feat, "<f4").reshape(-1).tobytes()})


# 위와 같고 "progress" 키(이번 get_action 의 진행률, float)만 더한다. 기존 unpack_feature 는 이 키를 무시한다.
def pack_feature_progress(msg_id: int, instruction: str, feat: np.ndarray, progress: float | None) -> bytes:
    m = {"id": int(msg_id), "instruction": instruction, "feat": np.asarray(feat, "<f4").reshape(-1).tobytes()}
    if progress is not None:
        m["progress"] = float(progress)
    return msgpack.packb(m)


class RateLimitedLog:
    """같은 종류의 메시지는 처음 1번 + every 번마다만 찍는다."""

    def __init__(self, every: int = 100):
        self.every, self.counts = every, {}

    def __call__(self, key: str, text: str) -> None:
        n = self.counts.get(key, 0) + 1
        self.counts[key] = n
        if n == 1 or n % self.every == 0:
            print(f"[feature] {text}" + (f"  (x{n})" if n > 1 else ""), flush=True)


class BackboneTap:
    """backbone forward hook. 추론 1회분의 (features, mask) 참조만 들고 있다가 pop() 으로 넘기고 비운다."""

    def __init__(self, backbone: torch.nn.Module):
        self.captured: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.hook_errors = 0
        self.handle = backbone.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        try:  # hook 안의 예외가 forward 를 깨면 안 된다
            self.captured.append((output["backbone_features"], output["backbone_attention_mask"]))
        except Exception:
            self.hook_errors += 1
        return None  # 출력은 바꾸지 않는다

    def clear(self) -> None:
        self.captured = []

    def pop(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        out, self.captured = self.captured, []
        return out

    def remove(self) -> None:
        self.handle.remove()


def extract_instruction(observation: dict) -> tuple[str, int]:
    """observation["language"] = {key: [[text]] (B x T)} -> (text 원문, B). GR00T 전처리(formalize_language) 이전 문자열."""
    lang = observation["language"]
    if len(lang) != 1:
        raise ValueError(f"language 키가 1개가 아닙니다: {list(lang)}")
    batch = next(iter(lang.values()))
    first = batch[0]
    text = first[0] if isinstance(first, (list, tuple)) else first
    if not isinstance(text, str):
        raise ValueError(f"지시문이 문자열이 아닙니다: {type(text)}")
    return text, len(batch)


class FeaturePublisher:
    """PUB bind. 메시지 1개 = 프레임 1개 (topic 프레임 없음 -> B 의 CONFLATE 와 맞다)."""

    def __init__(self, bind: str, port: int, hwm: int = 2):
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.PUB)
        self.sock.setsockopt(zmq.SNDHWM, hwm)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.addr = f"tcp://{bind}:{port}"
        self.sock.bind(self.addr)
        # 서버를 재시작해도 B 가 보는 id 가 줄지 않게: 시작 시각(ms)부터
        self.next_id = int(time.time() * 1000)
        self.dropped = 0
        print(f"[feature] PUB {self.addr}  첫 id {self.next_id}", flush=True)

    def send(self, instruction: str, feat: np.ndarray, progress: float | None = None) -> int:
        msg_id = self.next_id
        self.next_id += 1
        try:
            self.sock.send(pack_feature_progress(msg_id, instruction, feat, progress), zmq.NOBLOCK)
        except zmq.Again:
            self.dropped += 1
        return msg_id

    def close(self) -> None:
        self.ctx.destroy(linger=0)


def _slug(text: str, n: int = 40) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:n] or "x"


class FeatureLogger:
    """보낸 피처를 에피소드별 .npz 로 저장 (MLP 재학습용, TEMP feature_data.py 형식).

    지시문이 바뀌거나 gap 초 이상 피처가 없으면 (stop 후 같은 지시문 재시작 등) 새 파일.
    flush_every 개마다 같은 파일을 덮어써서 프로세스가 죽어도 대부분 남는다. success 는 False — 사람이 나중에 고친다.
    """

    def __init__(self, root: str | Path, gap: float = 3.0, flush_every: int = 20):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.gap, self.flush_every = gap, flush_every
        self.seq = 0
        self._reset()

    def _reset(self):
        self.instruction, self.path, self.feats, self.ts, self.t0, self.t_last = None, None, [], [], 0.0, 0.0

    def add(self, instruction: str, feat: np.ndarray, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        if self.instruction is not None and (instruction != self.instruction or now - self.t_last > self.gap):
            self.flush()
            self._reset()
        if self.instruction is None:
            self.seq += 1
            self.instruction, self.t0 = instruction, now
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self.path = self.root / f"{stamp}_{self.seq:04d}_{_slug(instruction)}.npz"
        t = now - self.t0
        if self.ts and t <= self.ts[-1]:
            t = self.ts[-1] + 1e-6  # 엄격히 증가
        self.feats.append(np.asarray(feat, np.float32).reshape(-1))
        self.ts.append(t)
        self.t_last = now
        if len(self.feats) % self.flush_every == 0:
            self.flush()

    def flush(self) -> None:
        if not self.feats or self.path is None:
            return
        tmp = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez(tmp, feat=np.stack(self.feats).astype(np.float32), t=np.asarray(self.ts, np.float64),
                 instruction=np.array(self.instruction), success=np.array(False))
        os.replace(tmp, self.path)

    def close(self) -> None:
        self.flush()


class FeaturePublishingPolicy:
    """정책 래퍼. get_action 결과는 원래 정책 그대로 돌려주고, 그 뒤에 같은 추론의 피처를 내보낸다.

    PolicyServer 는 policy.get_action / reset / get_modality_config 만 쓴다. 나머지 속성은 원래 정책으로 넘긴다.
    get_action 스레드는 hook 이 잡은 참조를 큐에 넣기만 하고, 풀링·GPU->CPU 복사·검사·전송·저장은
    작업 스레드 1개가 순서대로 한다 (async_send=True). 그래서 응답 지연은 거의 늘지 않는다.
    작업 큐는 2 개까지: 밀리면 이번 피처를 버린다 (경고 로그). 보통은 추론 1회(~0.1 s) 안에 끝난다.
    """

    def __init__(self, policy, tap: BackboneTap, publisher: FeaturePublisher | None,
                 logger: FeatureLogger | None = None, log_every: int = 100, feat_dim: int = FEAT_DIM,
                 async_send: bool = True, progress_key: str | None = "progress", progress_index: int = 7):
        self.policy, self.tap, self.publisher, self.logger = policy, tap, publisher, logger
        self.feat_dim = feat_dim
        self.log = RateLimitedLog(log_every)
        self.n_sent = 0
        self.last: dict[str, Any] = {}  # 마지막으로 보낸 것 (검증용)
        self.async_send = async_send
        # progress: action[progress_key] [1, 16] 에서 progress_index 번째 (C 가 8 스텝 실행 -> 마지막 실행 스텝 7)
        self.progress_key, self.progress_index = progress_key, progress_index
        if async_send:
            self._q: queue.Queue = queue.Queue(maxsize=2)
            self._worker = threading.Thread(target=self._work, name="feature-pub", daemon=True)
            self._worker.start()

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def get_action(self, observation: dict, options: dict | None = None):
        self.tap.clear()
        result = self.policy.get_action(observation, options)  # 원래 경로 그대로. 예외도 원래대로 나간다
        try:
            self._emit(observation, result)
        except Exception as e:  # 피처 쪽 문제는 get_action 밖으로 내보내지 않는다
            self.log(f"err:{type(e).__name__}", f"피처 처리 실패 (액션은 정상 반환): {type(e).__name__}: {e}")
        finally:
            self.tap.clear()
        return result

    def _emit(self, observation: dict, result=None) -> None:
        caps = self.tap.pop()
        if len(caps) != 1:
            self.log("ncall", f"get_action 1회에 backbone 호출 {len(caps)} 번 (1 이어야 함) - 보내지 않음")
            return
        feats, mask = caps[0]
        instruction, bs = extract_instruction(observation)
        progress = self._progress(result)
        if bs != 1 or feats.shape[0] != 1:
            self.log("batch", f"배치 크기 {feats.shape[0]} (1 이 아님, 여러 로봇?) - 피처를 보내지 않음")
            return
        if feats.shape[-1] != self.feat_dim:
            self.log("dim", f"피처 차원 {feats.shape[-1]} != {self.feat_dim} - 보내지 않음")
            return
        if not self.async_send:
            self._publish(instruction, feats, mask, progress)
            return
        try:  # 작업 스레드가 이 1회분 참조만 들고 있다가 풀링·전송 후 놓는다
            self._q.put_nowait((instruction, feats, mask, progress))
        except queue.Full:
            self.log("full", "피처 전송 스레드가 밀려 이번 피처를 버림")

    def _progress(self, result) -> float | None:
        """get_action 결과 (action, info) 에서 진행률 1개. 없으면 None."""
        if not self.progress_key or result is None:
            return None
        action = result[0] if isinstance(result, (tuple, list)) else result
        if self.progress_key not in action:
            return None
        p = np.asarray(action[self.progress_key], np.float64).reshape(-1)
        return float(p[min(self.progress_index, len(p) - 1)])

    def _publish(self, instruction: str, feats: torch.Tensor, mask: torch.Tensor, progress: float | None = None) -> None:
        with torch.inference_mode():
            pooled = pool_features(feats, mask)[0]  # ((count==0).any() 가 GPU 동기화를 하므로 작업 스레드에서)
        del feats, mask
        feat = pooled.cpu().numpy()  # GPU -> CPU 는 풀링 뒤 [2048] 만
        if not np.isfinite(feat).all():
            self.log("nan", "피처에 NaN/inf - 보내지 않음")
            return
        msg_id = self.publisher.send(instruction, feat, progress) if self.publisher is not None else None
        if self.logger is not None:
            self.logger.add(instruction, feat)
        self.n_sent += 1
        self.last = {"id": msg_id, "instruction": instruction, "feat": feat, "progress": progress}

    def _work(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is None:
                    return
                self._publish(*item)
            except Exception as e:
                self.log(f"err:{type(e).__name__}", f"피처 전송 실패: {type(e).__name__}: {e}")
            finally:
                self._q.task_done()

    def flush(self) -> None:
        """보내기를 기다리는 피처가 없을 때까지 기다린다 (검증용)."""
        if self.async_send:
            self._q.join()

    def close(self) -> None:
        if self.async_send:
            self.flush()
            self._q.put(None)
            self._worker.join(timeout=2.0)
        if self.logger is not None:
            self.logger.close()
        if self.publisher is not None:
            self.publisher.close()
        self.tap.remove()
