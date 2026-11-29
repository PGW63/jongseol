"""Subtask 완료 판정 MLP (아키텍처 B-3). 학습(train_mlp.py)과 추론(client.py, infer_mlp.py)이 같이 쓴다.

    from completion.mlp import CompletionPredictor
    pred = CompletionPredictor.load("outputs/runs/mlp/mlp.pt")
    prob = pred.predict(feat)            # feat: (2048,) 또는 (1, 2048) -> 완료 확률
    if pred.make_detector().update(prob): ...   # 임계값 이상이 연속 K 번이면 True

입력은 GR00T N1.6-3B backbone 출력(action head 의 vlln LayerNorm 이전)을 패딩 빼고 평균낸 벡터다.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn

# GR00T N1.6-3B config.json 의 backbone_embedding_dim (Eagle-Block2A-2B-v2, select_layer 16)
FEAT_DIM = 2048
HIDDEN_DIM = 256


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def pool_features(features: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """backbone_features [B, 토큰, D], backbone_attention_mask [B, 토큰] (True = 진짜 토큰) -> [B, D].

    A-4(런타임)와 피처 추출(오프라인)이 이 함수를 같이 써야 학습과 추론의 피처가 같다.
    backbone 은 bf16 이라 float32 로 올린 뒤 평균낸다.
    """
    if features.ndim != 3 or attention_mask.shape != features.shape[:2]:
        raise ValueError(f"features {tuple(features.shape)} 와 mask {tuple(attention_mask.shape)} 의 모양이 맞지 않습니다.")
    mask = attention_mask.bool().unsqueeze(-1)
    count = mask.sum(dim=1)
    if (count == 0).any():
        raise ValueError("유효한 토큰이 하나도 없는 샘플이 있습니다.")
    # 곱하지 않고 masked_fill: 패딩 자리에 NaN 이 있어도 평균에 섞이지 않는다
    return features.float().masked_fill(~mask, 0.0).sum(dim=1) / count


class CompletionMLP(nn.Module):
    """LayerNorm -> Linear(2048, 256) -> GELU -> Dropout -> Linear(256, 1).

    forward 는 sigmoid 이전 logit 을 낸다 (학습은 BCEWithLogitsLoss). 확률은 prob().
    """

    def __init__(self, feat_dim: int = FEAT_DIM, hidden_dim: int = HIDDEN_DIM, dropout: float = 0.1):
        super().__init__()
        self.config = {"feat_dim": feat_dim, "hidden_dim": hidden_dim, "dropout": dropout}
        self.net = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def prob(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self(x))


class CompletionDetector:
    """완료 확률이 threshold 이상인 메시지가 연속 k 번이면 완료 (B-2 의 4)). Subtask 가 바뀌면 reset()."""

    def __init__(self, threshold: float, k: int):
        if not 0.0 < threshold < 1.0 or k < 1:
            raise ValueError(f"threshold 는 0~1 사이, k 는 1 이상이어야 합니다: {threshold}, {k}")
        self.threshold, self.k, self.count = threshold, k, 0

    def reset(self) -> None:
        self.count = 0

    def update(self, prob: float) -> bool:
        # NaN 은 비교가 False 라 카운트가 초기화된다
        self.count = self.count + 1 if prob >= self.threshold else 0
        return self.count >= self.k


class CompletionPredictor:
    def __init__(self, model: CompletionMLP, threshold: float, k: int, device: str = "cpu"):
        self.model = model.to(device).eval()
        self.threshold, self.k, self.device = threshold, k, device

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "CompletionPredictor":
        """작은 MLP 라 런타임 기본은 cpu."""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = CompletionMLP(**ckpt["config"])
        model.load_state_dict(ckpt["model"])
        return cls(model, ckpt["threshold"], ckpt["k"], device)

    @torch.inference_mode()
    def predict_batch(self, feats: np.ndarray) -> np.ndarray:
        """[N, D] -> 완료 확률 [N]."""
        x = np.asarray(feats, np.float32)
        dim = self.model.config["feat_dim"]
        if x.ndim != 2 or x.shape[1] != dim:
            raise ValueError(f"피처 모양이 {x.shape} 입니다. [N, {dim}] 이어야 합니다.")
        if not np.isfinite(x).all():
            raise ValueError("피처에 NaN 또는 inf 가 있습니다.")
        return self.model.prob(torch.from_numpy(x).to(self.device)).cpu().numpy()

    def predict(self, feat: np.ndarray) -> float:
        """피처 1개 (D,) 또는 (1, D) -> 완료 확률."""
        x = np.asarray(feat, np.float32)
        if x.size != self.model.config["feat_dim"]:
            raise ValueError(f"피처 크기가 {x.shape} 입니다. ({self.model.config['feat_dim']},) 이어야 합니다.")
        return float(self.predict_batch(x.reshape(1, -1))[0])

    def make_detector(self) -> CompletionDetector:
        return CompletionDetector(self.threshold, self.k)
