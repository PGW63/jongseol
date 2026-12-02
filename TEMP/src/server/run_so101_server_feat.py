"""run_so101_server.py + A-4 피처 PUB (새 파일. 기존 run_so101_server.py 는 import 만 하고 고치지 않는다).

--feature-port 를 안 주면 (기본 0) run_so101_server.py 와 똑같이 동작한다.

    python run_so101_server_feat.py --model-path <ckpt> --expect mu3 --host 127.0.0.1 --port 15556 \
        --feature-port 6001 [--feature-bind 0.0.0.0] [--feature-log <폴더>]

피처 메시지 (6001, PUB, 프레임 1개, msgpack): {"id": int, "instruction": C 가 보낸 지시문 원문, "feat": 2048 x <f4 bytes,
                                              "progress": 이번 get_action 의 진행률 (모델 action 의 progress 키)}
자세한 것은 feature_tap.py.
"""
from dataclasses import dataclass
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_so101_server as base  # noqa: E402  (기존 서버: 로드/검증/엔드포인트를 그대로 쓴다)
from feature_tap import FEAT_DIM, BackboneTap, FeatureLogger, FeaturePublisher, FeaturePublishingPolicy  # noqa: E402
import tyro  # noqa: E402


@dataclass
class FeatServerConfig(base.ServerConfig):
    feature_port: int = 0
    """A-4 피처 PUB 포트 (B 는 6001 을 본다). 0 = 끔 (기존 서버와 동일)."""
    feature_bind: str = "0.0.0.0"
    """피처 PUB bind 주소. 다른 컴퓨터의 B 가 붙으므로 기본 0.0.0.0 (내부망 전용)."""
    feature_log: str = ""
    """보낸 피처를 에피소드별 .npz 로 저장할 폴더 (빈 값 = 저장 안 함). success 는 False 로 저장된다."""
    feature_log_gap: float = 3.0
    """이 초 이상 추론이 없으면 같은 지시문이어도 새 에피소드 파일."""
    progress_index: int = 7
    """피처 메시지의 "progress" = action["progress"][0, 이 번호]. C 가 16 스텝 중 8 스텝 실행 -> 마지막 실행 스텝 7 (ProgressGate 와 같다)."""


def main(cfg: FeatServerConfig):
    if not cfg.model_path or not os.path.isdir(cfg.model_path):
        raise FileNotFoundError(f"--model-path is not a directory: {cfg.model_path!r}")
    print(f"[server] loading {cfg.model_path} on {cfg.device} (embodiment {cfg.embodiment_tag.value})")
    policy = base.Gr00tPolicy(embodiment_tag=cfg.embodiment_tag, model_path=cfg.model_path,
                              device=cfg.device, strict=cfg.strict)
    sa = policy.processor.state_action_processor
    if cfg.force_percentiles and sa.use_percentiles is not True:  # run_so101_server.main 과 같은 순서/내용
        sa.use_percentiles = True
        sa._compute_normalization_parameters()
        print("[server] use_percentiles forced True and normalization anchors recomputed (training recipe: q01/q99)")
    info = base.verify_processor(policy, cfg.expect)

    served = policy
    if cfg.feature_port:
        dim = int(policy.model.config.backbone_embedding_dim)
        if dim != FEAT_DIM:
            raise SystemExit(f"[feature] backbone_embedding_dim {dim} != {FEAT_DIM}: MLP 입력과 다릅니다. 멈춥니다.")
        tap = BackboneTap(policy.model.backbone)
        logger = FeatureLogger(cfg.feature_log, gap=cfg.feature_log_gap) if cfg.feature_log else None
        served = FeaturePublishingPolicy(policy, tap, FeaturePublisher(cfg.feature_bind, cfg.feature_port), logger,
                                         progress_index=cfg.progress_index)
        info = {**info, "feature_port": cfg.feature_port, "feature_log": cfg.feature_log or None}
        print(f"[feature] hook: {type(policy.model.backbone).__module__}.{type(policy.model.backbone).__name__} "
              f"(policy.model.backbone), dim {dim}, log={cfg.feature_log or '-'}")

    server = base.SO101PolicyServer(served, cfg.host, cfg.port, cfg.api_token, cfg.model_path, info)
    try:
        server.run()
    except KeyboardInterrupt:
        print("\n[server] shutting down.")
    finally:
        if served is not policy:
            served.close()


if __name__ == "__main__":
    main(tyro.cli(FeatServerConfig))
