"""조건별 SmolVLA 미세조정 실행기 (lerobot-train 을 감싼다).

모든 조건이 같은 설정(스텝, 배치, 증강, 정규화 통계)을 쓰고, 학습 에피소드 목록만 다르다.
여러 조건을 주면 하나씩 차례로 돈다 (GPU 8 GB 하나). 메모리 상한을 건 systemd 유닛으로 뒤에서 돌린다.

python vla/train.py real sim_real --steps 20000          # 차례로 학습
python vla/train.py real --steps 200 --save-freq 100 --tag smoke   # 짧게 시험
python vla/train.py real --dry                             # 명령만 출력
journalctl --user -fu vla-train  /  tail -f /media/.../vla_runs/logs/<조건>.log
"""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CONDITIONS, FS_CONDITIONS, MERGED, MERGED_FS, RENAME, ROOT, RUNS, SPLITS, VLA_PY  # noqa: E402


def episodes_for(cond: str) -> list[int]:
    groups = json.loads(SPLITS.read_text())["groups"]
    eps = sorted({e for g in CONDITIONS[cond] for e in groups[g]})
    test = set().union(*(groups[g] for g in groups if g.endswith("_test")))
    assert not test & set(eps), "시험 에피소드가 학습에 섞였다"
    return eps


def command(cond: str, args) -> tuple[list[str], Path, Path]:
    name = cond + (f"_{args.tag}" if args.tag else "")
    out = RUNS / name
    log = RUNS / "logs" / f"{name}.log"
    eps = episodes_for(cond)
    root = MERGED_FS if cond in FS_CONDITIONS else MERGED  # 에피소드 0~496 과 정규화 통계는 둘이 같다
    cmd = [
        str(VLA_PY.parent / "lerobot-train"),
        "--policy.path=lerobot/smolvla_base",
        "--policy.device=cuda",
        "--policy.push_to_hub=false",
        f"--dataset.repo_id=local/{root.name}",
        f"--dataset.root={root}",
        f"--dataset.episodes={json.dumps(eps)}",
        f"--dataset.image_transforms.enable={str(args.augment).lower()}",
        f"--rename_map={json.dumps(RENAME)}",
        f"--batch_size={args.batch}",
        f"--steps={args.steps}",
        f"--save_freq={args.save_freq}",
        f"--log_freq={args.log_freq}",
        f"--num_workers={args.workers}",
        "--wandb.enable=false",
        f"--seed={args.seed}",
        f"--job_name={name}",
        f"--output_dir={out}",
    ] + args.extra
    return cmd, out, log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("conditions", nargs="+", choices=list(CONDITIONS))
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--save-freq", type=int, default=5000)
    ap.add_argument("--log-freq", type=int, default=100)
    ap.add_argument("--workers", type=int, default=3, help="영상 디코딩 프로세스 (RAM 15 GB: 3~4)")
    ap.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True, help="밝기/대비/색/크롭 증강")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--tag", default="", help="출력 폴더 이름 뒤에 붙임 (예: smoke, s2)")
    ap.add_argument("--mem", default="11G", help="systemd MemoryMax")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="lerobot-train 에 그대로 넘길 인자")
    args = ap.parse_args()

    (RUNS / "logs").mkdir(parents=True, exist_ok=True)
    lines = ["set -u", f"export HF_HOME={shlex.quote(str(ROOT / 'hf_home'))}",
             f"export HF_LEROBOT_HOME={shlex.quote(str(ROOT / 'hf_home/lerobot'))}",
             "export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false"]
    for cond in args.conditions:
        cmd, out, log = command(cond, args)
        print(f"[{cond}] 에피소드 {len(episodes_for(cond))} 개 -> {out}\n  로그 {log}")
        if out.exists() and not args.dry:
            sys.exit(f"{out} 가 이미 있다. 지우거나 --tag 를 바꿔라 (이어 하려면 --extra --resume=true --config_path=...)")
        lines.append(f"echo start {cond} $(date) >> {shlex.quote(str(RUNS / 'logs/queue.log'))}")
        lines.append(" ".join(shlex.quote(c) for c in cmd) + f" > {shlex.quote(str(log))} 2>&1")
        lines.append(f"echo end {cond} rc=$? $(date) >> {shlex.quote(str(RUNS / 'logs/queue.log'))}")
    script = "\n".join(lines) + "\n"
    if args.dry:
        print(script)
        return
    sh = RUNS / "logs" / f"queue_{'_'.join(args.conditions)}{'_' + args.tag if args.tag else ''}.sh"
    sh.write_text(script)
    subprocess.run(["systemd-run", "--user", "--collect", "--unit=vla-train", "-p", f"MemoryMax={args.mem}",
                    "-p", "MemorySwapMax=0", "--setenv=MALLOC_ARENA_MAX=2", "bash", str(sh)], check=True)
    print(f"시작: {sh}\n멈추기: systemctl --user stop vla-train")


if __name__ == "__main__":
    main()
