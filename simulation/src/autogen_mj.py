"""원자 작업(atomic task) 단위 데이터셋을 사람 없이 자동으로 만든다 (리더암 없이 스크립트 전문가 + 검증).

    # 300 개 통과할 때까지 생성. 6 워커, 검증은 별도 프로세스 2 개에서 병렬로
    .venv/bin/python src/autogen_mj.py run --name so101_atomic --episodes 300 --workers 6 --validate parallel

    # 저장할 때마다 같은 워커가 바로 검증 (순차)
    .venv/bin/python src/autogen_mj.py run --name so101_atomic --episodes 50 --workers 4 --validate inline

    # 작업 고르기 (이름:가중치)
    .venv/bin/python src/autogen_mj.py run --tasks pick_place:2,place_in:2,open_drawer,close_drawer,press_bell,pick

    # 작업 폴더의 모든 에피소드 다시 검증 / 통과한 것만 다시 합치기 / 요약
    .venv/bin/python src/autogen_mj.py validate --name so101_atomic --workers 6
    .venv/bin/python src/autogen_mj.py merge --name so101_atomic
    .venv/bin/python src/autogen_mj.py report --name so101_atomic

    # 에피소드 하나를 만들어 영상으로 보기 (top | wrist | 옆 화면) + 검증 결과 출력
    .venv/bin/python src/autogen_mj.py preview --task pick_place --seed 3

폴더
    <datasets>/<name>_work/episodes/epXXXXXX/   에피소드 하나 = 작은 LeRobot 데이터셋 + sim/ (검증용 기록) + report.json
    <datasets>/<name>_work/ci_log.jsonl         결과가 나올 때마다 한 줄
    <datasets>/<name>_work/summary.json         작업별 통과율, 실패 이유
    <datasets>/<name>/                           통과한 에피소드만 합친 최종 LeRobot 데이터셋 (data_mj.py 와 같은 형식)
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "models" / "scene" / "scene_trolley.xml"
CONFIG = ROOT / "models" / "autogen.json"
DATASETS = ROOT.parent / "datasets"


def parse_tasks(s: str | None) -> dict[str, float] | None:
    from autogen.tasks import TASKS

    if not s:
        return {t: 1.0 for t in TASKS}
    out = {}
    for part in s.split(","):
        name, _, w = part.partition(":")
        if name not in TASKS:
            sys.exit(f"알 수 없는 작업: {name} (가능: {', '.join(TASKS)})")
        out[name] = float(w or 1.0)
    return out


def parse_mix(s: str | None) -> dict | None:
    if not s:
        return None
    out = {}
    for part in s.split(","):
        name, _, w = part.partition(":")
        out[name] = float(w or 1.0)
    return out


def episode_cfg(args) -> dict:
    return {
        "xml": SCENE,
        "randomize": Path(args.config),
        "fps": args.fps,
        "start_mix": parse_mix(args.start_mix),
        "noise_scale": args.noise,
        "encoder_threads": args.encoder_threads,
        "vcodec": args.vcodec,
    }


def thresholds(args) -> dict:
    return json.loads(Path(args.thresholds).read_text()) if args.thresholds else {}


def paths(args) -> tuple[Path, Path]:
    base = Path(args.root) if args.root else DATASETS
    return base / f"{args.name}_work", base / args.name


def cmd_run(args) -> None:
    from autogen.pipeline import Orchestrator, merge

    work, final = paths(args)
    orch = Orchestrator(work, episode_cfg(args), parse_tasks(args.tasks), args.episodes, args.workers,
                        args.validators, args.validate, thresholds(args), args.seed)
    orch.run()
    if not args.no_merge:
        n = merge(work, final, f"local/{args.name}")
        print(f"최종 데이터셋: {final} ({n} 에피소드)")


def cmd_validate(args) -> None:
    from concurrent.futures import ProcessPoolExecutor

    from autogen.checks import validate
    from autogen.pipeline import _episode_dirs

    work, _ = paths(args)
    eps = [p for p in _episode_dirs(work) if (p / "sim" / "meta.json").exists()]
    th = thresholds(args)
    ok = 0
    with ProcessPoolExecutor(args.workers) as ex:
        for r in ex.map(validate, eps, [th] * len(eps), [not args.sim_only] * len(eps)):
            ok += r["passed"]
            mark = "PASS" if r["passed"] else "FAIL " + ",".join(r["failed"])
            print(f"{r['episode_id']} {r['task']:<12} {mark}")
    print(f"{ok}/{len(eps)} 통과")


def cmd_merge(args) -> None:
    from autogen.pipeline import merge

    work, final = paths(args)
    n = merge(work, final, f"local/{args.name}", limit=args.limit,
              tasks=list(parse_tasks(args.tasks)) if args.tasks else None)
    print(f"최종 데이터셋: {final} ({n} 에피소드)")


def cmd_report(args) -> None:
    from collections import Counter, defaultdict

    from autogen.pipeline import load_reports

    work, _ = paths(args)
    reports = load_reports(work)
    total, ok = Counter(), Counter()
    reasons = defaultdict(Counter)
    for r in reports.values():
        total[r["task"]] += 1
        ok[r["task"]] += r["passed"]
        for f in r["failed"]:
            reasons[r["task"]][f] += 1
    for t in sorted(total):
        why = ", ".join(f"{k}×{v}" for k, v in reasons[t].most_common(5))
        print(f"{t:<13} {ok[t]:>4}/{total[t]:<4} ({ok[t] / total[t] * 100:5.1f}%)  {why}")
    print(f"전체 {sum(ok.values())}/{sum(total.values())}")


def cmd_preview(args) -> None:
    """에피소드 하나를 만들고 top | wrist | left 화면을 mp4 로 저장한다."""
    import mujoco
    import numpy as np

    from autogen.checks import validate
    from autogen.episode import EpisodeConfig, Generator

    out = Path(args.out)
    gen = Generator(EpisodeConfig(**episode_cfg(args), render=False))
    meta = gen.run(args.seed, out, "preview", args.task)
    print(json.dumps({k: meta[k] for k in ("task", "instruction", "start_mode", "status", "error", "frames")},
                     ensure_ascii=False))
    if meta["status"] != "ok":
        return
    r = validate(out / "preview", thresholds(args), data=False)
    for c in r["checks"]:
        print(f"  {'✔' if c['passed'] else '✘'} {c['name']:<20} {c.get('value')}")
    # 같은 seed 로 다시 돌리며 렌더 (Generator.run 은 렌더 없이 기록만 했으므로)
    import imageio.v2 as iio

    rng = np.random.default_rng(args.seed)
    ctx, task, segs, _, _ = gen.prepare(rng, args.task)
    from autogen.expert import Executor
    from autogen.noise import JointNoise

    noise = JointNoise(rng, args.noise)
    ex = Executor(ctx.arm, ctx.q(), args.fps, noise)
    ex.extend(segs)
    m, d = ctx.model, ctx.data
    steps = max(1, round(1.0 / args.fps / m.opt.timestep))
    ren = mujoco.Renderer(m, 360, 480)
    frames = []
    for _ in range(meta["frames"]):
        cmd, _, phase, _ = ex.step()
        d.ctrl[ctx.arm.act] = cmd
        for _ in range(steps):
            mujoco.mj_step(m, d)
        row = []
        for cam in ("corner", "so101_wrist_cam", "left"):
            ren.update_scene(d, camera=cam)
            row.append(ren.render())
        frames.append(np.hstack(row))
    ren.close()
    path = out / f"preview_{args.task or meta['task']}_{args.seed}.mp4"
    iio.mimwrite(path, frames, fps=args.fps, codec="libx264")
    print(f"영상: {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="\n".join(__doc__.splitlines()[1:]))
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--name", default="so101_atomic", help="데이터셋 이름")
        p.add_argument("--root", help=f"데이터셋 상위 폴더 (기본: {DATASETS})")
        p.add_argument("--config", default=str(CONFIG), help="환경 랜덤화 설정 JSON")
        p.add_argument("--thresholds", help="검증 기준값을 덮어쓸 JSON (autogen/checks.py DEFAULTS 참고)")
        p.add_argument("--fps", type=int, default=20)
        p.add_argument("--noise", type=float, default=1.0, help="관절 노이즈 배율 (0 이면 끔)")
        p.add_argument("--start-mix", help="시작 자세 비율 예: random:0.35,near_object:0.35,home:0.15,rest:0.15")
        p.add_argument("--encoder-threads", type=int, default=2, help="워커마다 비디오 인코더 스레드")
        p.add_argument("--tasks", help="작업:가중치 목록 (기본: 전부 같은 비율)")
        p.add_argument("--vcodec", help="비디오 코덱 (기본: LeRobot 기본 libsvtav1, 빠르게 하려면 h264)")

    p = sub.add_parser("run", help="생성 + 검증 + 병합")
    common(p)
    p.add_argument("--episodes", type=int, default=100, help="검증을 통과한 에피소드 목표 개수 (이전 실행 포함)")
    p.add_argument("--workers", type=int, default=4, help="생성 프로세스 수")
    p.add_argument("--validate", choices=["parallel", "inline"], default="parallel",
                   help="parallel: 검증 전용 프로세스가 저장된 에피소드를 받아 검증 / inline: 저장 직후 같은 워커가 검증")
    p.add_argument("--validators", type=int, default=1, help="parallel 일 때 검증 프로세스 수")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-merge", action="store_true", help="끝나고 최종 데이터셋으로 합치지 않는다")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("validate", help="작업 폴더의 에피소드를 모두 다시 검증")
    common(p)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--sim-only", action="store_true", help="저장 데이터 검사는 건너뛴다")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("merge", help="통과한 에피소드만 합쳐 최종 데이터셋을 다시 만든다")
    common(p)
    p.add_argument("--limit", type=int, help="앞에서부터 이 개수만")
    p.set_defaults(func=cmd_merge)

    p = sub.add_parser("report", help="작업별 통과율과 실패 이유")
    common(p)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("preview", help="에피소드 하나를 영상으로")
    common(p)
    p.add_argument("--task", help="작업 이름 (기본: 무작위)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "results" / "autogen_preview"))
    p.set_defaults(func=cmd_preview)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
