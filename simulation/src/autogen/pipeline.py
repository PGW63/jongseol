"""멀티프로세스 생성 + CI 식 검증 + 병합.

    main ──jobs──▶ generator worker × N ──(에피소드 저장)──▶ validator × M ──reports──▶ main
                         │ validate=inline 이면 워커가 저장 직후 직접 검증
                         └──────────────────────────────────────────────────────────────▶ main

main 은 결과가 올 때마다 한 줄씩 PASS/FAIL 을 찍고 <work>/ci_log.jsonl 에 남긴다.
작업 배분은 "통과한 수 / 가중치" 가 가장 작은 작업부터 줘서, 실패율이 달라도 최종 데이터셋이 고르게 나온다.
목표 개수만큼 통과하면 멈추고, 통과한 에피소드만 합쳐 최종 데이터셋을 만든다.
"""

import json
import multiprocessing as mp
import os
import queue
import shutil
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

EPISODES = "episodes"


def _episode_dirs(work: Path) -> list[Path]:
    d = work / EPISODES
    return sorted(p for p in d.iterdir() if p.is_dir()) if d.exists() else []


def load_reports(work: Path) -> dict[str, dict]:
    out = {}
    for p in _episode_dirs(work):
        r = p / "report.json"
        if r.exists():
            out[p.name] = json.loads(r.read_text(encoding="utf-8"))
    return out


# ── 프로세스 본체 ────────────────────────────────────────────────────


def _worker(wid: int, cfg: dict, work: str, mode: str, th: dict, jobs, val_q, reports) -> None:
    os.environ.setdefault("PYOPENGL_PLATFORM", "")  # 부모 설정을 그대로 쓴다
    from autogen.checks import validate
    from autogen.episode import EpisodeConfig, Generator

    gen = Generator(EpisodeConfig(**cfg))
    out = Path(work) / EPISODES
    while True:
        job = jobs.get()
        if job is None:
            break
        ep_id, seed, task = job
        t0 = time.perf_counter()
        try:
            meta = gen.run(seed, out, ep_id, task)
        except Exception as e:  # noqa: BLE001
            reports.put({"type": "error", "episode_id": ep_id, "task": task, "worker": wid,
                         "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=3)})
            continue
        if meta["status"] != "ok":
            reports.put({"type": "discard", "episode_id": ep_id, "task": task, "worker": wid,
                         "error": meta["error"], "status": meta["status"]})
            continue
        reports.put({"type": "saved", "episode_id": ep_id, "task": task, "worker": wid,
                     "frames": meta["frames"], "gen_s": round(time.perf_counter() - t0, 2)})
        if mode == "inline":
            reports.put({"type": "report", **_safe_validate(validate, out / ep_id, th, ep_id, task)})
        else:
            val_q.put((ep_id, task))


def _validator(work: str, th: dict, val_q, reports) -> None:
    from autogen.checks import validate

    out = Path(work) / EPISODES
    while True:
        item = val_q.get()
        if item is None:
            break
        ep_id, task = item
        reports.put({"type": "report", **_safe_validate(validate, out / ep_id, th, ep_id, task)})


def _safe_validate(validate, ep_dir: Path, th: dict, ep_id: str, task: str) -> dict:
    try:
        return validate(ep_dir, th)
    except Exception as e:  # noqa: BLE001
        r = {"episode_id": ep_id, "task": task, "passed": False, "failed": ["validator_error"],
             "checks": [{"name": "validator_error", "passed": False, "msg": f"{type(e).__name__}: {e}"}],
             "summary": {}}
        (ep_dir / "report.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        return r


# ── main ───────────────────────────────────────────────────────────


def _fmt(r: dict) -> str:
    s = r.get("summary", {})
    bits = []
    if s.get("grasp_t") is not None:
        bits.append(f"grasp@{s['grasp_t']:.1f}s")
    if s.get("place_err") is not None:
        bits.append(f"err={s['place_err'] * 100:.1f}cm")
    if s.get("drawer_end") is not None:
        bits.append(f"drawer={s['drawer_end'] * 100:.1f}cm")
    if not r["passed"]:
        why = []
        for c in r["checks"]:
            if not c["passed"]:
                why.append(f"{c['name']}={json.dumps(c.get('value'), ensure_ascii=False)}" if c.get("value") is not None
                           else c["name"])
        bits.append("✘ " + ", ".join(why))
    return " ".join(bits)


class Orchestrator:
    def __init__(self, work: Path, episode_cfg: dict, tasks: dict[str, float], target: int, workers: int,
                 validators: int, mode: str, thresholds: dict, seed: int, max_attempts: int | None = None,
                 per_task: int | None = None):
        self.work = Path(work)
        self.cfg = episode_cfg
        self.tasks = tasks
        self.target = target
        self.workers = workers
        self.validators = validators if mode == "parallel" else 0
        self.mode = mode
        self.th = thresholds
        self.seed = seed
        self.per_task = per_task  # 정하면 작업마다 이 개수씩 (target 은 합계)
        self.max_attempts = max_attempts or target * 6
        (self.work / EPISODES).mkdir(parents=True, exist_ok=True)
        self.log = self.work / "ci_log.jsonl"

    def _next_index(self) -> int:
        idx = [int(p.name[2:]) for p in _episode_dirs(self.work) if p.name.startswith("ep") and p.name[2:].isdigit()]
        if self.log.exists():
            for line in self.log.read_text(encoding="utf-8").splitlines():
                try:
                    e = json.loads(line)["episode_id"]
                    idx.append(int(e[2:]))
                except (ValueError, KeyError, json.JSONDecodeError):
                    pass
        return max(idx, default=-1) + 1

    def run(self) -> dict:
        prior = load_reports(self.work)
        passed = Counter(r["task"] for r in prior.values() if r["passed"])
        n_prior = sum(passed.values())
        if n_prior:
            print(f"이전 실행에서 통과한 에피소드 {n_prior} 개를 이어서 셉니다: {dict(passed)}")
        ctx = mp.get_context("spawn")
        jobs, val_q, reports = ctx.Queue(), ctx.Queue(), ctx.Queue()
        procs = [ctx.Process(target=_worker, args=(i, self.cfg, str(self.work), self.mode, self.th, jobs, val_q, reports),
                             daemon=True) for i in range(self.workers)]
        procs += [ctx.Process(target=_validator, args=(str(self.work), self.th, val_q, reports), daemon=True)
                  for _ in range(self.validators)]
        for p in procs:
            p.start()

        index = self._next_index()
        issued = 0
        in_flight: dict[str, str] = {}  # 결과(report/discard/error)를 아직 못 받은 에피소드 -> 작업
        stats = defaultdict(Counter)
        fail_reasons = defaultdict(Counter)
        t0 = time.time()
        frames = 0
        n_pass = n_prior
        consecutive_err = 0

        def assign_task() -> str:
            pending = Counter(in_flight.values())
            return min(self.tasks, key=lambda t: (passed[t] + pending[t] * 0.7) / self.tasks[t])

        def done() -> bool:
            if self.per_task:
                return all(passed[t] >= self.per_task for t in self.tasks)
            return n_pass >= self.target

        def feed_per_task() -> None:
            """모자란 작업에만 준다 (진행 중인 것의 60% 는 통과한다고 보고)."""
            nonlocal index, issued
            while len(in_flight) < self.workers * 2 and issued < self.max_attempts:
                pending = Counter(in_flight.values())
                need = {t: self.per_task - passed[t] - pending[t] * 0.6 for t in self.tasks
                        if passed[t] < self.per_task}
                need = {t: v for t, v in need.items() if v > 0}
                if not need:
                    break
                task = max(need, key=need.get)
                ep_id = f"ep{index:06d}"
                jobs.put((ep_id, self.seed * 1_000_003 + index, task))
                in_flight[ep_id] = task
                index += 1
                issued += 1

        def feed() -> None:
            nonlocal index, issued
            if self.per_task:
                feed_per_task()
                return
            while (len(in_flight) < self.workers * 2 and n_pass + len(in_flight) * 0.6 < self.target
                   and issued < self.max_attempts):
                task = assign_task()
                ep_id = f"ep{index:06d}"
                jobs.put((ep_id, self.seed * 1_000_003 + index, task))
                in_flight[ep_id] = task
                index += 1
                issued += 1

        print(f"[CI] 목표 {self.target} 개 통과 | 생성 워커 {self.workers} | 검증 {self.mode}"
              f"{f' ({self.validators} 프로세스)' if self.validators else ''} | 작업 {self.tasks}")
        feed()
        try:
            with self.log.open("a", encoding="utf-8") as log:
                while in_flight:
                    try:
                        r = reports.get(timeout=600)
                    except queue.Empty:
                        print("[CI] 10 분 동안 결과가 없어 멈춥니다 (워커가 멈췄을 수 있음)")
                        break
                    kind = r["type"]
                    ep_id, task = r["episode_id"], r["task"]
                    if kind == "saved":
                        frames += r["frames"]
                        continue
                    in_flight.pop(ep_id, None)
                    log.write(json.dumps({k: v for k, v in r.items() if k != "checks"}, ensure_ascii=False) + "\n")
                    log.flush()
                    el = time.time() - t0
                    if kind == "report":
                        ok = r["passed"]
                        stats[task]["pass" if ok else "fail"] += 1
                        if ok:
                            passed[task] += 1
                            n_pass += 1
                        for f in r["failed"]:
                            fail_reasons[task][f] += 1
                        tag = "\033[32mPASS\033[0m" if ok else "\033[31mFAIL\033[0m"
                        print(f"[{n_pass:>4}/{self.target} {el:6.0f}s] {tag} {ep_id} {task:<12} "
                              f"{r.get('frames', 0):>3}f start={r.get('start_mode', '?'):<11} {_fmt(r)}", flush=True)
                    else:
                        consecutive_err = consecutive_err + 1 if kind == "error" else 0
                        stats[task][kind] += 1
                        fail_reasons[task][kind + ":" + str(r.get("error"))[:50]] += 1
                        print(f"[{n_pass:>4}/{self.target} {el:6.0f}s] \033[33m{kind.upper():<4}\033[0m {ep_id} "
                              f"{task:<12} {r.get('error')}", flush=True)
                    if kind == "report":
                        consecutive_err = 0
                    if consecutive_err >= 8:
                        print(f"[CI] 연속 {consecutive_err} 번 오류로 멈춥니다. 마지막 오류:\n{r.get('trace', r.get('error'))}")
                        break
                    if not done():
                        feed()
        except KeyboardInterrupt:
            print("\n[CI] 중단: 진행 중인 에피소드를 버립니다")
        finally:
            for _ in range(self.workers):
                jobs.put(None)
            for p in procs[: self.workers]:
                p.join(timeout=60)
            for _ in range(self.validators):
                val_q.put(None)
            for p in procs[self.workers:]:
                p.join(timeout=120)
            for p in procs:
                if p.is_alive():
                    p.terminate()
        el = time.time() - t0
        summary = self.summarize(stats, fail_reasons, el, frames)
        return summary

    def summarize(self, stats, fail_reasons, elapsed: float, frames: int) -> dict:
        reports = load_reports(self.work)
        total = Counter(r["task"] for r in reports.values())
        ok = Counter(r["task"] for r in reports.values() if r["passed"])
        starts = Counter(r.get("start_mode") for r in reports.values() if r["passed"])
        all_fail = defaultdict(Counter)
        for r in reports.values():
            for f in r["failed"]:
                all_fail[r["task"]][f] += 1
        summary = {
            "this_run": {"elapsed_s": round(elapsed, 1), "frames": frames,
                         "fps_generated": round(frames / max(elapsed, 1e-6), 1),
                         "per_task": {t: dict(c) for t, c in stats.items()},
                         "fail_reasons": {t: dict(c) for t, c in fail_reasons.items()}},
            "all_runs": {"validated": sum(total.values()), "passed": sum(ok.values()),
                         "pass_rate": {t: round(ok[t] / total[t], 3) for t in total},
                         "passed_per_task": dict(ok), "start_modes": dict(starts),
                         "fail_reasons": {t: dict(c) for t, c in all_fail.items()}},
        }
        (self.work / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print("\n[CI] 요약")
        for t in sorted(total):
            reasons = ", ".join(f"{k}×{v}" for k, v in all_fail[t].most_common(4))
            print(f"  {t:<13} {ok[t]:>4}/{total[t]:<4} 통과 ({ok[t] / total[t] * 100:5.1f}%)  {reasons}")
        print(f"  이번 실행: {elapsed:.0f}s, {frames} 프레임 ({summary['this_run']['fps_generated']} 프레임/s)")
        return summary


# ── 병합 ───────────────────────────────────────────────────────────


def merge(work: Path, out_root: Path, repo_id: str, limit: int | None = None, tasks: list[str] | None = None,
          per_task: int | None = None) -> int:
    """검증을 통과한 에피소드만 모아 하나의 LeRobot 데이터셋을 새로 만든다 (기존 out_root 는 지운다)."""
    from lerobot.datasets.aggregate import aggregate_datasets

    reports = load_reports(work)
    keep = [e for e, r in sorted(reports.items()) if r["passed"] and (not tasks or r["task"] in tasks)]
    if per_task:
        seen: Counter = Counter()
        picked = []
        for e in keep:
            seen[reports[e]["task"]] += 1
            if seen[reports[e]["task"]] <= per_task:
                picked.append(e)
        keep = picked
    if limit:
        keep = keep[:limit]
    if not keep:
        print("[merge] 통과한 에피소드가 없습니다")
        return 0
    if out_root.exists():
        shutil.rmtree(out_root)
    roots = [work / EPISODES / e for e in keep]
    print(f"[merge] {len(keep)} 에피소드 -> {out_root}")
    aggregate_datasets(repo_ids=[f"local/{e}" for e in keep], aggr_repo_id=repo_id, roots=roots, aggr_root=out_root)
    # 어떤 에피소드가 어디서 왔는지 남긴다 (최종 인덱스 -> 작업 폴더의 에피소드)
    index = [{"episode_index": i, "source": e, "task": reports[e]["task"], "instruction": reports[e]["instruction"],
              "start_mode": reports[e].get("start_mode")} for i, e in enumerate(keep)]
    (out_root / "meta" / "autogen_sources.json").write_text(json.dumps(index, ensure_ascii=False, indent=1),
                                                           encoding="utf-8")
    return len(keep)


def merge_split(work: Path, out_root: Path, name: str, tasks: list[str] | None = None, per_task: int | None = None) -> int:
    """작업마다 따로: <out_root>/<작업 이름>/ 이 각각 독립된 LeRobot 데이터셋이 된다."""
    names = tasks or sorted({r["task"] for r in load_reports(work).values()})
    return sum(merge(work, out_root / t, f"local/{name}_{t}", tasks=[t], per_task=per_task) for t in names)
