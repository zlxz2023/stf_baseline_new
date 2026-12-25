"""Queue README training commands, with one independent experiment per GPU."""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parent


def key(value):
    return re.sub(r"[-_\s]", "", value).lower()


def split_values(values):
    return list(dict.fromkeys(part for value in values for part in value.split(",") if part))


def option(argv, *flags):
    for flag in flags:
        if flag in argv:
            return argv[argv.index(flag) + 1]
    return None


def set_option(argv, flag, value):
    if flag in argv:
        argv[argv.index(flag) + 1] = str(value)
    else:
        argv.extend([flag, str(value)])


def read_catalog(path):
    """Read only Python commands inside model-specific shell fences."""
    catalog = {}
    model = None
    shell = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            model = None
        if line.startswith("### "):
            model = line[4:].strip()
        if line.startswith("```"):
            shell = line.strip() in {"```shell", "```bash", "```sh"} if not shell else False
            continue
        if not model or not shell or not line.startswith("python "):
            continue
        argv = shlex.split(line, posix=True)
        dataset = option(argv, "--dataset", "-d")
        if dataset is None and "--data" in argv:
            dataset = Path(option(argv, "--data")).name
        if dataset is None:
            cfg = option(argv, "--cfg", "-c")
            if cfg:
                dataset = Path(cfg).stem.removeprefix("DFDGCN_")
        if dataset is None:
            raise ValueError(f"Cannot identify dataset in README command: {line}")
        commands = catalog.setdefault(model, {})
        if dataset in commands:
            raise ValueError(f"Duplicate README command: {model}/{dataset}")
        commands[dataset] = argv
    if not catalog:
        raise ValueError("No training commands found in README")
    return catalog


def resolve(values, available, kind):
    requested = split_values(values)
    if len(requested) == 1 and key(requested[0]) == "all":
        return list(available)
    lookup = {key(name): name for name in available}
    if kind == "model" and "GWNet" in available:
        lookup["graphwavenet"] = "GWNet"
    result = []
    for name in requested:
        if key(name) not in lookup:
            raise ValueError(f"Unknown {kind}: {name}. Choices: {', '.join(available)}")
        canonical = lookup[key(name)]
        if canonical not in result:
            result.append(canonical)
    return result


def build_jobs(catalog, models, datasets, strict=False):
    jobs, skipped = [], []
    for model in models:
        for dataset in datasets:
            if dataset not in catalog[model]:
                skipped.append(f"{model}/{dataset}")
                continue
            jobs.append(dict(model=model, dataset=dataset,
                             argv=catalog[model][dataset].copy(), status="pending"))
    if strict and skipped:
        raise ValueError("Unsupported combinations: " + ", ".join(skipped))
    if not jobs:
        raise ValueError("No supported model/dataset combinations selected")
    return jobs, skipped


def prepare_command(job, gpu, python):
    argv = job["argv"].copy()
    argv[0] = python
    argv.insert(1, "-u")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONUNBUFFERED"] = "1"
    # These launchers themselves set CUDA_VISIBLE_DEVICES from their CLI flag.
    if job["model"] in {"HimNet", "STAEformer"}:
        set_option(argv, "-g", gpu)
    elif job["model"] in {"DFDGCN", "STID"}:
        set_option(argv, "--gpus", gpu)
    elif job["model"] == "STGODE":
        set_option(argv, "--num-gpu", 0)
    elif job["model"] in {"AGCRN", "GWNet", "ST-Norm"}:
        set_option(argv, "--device", "cuda:0")
    return argv, env


def display(argv):
    return subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)


def stop_process(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name != "nt":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            process.kill()
        process.wait()


def run_queue(jobs, gpus, python, run_dir, fail_fast=False):
    """Launch FIFO jobs on free GPUs; a failed job never occupies its slot."""
    run_dir.mkdir(parents=True, exist_ok=False)
    pending = deque(enumerate(jobs, 1))
    active = {}
    halted = False
    interrupted = False

    def save():
        payload = {"gpus": gpus, "jobs": jobs}
        temporary = run_dir / "summary.tmp"
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(run_dir / "summary.json")

    print(f"Run directory: {run_dir}", flush=True)
    try:
        save()
        while pending or active:
            # Collect completions before allocating newly freed slots.
            for gpu, (process, log, job) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                job.update(status="success" if code == 0 else "failed",
                           returncode=code, ended_at=datetime.now().isoformat())
                print(f"[{job['status'].upper()}] GPU {gpu}: {job['model']}/{job['dataset']} (exit {code})", flush=True)
                del active[gpu]
                if code != 0 and fail_fast:
                    halted = True
                save()
            if halted and pending:
                while pending:
                    _, job = pending.popleft()
                    job["status"] = "skipped_after_failure"
                save()
            for gpu in gpus:
                if not pending or halted:
                    break
                if gpu in active:
                    continue
                index, job = pending.popleft()
                argv, env = prepare_command(job, gpu, python)
                filename = f"{index:03d}_{job['model']}_{job['dataset']}_gpu{gpu}.log"
                job.update(gpu=gpu, command=argv, log=str(run_dir / filename),
                           started_at=datetime.now().isoformat())
                log = (run_dir / filename).open("w", encoding="utf-8")
                try:
                    launch_options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
                    process = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log,
                                               stderr=subprocess.STDOUT, shell=False, **launch_options)
                except OSError as error:
                    log.close()
                    job.update(status="failed", error=str(error), returncode=-1,
                               ended_at=datetime.now().isoformat())
                    print(f"[FAILED TO START] {job['model']}/{job['dataset']}: {error}", flush=True)
                    if fail_fast:
                        halted = True
                else:
                    job["status"] = "running"
                    active[gpu] = (process, log, job)
                    print(f"[START] GPU {gpu}: {job['model']}/{job['dataset']} -> {job['log']}", flush=True)
                save()
            if active:
                time.sleep(0.25)
    except KeyboardInterrupt:
        interrupted = True
        print("Stopping running experiments...", flush=True)
    finally:
        for process, log, job in active.values():
            stop_process(process)
            log.close()
            job.update(status="cancelled", returncode=process.returncode,
                       ended_at=datetime.now().isoformat())
        while pending:
            _, job = pending.popleft()
            job["status"] = "cancelled"
        save()
    successful = sum(job["status"] == "success" for job in jobs)
    print(f"Finished: {successful}/{len(jobs)} succeeded. Summary: {run_dir / 'summary.json'}", flush=True)
    return 130 if interrupted else (0 if successful == len(jobs) else 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", help="Model names or all; accepts spaces/commas")
    parser.add_argument("--datasets", nargs="+", help="Dataset names or all; accepts spaces/commas")
    parser.add_argument("--gpus", nargs="+", default=["0"], help="Physical GPU IDs, e.g. 0 or 0 1")
    parser.add_argument("--python", default=sys.executable, help="Training Python executable")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running or writing logs")
    parser.add_argument("--list", action="store_true", help="List models and supported datasets")
    parser.add_argument("--strict", action="store_true", help="Reject unsupported combinations instead of skipping")
    parser.add_argument("--fail-fast", action="store_true", help="Stop scheduling after failure; active jobs finish")
    args = parser.parse_args(argv)
    try:
        catalog = read_catalog(ROOT / "README.md")
        if args.list:
            for model, commands in catalog.items():
                print(f"{model}: {', '.join(commands)}")
            return 0
        if not args.models or not args.datasets:
            parser.error("--models and --datasets are required unless --list is used")
        models = resolve(args.models, catalog, "model")
        datasets = resolve(args.datasets, dict.fromkeys(d for commands in catalog.values() for d in commands), "dataset")
        raw_gpus = [part for value in args.gpus for part in value.split(",") if part]
        if not raw_gpus or any(not gpu.isdecimal() for gpu in raw_gpus):
            raise ValueError("--gpus must contain nonnegative integer physical GPU IDs")
        gpus = [str(int(gpu)) for gpu in raw_gpus]
        if len(set(gpus)) != len(gpus):
            raise ValueError("Duplicate GPU IDs are not allowed")
        jobs, skipped = build_jobs(catalog, models, datasets, args.strict)
        if skipped:
            print("Skipping unsupported combinations: " + ", ".join(skipped), flush=True)
        print(f"Queued {len(jobs)} experiments on GPUs {', '.join(gpus)} (one experiment per GPU).", flush=True)
        if args.dry_run:
            for i, job in enumerate(jobs, 1):
                # Preview GPU assignment is illustrative; real scheduling uses the next free card.
                gpu = gpus[(i - 1) % len(gpus)]
                command, _ = prepare_command(job, gpu, args.python)
                print(f"{i:03d} [{job['model']}/{job['dataset']}] GPU {gpu}: {display(command)}")
            return 0
        run_name = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
        return run_queue(jobs, gpus, args.python, ROOT / "runs/scheduler" / run_name, args.fail_fast)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
