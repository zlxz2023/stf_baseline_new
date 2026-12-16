"""Run all baseline configs with one active training process per GPU.

    python run_batch.py --gpus 0 1
    python run_batch.py --gpus 0,1 --dry-run
"""
import argparse
from collections import deque
from pathlib import Path
import subprocess
import sys
import time

from run_baseline import DEFAULT_SEED, seed_value

ROOT = Path(__file__).resolve().parent


def show_status(gpu, config, status):
    task = f"{config.parent.name}/{config.stem}"
    print(f"[{time.strftime('%H:%M:%S')}] GPU {gpu} | {task} | {status}", flush=True)


def schedule(configs, gpus, seed=DEFAULT_SEED):
    pending = deque(configs)
    active = {}
    failed = []
    try:
        while pending or active:
            for gpu in gpus:
                if gpu in active:
                    process, config = active[gpu]
                    code = process.poll()
                    if code is None:
                        continue
                    del active[gpu]
                    status = "完成" if code == 0 else f"失败 (退出码 {code})"
                    show_status(gpu, config, status)
                    if code:
                        failed.append((config, code))
                if pending:
                    config = pending.popleft()
                    command = [sys.executable, "-u", str(ROOT / "run_baseline.py"),
                               "--config", str(config), "--device", f"cuda:{gpu}",
                               "--seed", str(seed)]
                    # Keep concurrent training output and progress bars off the terminal.
                    process = subprocess.Popen(
                        command, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                    )
                    active[gpu] = (process, config)
                    show_status(gpu, config, "开始")
            if active:
                time.sleep(0.2)
    finally:
        for process, _ in active.values():
            if process.poll() is None:
                process.terminate()
        for process, _ in active.values():
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", default=["0"],
                        help="Visible GPU indices, e.g. 0 1 or 0,1 (default 0)")
    parser.add_argument("--models", nargs="+", metavar="NAME",
                        help="Only run matching model directories, e.g. AGCRN HimNet")
    parser.add_argument("--datasets", nargs="+", metavar="NAME",
                        help="Only run matching config names, e.g. PEMS08 METR-LA KnowAir-BTHSA")
    parser.add_argument("--dry-run", action="store_true",
                        help="List queued configs without starting training or requiring CUDA")
    parser.add_argument("--seed", type=seed_value, default=DEFAULT_SEED,
                        help="Random seed for every task (default: %(default)s)")
    args = parser.parse_args()
    try:
        gpus = [int(item) for group in args.gpus for item in group.split(",")]
    except ValueError:
        parser.error("GPU indices must be integers")
    if min(gpus) < 0 or len(set(gpus)) != len(gpus):
        parser.error("GPU indices must be distinct and non-negative")

    configs = sorted(p for p in (ROOT / "configs").rglob("*")
                     if p.is_file() and p.suffix.lower() in {".yaml", ".yml"})
    if not configs:
        parser.error("No YAML files found under configs/")
    models = {name.casefold() for name in args.models or []}
    datasets = {name.casefold() for name in args.datasets or []}
    unknown_models = models - {path.parent.name.casefold() for path in configs}
    unknown_datasets = datasets - {path.stem.casefold() for path in configs}
    if unknown_models:
        parser.error("Unknown models: " + ", ".join(sorted(unknown_models)))
    if unknown_datasets:
        parser.error("Unknown datasets: " + ", ".join(sorted(unknown_datasets)))
    configs = [
        path for path in configs
        if (not models or path.parent.name.casefold() in models)
        and (not datasets or path.stem.casefold() in datasets)
    ]
    if not configs:
        parser.error("No YAML configs match the selected models and datasets")
    if args.dry_run:
        print(f"{len(configs)} tasks, GPUs {gpus}, seed {args.seed}")
        for config in configs:
            print(config.relative_to(ROOT))
        return 0

    import torch
    count = torch.cuda.device_count()
    if any(gpu >= count for gpu in gpus):
        parser.error(f"Requested GPUs {gpus}, but only {count} CUDA devices are visible")
    try:
        failed = schedule(configs, gpus, args.seed)
    except KeyboardInterrupt:
        return 130
    for config, code in failed:
        print(f"{config.relative_to(ROOT)} exited with code {code}", file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
