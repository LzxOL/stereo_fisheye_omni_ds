#!/usr/bin/env python3
"""Unified training watchdog with file-locking, OOM step-down, and checkpoint resume.

Usage example:
  nohup /opt/pdf-omni-venv/bin/python -u tools/train_watchdog.py \
    --stage M12_V2 \
    --run_name omnids_yinyang_v4_dav2_a2_m12v2_smoothl1_bs4_20261128 \
    --gpu 1 --stop_after_epoch 15 --ladder 2:2,1:4 \
    >/dev/null 2>&1 &
"""
import argparse
import fcntl
import glob
import os
import re
import subprocess
import sys
import time
from pathlib import Path


def parse_ladder(spec: str):
    pairs = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        bs_s, acc_s = item.split(":", 1)
        pairs.append((int(bs_s), int(acc_s)))
    if not pairs:
        raise ValueError(f"Invalid --ladder specification: {spec!r}")
    return pairs


def is_train_running(run_name: str) -> bool:
    pattern = rf"train\.py.*--name {re.escape(run_name)}(\s|$)"
    res = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    return res.returncode == 0


def latest_checkpoint(ckpt_dir: Path, run_name: str):
    files = glob.glob(str(ckpt_dir / f"{run_name}_e*.pth"))
    if not files:
        return None

    def ep_num(p: str) -> int:
        m = re.search(r"_e(\d+)\.pth$", p)
        return int(m.group(1)) if m else -1

    files.sort(key=ep_num)
    return files[-1]


def check_new_oom(log_path: Path, last_offset: int):
    if not log_path.exists():
        return False, 0
    size = log_path.stat().st_size
    if size < last_offset:
        last_offset = 0
    read_from = max(last_offset, size - 16384)
    with open(log_path, "rb") as f:
        f.seek(read_from)
        chunk = f.read().decode("utf-8", errors="ignore")
    saw = ("OutOfMemoryError" in chunk) or ("CUDA out of memory" in chunk)
    return saw, size


def main():
    parser = argparse.ArgumentParser(description="Unified OOM-aware OmniDS training watchdog")
    parser.add_argument("--stage", required=True, help="STAGE passed to launch script (e.g. M12_V2)")
    parser.add_argument("--run_name", required=True, help="Exact --name passed to train.py")
    parser.add_argument("--gpu", default="0", help="GPU_ID (default: 0)")
    parser.add_argument("--stop_after_epoch", type=int, default=15, help="Target epoch count (1-based)")
    parser.add_argument("--total_epochs", type=int, default=30, help="TOTAL_EPOCHS for OneCycleLR schedule")
    parser.add_argument("--ladder", default="2:2,1:4", help="bs:grad_accum fallback ladder (default: 2:2,1:4)")
    parser.add_argument("--poll_seconds", type=float, default=3.0, help="Polling interval in seconds")
    parser.add_argument("--script", default="./train_yinyang_v4_dav2.sh", help="Training launch script")
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent.parent), help="Project root")
    parser.add_argument("--train_log", default=None, help="Optional custom train log path")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    ckpt_dir = root / "checkpoints" / args.run_name
    log_dir = root / "logs" / "watchdogs"
    log_dir.mkdir(parents=True, exist_ok=True)

    lock_path = log_dir / f"{args.run_name}.lock"
    wd_log = log_dir / f"{args.run_name}.watchdog.log"
    train_log = Path(args.train_log) if args.train_log else (log_dir / f"{args.run_name}.train.log")
    target_ckpt = ckpt_dir / f"{args.run_name}_e{args.stop_after_epoch - 1}.pth"
    ladder = parse_ladder(args.ladder)

    # Single-instance lock per run_name so duplicate watchdogs can never spawn concurrently.
    lock_fp = open(lock_path, "w")
    try:
        fcntl.flock(lock_fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"Another watchdog is already holding {lock_path}; exiting.", file=sys.stderr)
        sys.exit(0)
    lock_fp.write(f"{os.getpid()}\n")
    lock_fp.flush()

    def log(msg: str):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(wd_log, "a") as f:
            f.write(f"[{ts}] {msg}\n")

    cur_idx = 0
    last_log_offset = train_log.stat().st_size if train_log.exists() else 0
    log(
        f"Unified watchdog started (pid={os.getpid()}) | stage={args.stage} "
        f"run={args.run_name} gpu={args.gpu} stop_after={args.stop_after_epoch} "
        f"ladder={ladder} train_log={train_log}"
    )

    while True:
        if target_ckpt.exists():
            log(f"Target reached ({target_ckpt}). Watchdog exiting.")
            break

        if not is_train_running(args.run_name):
            time.sleep(1.0)
            if target_ckpt.exists():
                log(f"Target reached ({target_ckpt}). Watchdog exiting.")
                break
            if is_train_running(args.run_name):
                continue

            oom, last_log_offset = check_new_oom(train_log, last_log_offset)
            if oom and cur_idx + 1 < len(ladder):
                cur_idx += 1
                log(f"Detected new OOM! Stepping down to bs={ladder[cur_idx][0]}, accum={ladder[cur_idx][1]}")

            bs, acc = ladder[cur_idx]
            ckpt = latest_checkpoint(ckpt_dir, args.run_name)
            env = os.environ.copy()
            env.update({
                "STAGE": args.stage,
                "GPU_ID": str(args.gpu),
                "BATCH_SIZE": str(bs),
                "GRAD_ACCUM": str(acc),
                "TOTAL_EPOCHS": str(args.total_epochs),
                "STOP_AFTER_EPOCH": str(args.stop_after_epoch),
                "RUN_NAME": args.run_name,
            })
            if ckpt:
                env["RESTORE_CKPT"] = ckpt
            else:
                env.pop("RESTORE_CKPT", None)

            log(f"Launching/Resuming {args.run_name} (bs={bs}, accum={acc}, restore={ckpt})")
            with open(train_log, "a") as lf:
                subprocess.Popen(
                    ["bash", args.script],
                    cwd=str(root),
                    env=env,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            last_log_offset = train_log.stat().st_size if train_log.exists() else 0
            time.sleep(15.0)

        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
