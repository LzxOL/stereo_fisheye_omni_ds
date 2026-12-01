#!/usr/bin/env python3
"""Resume training and wait for GPU memory before changing the batch size.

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
import math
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
        pair = (int(bs_s), int(acc_s))
        if min(pair) < 1:
            raise ValueError("Batch size and accumulation must be positive")
        pairs.append(pair)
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


OOM = re.compile(r"^.*(?:OutOfMemoryError|CUDA out of memory).*$", re.MULTILINE | re.IGNORECASE)
MEMORY = r"(\d+(?:\.\d+)?)\s*(KiB|MiB|GiB|TiB)"


def memory_mib(pattern, line):
    match = re.search(pattern + MEMORY, line, re.IGNORECASE)
    if match:
        units = {"kib": 1 / 1024, "mib": 1, "gib": 1024, "tib": 1024**2}
        return float(match[1]) * units[match[2].lower()]
    return None


def classify_oom(line):
    """Infer memory pressure at failure time, before the process frees its VRAM."""
    total = memory_mib(r"total capacity of\s+", line)
    free = memory_mib(r"of which\s+", line)
    own = memory_mib(r"this process has\s+", line)
    requested = memory_mib(r"Tried to allocate\s+", line)
    if None in (total, free, own, requested):
        return "unknown", None, None
    external = max(0, total - free - own)
    retry_mib = math.ceil(min(own + requested + 1024, total - 512))
    if external >= 1024:
        return "external", retry_mib, external
    if own >= .9 * total and not re.search(MEMORY + r"\s+allowed\b", line, re.IGNORECASE):
        return "intrinsic", retry_mib, external
    return "unknown", retry_mib, external


def check_new_oom(log_path: Path, last_offset: int):
    if not log_path.exists():
        return None, 0
    size = log_path.stat().st_size
    if size < last_offset:
        last_offset = 0
    read_from = max(last_offset, size - 16384)
    with open(log_path, "rb") as f:
        f.seek(read_from)
        chunk = f.read().decode("utf-8", errors="ignore")
    matches = OOM.findall(chunk)
    return matches[-1] if matches else None, size


def free_memory_mib(gpu):
    """Use the physical device or UUID, independent of CUDA indexing inside train.py."""
    result = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    )
    return int(result.strip())


def main():
    parser = argparse.ArgumentParser(description="Unified OOM-aware OmniDS training watchdog")
    parser.add_argument("--stage", required=True, help="STAGE passed to launch script (e.g. M12_V2)")
    parser.add_argument("--run_name", required=True, help="Exact --name passed to train.py")
    parser.add_argument("--gpu", default="0", help="Physical GPU index or GPU UUID (default: 0)")
    parser.add_argument("--stop_after_epoch", type=int, default=15, help="Target epoch count (1-based)")
    parser.add_argument("--total_epochs", type=int, default=30, help="TOTAL_EPOCHS for OneCycleLR schedule")
    parser.add_argument("--ladder", default="2:2,1:4", help="bs:grad_accum; lower rungs require repeated intrinsic OOM")
    parser.add_argument("--intrinsic_oom_retries", type=int, default=2,
                        help="Consecutive intrinsic OOMs at one checkpoint before lowering batch")
    parser.add_argument("--min_free_mib", type=int, default=0,
                        help="Minimum free VRAM for the first rung, before each launch")
    parser.add_argument("--memory_poll_seconds", type=float, default=30.0,
                        help="Delay between free-VRAM checks")
    parser.add_argument("--poll_seconds", type=float, default=3.0, help="Polling interval in seconds")
    parser.add_argument("--script", default="./train_yinyang_v4_dav2.sh", help="Training launch script")
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent.parent), help="Project root")
    parser.add_argument("--train_log", default=None, help="Optional custom train log path")
    args = parser.parse_args()
    if (args.intrinsic_oom_retries < 2 or args.min_free_mib < 0
            or args.memory_poll_seconds <= 0 or args.poll_seconds <= 0):
        parser.error("Require at least 2 intrinsic OOMs, nonnegative VRAM and positive polling intervals")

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
    lock_fp = open(lock_path, "a+")
    try:
        fcntl.flock(lock_fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"Another watchdog is already holding {lock_path}; exiting.", file=sys.stderr)
        sys.exit(0)
    lock_fp.seek(0)
    lock_fp.truncate()
    lock_fp.write(f"{os.getpid()}\n")
    lock_fp.flush()

    def log(msg: str):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(wd_log, "a") as f:
            f.write(f"[{ts}] {msg}\n")

    cur_idx = 0
    intrinsic_failures = 0
    last_ckpt = latest_checkpoint(ckpt_dir, args.run_name)
    retry_free_mib = 0
    last_wait_log = -float("inf")
    child = None
    last_log_offset = train_log.stat().st_size if train_log.exists() else 0
    log(
        f"Unified watchdog started (pid={os.getpid()}) | stage={args.stage} "
        f"run={args.run_name} gpu={args.gpu} stop_after={args.stop_after_epoch} "
        f"ladder={ladder} min_free_mib={args.min_free_mib} train_log={train_log}"
    )

    while True:
        if target_ckpt.exists():
            log(f"Target reached ({target_ckpt}). Watchdog exiting.")
            break

        if (child is None or child.poll() is not None) and not is_train_running(args.run_name):
            time.sleep(1.0)
            if target_ckpt.exists():
                log(f"Target reached ({target_ckpt}). Watchdog exiting.")
                break
            if is_train_running(args.run_name):
                continue

            ckpt = latest_checkpoint(ckpt_dir, args.run_name)
            if ckpt != last_ckpt:
                intrinsic_failures = 0
                last_ckpt = ckpt
            oom, last_log_offset = check_new_oom(train_log, last_log_offset)
            if oom:
                cause, estimate, external = classify_oom(oom)
                if cause == "intrinsic":
                    intrinsic_failures += 1
                else:
                    intrinsic_failures = 0
                if cause == "external" and estimate is not None:
                    retry_free_mib = max(retry_free_mib, estimate)
                log(f"CUDA OOM type={cause} external_mib={external} "
                    f"intrinsic_count={intrinsic_failures} retry_free_mib={retry_free_mib}")
                if intrinsic_failures >= args.intrinsic_oom_retries and cur_idx + 1 < len(ladder):
                    cur_idx += 1
                    intrinsic_failures = 0
                    retry_free_mib = 0
                    log(f"Repeated intrinsic OOM; stepping down to bs={ladder[cur_idx][0]}, accum={ladder[cur_idx][1]}")
                elif cause == "unknown" or (cause == "intrinsic" and cur_idx + 1 == len(ladder)):
                    time.sleep(args.memory_poll_seconds)
            else:
                intrinsic_failures = 0

            bs, acc = ladder[cur_idx]
            min_free = max(args.min_free_mib if cur_idx == 0 else 0, retry_free_mib)
            if min_free:
                try:
                    free = free_memory_mib(args.gpu)
                    status = f"free={free} MiB, need={min_free} MiB"
                except (OSError, subprocess.SubprocessError, ValueError) as exc:
                    free = None
                    status = f"nvidia-smi unavailable ({type(exc).__name__})"
                if free is None or free < min_free:
                    now = time.monotonic()
                    if now - last_wait_log >= max(60., args.memory_poll_seconds):
                        log(f"Waiting for GPU memory ({status}); keeping bs={bs}, accum={acc}")
                        last_wait_log = now
                    time.sleep(args.memory_poll_seconds)
                    continue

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
                # Record the offset before launch so early OOM messages are visible.
                last_log_offset = lf.tell()
                child = subprocess.Popen(
                    ["bash", args.script],
                    cwd=str(root),
                    env=env,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            time.sleep(15.0)

        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
