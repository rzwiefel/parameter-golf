#!/usr/bin/env python3
from __future__ import annotations

import argparse
import dataclasses
import os
import re
import subprocess
import sys
from pathlib import Path


ROUNDTRIP_RE = re.compile(
    r"final_int8_zlib_roundtrip_exact\s+val_loss:(?P<val_loss>[0-9.]+)\s+val_bpb:(?P<val_bpb>[0-9.]+)"
)


@dataclasses.dataclass(frozen=True)
class BenchmarkConfig:
    name: str
    env: dict[str, str]
    note: str = ""


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def log_dir(base: Path, name: str) -> Path:
    return base / name


def parse_roundtrip_metrics(log_text: str) -> tuple[float, float]:
    matches = list(ROUNDTRIP_RE.finditer(log_text))
    if not matches:
        raise ValueError("No final_int8_zlib_roundtrip_exact line found in log")
    last = matches[-1]
    return float(last.group("val_loss")), float(last.group("val_bpb"))


def build_command(run_id: str) -> list[str]:
    return [sys.executable, "train_gpt_mlx.py"]


def benchmark_configs() -> dict[str, BenchmarkConfig]:
    base_env = {
        "LOCAL_SMOKE": "1",
        "ITERATIONS": "9999",
        "MAX_WALLCLOCK_SECONDS": "120",
        "TRAIN_LOG_EVERY": "25",
        "VAL_LOSS_EVERY": "50",
        "SCALAR_LR": "0.02",
    }
    return {
        "baseline": BenchmarkConfig(
            name="baseline",
            env={
                **base_env,
                "RUN_ID": "mlx_sweep_baseline",
            },
            note="Current local benchmark winner",
        ),
        "kv8": BenchmarkConfig(
            name="kv8",
            env={
                **base_env,
                "RUN_ID": "mlx_sweep_kv8",
                "NUM_KV_HEADS": "8",
            },
            note="Full KV heads",
        ),
        "d224": BenchmarkConfig(
            name="d224",
            env={
                **base_env,
                "RUN_ID": "mlx_sweep_d224",
                "NUM_LAYERS": "4",
                "MODEL_DIM": "224",
                "NUM_HEADS": "8",
                "NUM_KV_HEADS": "4",
            },
            note="Slightly narrower same-depth variant",
        ),
        "d256": BenchmarkConfig(
            name="d256",
            env={
                **base_env,
                "RUN_ID": "mlx_sweep_d256",
                "NUM_LAYERS": "3",
                "MODEL_DIM": "256",
                "NUM_HEADS": "8",
                "NUM_KV_HEADS": "4",
            },
            note="Shallower but wider",
        ),
        "d192": BenchmarkConfig(
            name="d192",
            env={
                **base_env,
                "RUN_ID": "mlx_sweep_d192",
                "NUM_LAYERS": "6",
                "MODEL_DIM": "192",
                "NUM_HEADS": "6",
                "NUM_KV_HEADS": "3",
            },
            note="More depth, lower width",
        ),
    }


def run_config(config: BenchmarkConfig, out_root: Path, dry_run: bool) -> dict[str, object]:
    out_root.mkdir(parents=True, exist_ok=True)
    run_dir = log_dir(out_root, config.name)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"

    env = os.environ.copy()
    env.update(config.env)

    cmd = build_command(config.env["RUN_ID"])
    if dry_run:
        return {
            "name": config.name,
            "run_id": config.env["RUN_ID"],
            "log_path": str(log_path),
            "dry_run": True,
            "cmd": cmd,
            "env": config.env,
            "note": config.note,
        }

    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.run(
            cmd,
            cwd=repo_root(),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )

    log_text = log_path.read_text(encoding="utf-8")
    val_loss, val_bpb = parse_roundtrip_metrics(log_text)
    return {
        "name": config.name,
        "run_id": config.env["RUN_ID"],
        "log_path": str(log_path),
        "returncode": proc.returncode,
        "val_loss": val_loss,
        "val_bpb": val_bpb,
        "note": config.note,
    }


def print_summary(results: list[dict[str, object]]) -> None:
    completed = [r for r in results if "val_bpb" in r]
    completed.sort(key=lambda r: float(r["val_bpb"]))

    print(f"{'name':<14} {'val_bpb':>10} {'val_loss':>10} {'rc':>4}  log")
    print("-" * 72)
    for result in completed:
        print(
            f"{result['name']:<14} "
            f"{float(result['val_bpb']):>10.8f} "
            f"{float(result['val_loss']):>10.8f} "
            f"{int(result['returncode']):>4}  "
            f"{result['log_path']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run named MLX benchmark configs and summarize final bpb.")
    parser.add_argument(
        "--config",
        action="append",
        help="Config name to run. May be repeated. Defaults to all built-in configs.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available config names and exit.",
    )
    parser.add_argument(
        "--out-dir",
        default="logs/mlx_sweeps",
        help="Directory for per-run logs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the commands and log paths without running benchmarks.",
    )
    args = parser.parse_args()

    configs = benchmark_configs()
    if args.list:
        for name in configs:
            print(name)
        return

    selected_names = args.config or list(configs.keys())
    selected: list[BenchmarkConfig] = []
    for name in selected_names:
        if name not in configs:
            raise SystemExit(f"Unknown config: {name}")
        selected.append(configs[name])

    out_root = Path(args.out_dir).expanduser().resolve()
    results: list[dict[str, object]] = []
    for config in selected:
        if args.dry_run:
            result = run_config(config, out_root, dry_run=True)
            print(f"{config.name}: {' '.join(result['cmd'])}")
            print(f"  log: {result['log_path']}")
            if config.note:
                print(f"  note: {config.note}")
        else:
            print(f"running {config.name} -> {config.env['RUN_ID']}")
            result = run_config(config, out_root, dry_run=False)
            if config.note:
                result["note"] = config.note
            print(
                f"done {config.name}: val_bpb={float(result['val_bpb']):.8f} "
                f"val_loss={float(result['val_loss']):.8f} log={result['log_path']}"
            )
        results.append(result)

    if not args.dry_run:
        print_summary(results)


if __name__ == "__main__":
    main()
