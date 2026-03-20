#!/usr/bin/env python3
"""Parameter Golf Training Dashboard"""

import os
import re
import time
import json
import threading
import queue
from pathlib import Path
from flask import Flask, Response, jsonify, request, send_from_directory

app = Flask(__name__, static_folder="static")

RECORDS_DIR = Path(__file__).parent.parent / "records"
LOGS_DIR = Path(__file__).parent.parent / "logs"
POLL_INTERVAL = 0.5  # seconds between file checks
SCAN_INTERVAL = 5.0  # seconds between new-run scans

# SSE subscriber queues
_subscribers = []
_subscribers_lock = threading.Lock()

# Cached run state: run_id -> {log_path, mtime, data}
_run_cache = {}
_cache_lock = threading.Lock()


# ── Log Parsing ──────────────────────────────────────────────────────────────

def parse_log(log_path: str) -> dict:
    result = {
        "metadata": {},
        "bpb_points": [],
        "train_loss_points": [],
        "warmup_total": 0,
        "status": "unknown",
        "last_step": 0,
        "total_steps": 0,
        "final_bpb": None,
        "final_val_bpb": None,
        "submission_size_bytes": None,
    }

    try:
        with open(log_path, "r", errors="replace") as f:
            lines = f.readlines()
    except Exception:
        return result

    for raw in lines:
        line = raw.strip()
        if not line:
            continue

        # ── validation step ──
        m = re.match(
            r"step:(\d+)/(\d+)\s+val_loss:([\d.]+)\s+val_bpb:([\d.]+)\s+train_time:(\d+)ms(?:\s+step_avg:([\d.]+)ms)?",
            line,
        )
        if m:
            result["bpb_points"].append(
                {
                    "step": int(m.group(1)),
                    "val_loss": float(m.group(3)),
                    "val_bpb": float(m.group(4)),
                    "train_time_ms": int(m.group(5)),
                }
            )
            result["last_step"] = int(m.group(1))
            result["total_steps"] = int(m.group(2))
            continue

        # ── training step ──
        m = re.match(
            r"step:(\d+)/(\d+)\s+train_loss:([\d.]+)\s+train_time:(\d+)ms(?:\s+step_avg:([\d.]+)ms)?",
            line,
        )
        if m:
            result["train_loss_points"].append(
                {
                    "step": int(m.group(1)),
                    "train_loss": float(m.group(3)),
                    "train_time_ms": int(m.group(4)),
                }
            )
            result["last_step"] = int(m.group(1))
            result["total_steps"] = int(m.group(2))
            continue

        # ── warmup steps ──
        m = re.match(r"warmup_step:(\d+)/(\d+)", line)
        if m:
            result["warmup_total"] = int(m.group(2))
            continue

        # ── final quantised roundtrip ──
        m = re.match(
            r"final_int8_zlib_roundtrip_exact\s+val_loss:([\d.]+)\s+val_bpb:([\d.]+)",
            line,
        )
        if m:
            result["final_val_bpb"] = float(m.group(2))
            result["status"] = "completed"
            continue

        # submission size
        m = re.match(r"Total submission size int8\+zlib:\s*(\d+)\s*bytes", line)
        if m:
            result["submission_size_bytes"] = int(m.group(1))
            continue

        # stopping
        if line.startswith("stopping_early"):
            result["status"] = "completed"
            continue

        # ── metadata key:value lines ──
        META_PREFIXES = (
            "model_params:", "world_size:", "train_batch_tokens:",
            "attention_mode:", "val_bpb:enabled", "train_loader:",
        )
        if any(line.startswith(p) for p in META_PREFIXES):
            for part in line.split():
                if ":" in part:
                    k, v = part.split(":", 1)
                    if k and v:
                        result["metadata"][k] = v

    # Infer running/idle if not completed
    if result["status"] != "completed":
        try:
            age = time.time() - os.path.getmtime(log_path)
            if age < 90:
                result["status"] = "running"
            elif result["bpb_points"] or result["train_loss_points"]:
                result["status"] = "idle"
        except OSError:
            pass

    return result


# ── Run Discovery ─────────────────────────────────────────────────────────────

def discover_runs() -> list[dict]:
    runs = []

    # Scan records/ directory (structured: {track}/{run}/train.log)
    if RECORDS_DIR.exists():
        for track_dir in sorted(RECORDS_DIR.iterdir()):
            if not track_dir.is_dir():
                continue
            for run_dir in sorted(track_dir.iterdir(), reverse=True):
                if not run_dir.is_dir():
                    continue
                log_file = run_dir / "train.log"
                if not log_file.exists():
                    continue
                submission = {}
                sub_file = run_dir / "submission.json"
                if sub_file.exists():
                    try:
                        with open(sub_file) as f:
                            submission = json.load(f)
                    except Exception:
                        pass
                runs.append(
                    {
                        "id": f"{track_dir.name}/{run_dir.name}",
                        "track": track_dir.name,
                        "name": run_dir.name,
                        "log_path": str(log_file),
                        "submission": submission,
                    }
                )

    # Scan logs/ directory (flat: *.txt files)
    if LOGS_DIR.exists():
        for log_file in sorted(LOGS_DIR.glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True):
            name = log_file.stem
            runs.append(
                {
                    "id": f"logs/{name}",
                    "track": "logs",
                    "name": name,
                    "log_path": str(log_file),
                    "submission": {},
                }
            )

    return runs


# ── Background Watcher ────────────────────────────────────────────────────────

def _broadcast(event: str, data: dict):
    msg = f"event: {event}\ndata: {json.dumps(data)}\n\n"
    dead = []
    with _subscribers_lock:
        for q in _subscribers:
            try:
                q.put_nowait(msg)
            except queue.Full:
                dead.append(q)
        for q in dead:
            _subscribers.remove(q)


def _watcher_thread():
    last_scan = 0
    known_ids: set[str] = set()

    while True:
        now = time.time()

        # Periodically re-scan for new runs
        if now - last_scan >= SCAN_INTERVAL:
            last_scan = now
            runs = discover_runs()
            with _cache_lock:
                for r in runs:
                    rid = r["id"]
                    if rid not in _run_cache:
                        _run_cache[rid] = {
                            "meta": r,
                            "mtime": -1,
                            "data": None,
                        }
                    if rid not in known_ids:
                        known_ids.add(rid)
                        _broadcast("new_run", {"id": rid, "track": r["track"], "name": r["name"]})

        # Check each known run for log changes
        with _cache_lock:
            items = list(_run_cache.items())

        for rid, entry in items:
            log_path = entry["meta"]["log_path"]
            try:
                mtime = os.path.getmtime(log_path)
            except OSError:
                continue
            if mtime == entry["mtime"]:
                continue

            # File changed — re-parse
            data = parse_log(log_path)
            with _cache_lock:
                _run_cache[rid]["mtime"] = mtime
                _run_cache[rid]["data"] = data

            _broadcast(
                "run_update",
                {
                    "id": rid,
                    "track": entry["meta"]["track"],
                    "name": entry["meta"]["name"],
                    "status": data["status"],
                    "last_step": data["last_step"],
                    "total_steps": data["total_steps"],
                    "latest_bpb": data["bpb_points"][-1]["val_bpb"] if data["bpb_points"] else None,
                    "best_bpb": min(p["val_bpb"] for p in data["bpb_points"]) if data["bpb_points"] else None,
                    "final_val_bpb": data["final_val_bpb"],
                    "bpb_points": data["bpb_points"],
                    "train_loss_points": data["train_loss_points"],
                    "metadata": data["metadata"],
                    "submission_size_bytes": data["submission_size_bytes"],
                },
            )

        time.sleep(POLL_INTERVAL)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/runs")
def api_runs():
    runs = discover_runs()
    result = []
    with _cache_lock:
        for r in runs:
            rid = r["id"]
            if rid not in _run_cache:
                _run_cache[rid] = {"meta": r, "mtime": -1, "data": None}
            entry = _run_cache[rid]
            if entry["data"] is None:
                entry["data"] = parse_log(r["log_path"])
                try:
                    entry["mtime"] = os.path.getmtime(r["log_path"])
                except OSError:
                    pass
            d = entry["data"]
            result.append(
                {
                    "id": rid,
                    "track": r["track"],
                    "name": r["name"],
                    "status": d["status"],
                    "last_step": d["last_step"],
                    "total_steps": d["total_steps"],
                    "latest_bpb": d["bpb_points"][-1]["val_bpb"] if d["bpb_points"] else None,
                    "best_bpb": min(p["val_bpb"] for p in d["bpb_points"]) if d["bpb_points"] else None,
                    "final_val_bpb": d["final_val_bpb"],
                    "submission": r["submission"],
                    "mtime": entry["mtime"] if entry["mtime"] != -1 else 0,
                }
            )
    return jsonify(result)


@app.route("/api/run/<path:run_id>")
def api_run(run_id):
    with _cache_lock:
        entry = _run_cache.get(run_id)
    if entry is None:
        # Try to find it
        for r in discover_runs():
            if r["id"] == run_id:
                data = parse_log(r["log_path"])
                with _cache_lock:
                    _run_cache[run_id] = {
                        "meta": r,
                        "mtime": os.path.getmtime(r["log_path"]),
                        "data": data,
                    }
                return jsonify({"id": run_id, **data, "submission": r["submission"]})
        return jsonify({"error": "not found"}), 404

    d = entry["data"] or {}
    return jsonify(
        {
            "id": run_id,
            "metadata": d.get("metadata", {}),
            "bpb_points": d.get("bpb_points", []),
            "train_loss_points": d.get("train_loss_points", []),
            "status": d.get("status", "unknown"),
            "last_step": d.get("last_step", 0),
            "total_steps": d.get("total_steps", 0),
            "final_val_bpb": d.get("final_val_bpb"),
            "submission_size_bytes": d.get("submission_size_bytes"),
            "submission": entry["meta"].get("submission", {}),
        }
    )


@app.route("/stream")
def stream():
    q = queue.Queue(maxsize=200)
    with _subscribers_lock:
        _subscribers.append(q)

    def generate():
        # Immediately send a heartbeat
        yield ": heartbeat\n\n"
        try:
            while True:
                try:
                    msg = q.get(timeout=15)
                    yield msg
                except queue.Empty:
                    yield ": heartbeat\n\n"
        except GeneratorExit:
            with _subscribers_lock:
                try:
                    _subscribers.remove(q)
                except ValueError:
                    pass

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Initial load
    for r in discover_runs():
        rid = r["id"]
        _run_cache[rid] = {"meta": r, "mtime": -1, "data": None}

    t = threading.Thread(target=_watcher_thread, daemon=True)
    t.start()

    print(f"\n  Parameter Golf Dashboard")
    print(f"  Watching: {RECORDS_DIR}")
    print(f"  Watching: {LOGS_DIR}")
    print(f"  Open http://localhost:5001\n")
    app.run(host="0.0.0.0", port=5001, debug=False, threaded=True)
