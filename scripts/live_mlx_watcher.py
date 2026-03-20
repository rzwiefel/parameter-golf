#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


POINT_RE = re.compile(
    r"step:(?P<step>\d+)/(?P<iters>\d+) "
    r"(?:(?:val_loss:(?P<val_loss>[0-9.]+) val_bpb:(?P<val_bpb>[0-9.]+) train_time:(?P<train_time>[0-9.]+)ms)|"
    r"(?:train_loss:(?P<train_loss>[0-9.]+) train_time:(?P<train_time2>[0-9.]+)ms))"
)


def parse_points(text: str):
    points: list[dict[str, float]] = []
    for match in POINT_RE.finditer(text):
        gd = match.groupdict()
        point: dict[str, float] = {"step": float(gd["step"])}
        if gd.get("val_bpb") is not None:
            point["val_bpb"] = float(gd["val_bpb"])
            point["train_time"] = float(gd["train_time"])
        elif gd.get("train_time2") is not None:
            point["train_time"] = float(gd["train_time2"])
        points.append(point)
    val_points = [p for p in points if "val_bpb" in p]
    return points, val_points


def render_png(log_path: Path, png_path: Path) -> dict[str, object]:
    text = log_path.read_text(encoding="utf-8")
    points, val_points = parse_points(text)
    steps = [int(p["step"]) for p in points if "train_time" in p]
    times = [float(p["train_time"]) for p in points if "train_time" in p]
    vsteps = [int(p["step"]) for p in val_points]
    vbpbs = [float(p["val_bpb"]) for p in val_points]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), dpi=150)
    fig.suptitle(f"Live MLX dashboard: {log_path.name}", fontsize=15)

    if vbpbs:
        best_idx = min(range(len(vbpbs)), key=lambda i: vbpbs[i])
        ax1.plot(vsteps, vbpbs, color="#0B6E99", linewidth=2.2, marker="o", markersize=3)
        ax1.scatter([vsteps[best_idx]], [vbpbs[best_idx]], color="#C1121F", s=48, zorder=5)
        ax1.annotate(f"best {vbpbs[best_idx]:.4f}", xy=(vsteps[best_idx], vbpbs[best_idx]), xytext=(8, 10), textcoords="offset points", fontsize=9)
        ax1.annotate(f"last {vbpbs[-1]:.4f}", xy=(vsteps[-1], vbpbs[-1]), xytext=(-72, 14), textcoords="offset points", fontsize=9)
        status = f"steps={points[-1]['step']:.0f} val_points={len(vbpbs)} last_bpb={vbpbs[-1]:.4f}"
    else:
        ax1.text(0.5, 0.5, "No validation points yet", ha="center", va="center", transform=ax1.transAxes)
        status = f"steps={points[-1]['step']:.0f} val_points=0"
    ax1.set_ylabel("val_bpb")
    ax1.grid(True, alpha=0.35)

    if times:
        ax2.plot(steps, times, color="#7A3E9D", linewidth=2.2, marker="o", markersize=3)
        ax2.annotate(f"last {times[-1]:.0f}ms", xy=(steps[-1], times[-1]), xytext=(-72, 14), textcoords="offset points", fontsize=9)
    else:
        ax2.text(0.5, 0.5, "No timing points yet", ha="center", va="center", transform=ax2.transAxes)
    ax2.set_xlabel("training step")
    ax2.set_ylabel("train_time_ms")
    ax2.grid(True, alpha=0.35)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)
    return {"status": status, "step_count": len(points), "val_count": len(vbpbs), "last_update": time.time()}


def render_html(out_dir: Path, log_path: Path, summary: dict[str, object]) -> Path:
    html_path = out_dir / "live_mlx_dashboard.html"
    png_name = "live_mlx_dashboard.png"
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta http-equiv="refresh" content="2" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MLX Live Dashboard</title>
  <style>
    body {{
      margin: 0;
      background: #0b0f14;
      color: #e7eef7;
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }}
    .wrap {{
      max-width: 1280px;
      margin: 0 auto;
      padding: 20px;
    }}
    .meta {{
      display: flex;
      gap: 18px;
      flex-wrap: wrap;
      margin: 0 0 16px;
      color: #9bb0c6;
      font-size: 14px;
    }}
    .card {{
      background: #111823;
      border: 1px solid #223041;
      border-radius: 14px;
      overflow: hidden;
      box-shadow: 0 12px 40px rgba(0,0,0,.28);
    }}
    img {{
      display: block;
      width: 100%;
      height: auto;
    }}
    .hint {{
      margin-top: 12px;
      color: #7c92aa;
      font-size: 13px;
    }}
    code {{
      color: #c7d7ea;
    }}
  </style>
</head>
<body>
  <div class=\"wrap\">
    <div class=\"meta\">
      <div>Log: <code>{log_path.name}</code></div>
      <div>{summary['status']}</div>
      <div>Updated: {time.strftime('%H:%M:%S', time.localtime(summary['last_update']))}</div>
    </div>
    <div class=\"card\">
      <img src=\"{png_name}?ts={int(summary['last_update'])}\" alt=\"Live plot\" />
    </div>
    <div class=\"hint\">This page reloads automatically every 2 seconds while the watcher rewrites the plot image.</div>
  </div>
</body>
</html>"""
    html_path.write_text(html, encoding="utf-8")
    return html_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="logs/mlx_2gb_long.txt")
    parser.add_argument("--out-dir", default="logs/live_mlx_dashboard")
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()

    log_path = Path(args.log).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "live_mlx_dashboard.png"

    print(f"watching {log_path}")
    print(f"writing dashboard to {out_dir}")
    while True:
        if log_path.exists():
            summary = render_png(log_path, png_path)
            render_html(out_dir, log_path, summary)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
