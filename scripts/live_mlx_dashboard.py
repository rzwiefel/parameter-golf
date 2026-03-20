#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


POINT_RE = re.compile(
    r"step:(?P<step>\d+)/(?P<iters>\d+) "
    r"(?:(?:val_loss:(?P<val_loss>[0-9.]+) val_bpb:(?P<val_bpb>[0-9.]+) train_time:(?P<train_time>[0-9.]+)ms)|"
    r"(?:train_loss:(?P<train_loss>[0-9.]+) train_time:(?P<train_time2>[0-9.]+)ms))"
)


def parse_points(text: str) -> dict[str, object]:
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
    return {
        "points": points,
        "val_points": val_points,
        "count": len(points),
        "val_count": len(val_points),
    }


def render_plot(log_path: Path) -> bytes:
    text = log_path.read_text(encoding="utf-8")
    parsed = parse_points(text)
    val_points = parsed["val_points"]
    train_points = parsed["points"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), dpi=150, sharex=False)
    fig.suptitle(f"Live MLX training dashboard: {log_path.name}", fontsize=15)

    if val_points:
        vsteps = [int(p["step"]) for p in val_points]
        vbpbs = [float(p["val_bpb"]) for p in val_points]
        best_idx = min(range(len(vbpbs)), key=lambda i: vbpbs[i])
        ax1.plot(vsteps, vbpbs, color="#0B6E99", linewidth=2.2, marker="o", markersize=3)
        ax1.scatter([vsteps[best_idx]], [vbpbs[best_idx]], color="#C1121F", s=48, zorder=5)
        ax1.annotate(
            f"best {vbpbs[best_idx]:.4f} @ {vsteps[best_idx]}",
            xy=(vsteps[best_idx], vbpbs[best_idx]),
            xytext=(10, 10),
            textcoords="offset points",
            fontsize=9,
        )
        ax1.annotate(
            f"last {vbpbs[-1]:.4f}",
            xy=(vsteps[-1], vbpbs[-1]),
            xytext=(-72, 14),
            textcoords="offset points",
            fontsize=9,
        )
    else:
        ax1.text(0.5, 0.5, "No validation points yet", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_ylabel("val_bpb")
    ax1.grid(True, alpha=0.35)

    tsteps = [int(p["step"]) for p in train_points if "train_time" in p]
    ttimes = [float(p["train_time"]) for p in train_points if "train_time" in p]
    if tsteps:
        ax2.plot(tsteps, ttimes, color="#7A3E9D", linewidth=2.2, marker="o", markersize=3)
        ax2.annotate(
            f"last {ttimes[-1]:.0f}ms",
            xy=(tsteps[-1], ttimes[-1]),
            xytext=(-72, 14),
            textcoords="offset points",
            fontsize=9,
        )
    else:
        ax2.text(0.5, 0.5, "No timing points yet", ha="center", va="center", transform=ax2.transAxes)
    ax2.set_xlabel("training step")
    ax2.set_ylabel("train_time_ms")
    ax2.grid(True, alpha=0.35)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    from io import BytesIO

    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def build_html(log_name: str) -> str:
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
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
      <div>Log: <code>{log_name}</code></div>
      <div>Auto-refresh: 5s</div>
      <div id=\"status\">loading...</div>
    </div>
    <div class=\"card\">
      <img id=\"plot\" src=\"/plot.png\" alt=\"Live plot\" />
    </div>
    <div class=\"hint\">This page listens for live updates from the server and refreshes the PNG immediately when the log changes.</div>
  </div>
  <script>
    const status = document.getElementById('status');
    const plot = document.getElementById('plot');
    const source = new EventSource('/events');
    source.onmessage = (event) => {{
      const data = JSON.parse(event.data);
      status.textContent =
        `points=${{data.count}} val_points=${{data.val_count}} updated=${{new Date(data.updated * 1000).toLocaleTimeString()}}`;
      plot.src = '/plot.png?ts=' + data.updated;
    }};
    source.onerror = () => {{
      status.textContent = 'waiting for server updates...';
    }};
  </script>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="logs/mlx_2gb_long.txt", help="Training log to watch")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    log_path = Path(args.log).expanduser().resolve()
    if not log_path.is_file():
        raise FileNotFoundError(log_path)

    state = {"lock": threading.Lock(), "log_path": log_path}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/":
                html = build_html(log_path.name).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(html)
                return
            if path == "/data.json":
                text = log_path.read_text(encoding="utf-8")
                data = parse_points(text)
                payload = {
                    "count": data["count"],
                    "val_count": data["val_count"],
                    "updated": log_path.stat().st_mtime,
                }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                last_seen = None
                try:
                    while True:
                        stat = log_path.stat()
                        if last_seen != stat.st_mtime:
                            text = log_path.read_text(encoding="utf-8")
                            data = parse_points(text)
                            payload = {
                                "count": data["count"],
                                "val_count": data["val_count"],
                                "updated": stat.st_mtime,
                            }
                            msg = f"data: {json.dumps(payload)}\\n\\n".encode("utf-8")
                            self.wfile.write(msg)
                            self.wfile.flush()
                            last_seen = stat.st_mtime
                        time.sleep(1.0)
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception:
                    return
                return
            if path == "/plot.png":
                png = render_plot(log_path)
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(png)))
                self.end_headers()
                self.wfile.write(png)
                return
            self.send_error(404)

        def log_message(self, fmt: str, *args):  # noqa: A003
            return

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Serving {log_path} on http://127.0.0.1:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
