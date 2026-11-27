"""One-click unified launcher for LeafCare AI (Auto-setup + REST API + Web Dashboard)."""

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "leafcare_model.joblib"
ALL_CROP_DATA_DIR = PROJECT_ROOT / "data" / "All_Crop_Diseases"
PV_RICE_DATA_DIR = PROJECT_ROOT / "data" / "PlantVillage_RiceLeaf"
REAL_DATA_DIR = PROJECT_ROOT / "data" / "Real_Plant_Diseases"
DEMO_DATA_DIR = PROJECT_ROOT / "data" / "demo_leaves"


def is_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex((host, port)) == 0


def ensure_model_ready() -> None:
    """Generate demo dataset and train model automatically if not yet built."""
    if MODEL_PATH.exists():
        return

    train_dir = next(
        (d for d in (ALL_CROP_DATA_DIR, PV_RICE_DATA_DIR, REAL_DATA_DIR, DEMO_DATA_DIR) if d.exists()),
        DEMO_DATA_DIR,
    )
    print(f"[LeafCare AI] First-time setup detected (model not found). Training on {train_dir}...")
    if train_dir == DEMO_DATA_DIR and not DEMO_DATA_DIR.exists():
        subprocess.run(
            [sys.executable, "scripts/run_pipeline.py", "generate-demo", "--samples-per-class", "80"],
            cwd=PROJECT_ROOT,
            check=True,
        )
    subprocess.run(
        [
            sys.executable,
            "scripts/run_pipeline.py",
            "train",
            "--data-dir",
            str(train_dir),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )


def wait_for_port(port: int, timeout_s: float = 20.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if is_port_in_use(port):
            return True
        time.sleep(0.3)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="One-click launcher for LeafCare AI")
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--ui-port", type=int, default=8501)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Verify environment & model readiness then exit")
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)
    ensure_model_ready()

    if args.check_only:
        print(f"[LeafCare AI] Ready. Model verified at: {MODEL_PATH}")
        return

    procs = []
    try:
        if is_port_in_use(args.api_port):
            print(f"[LeafCare AI] REST API already running on http://localhost:{args.api_port}")
        else:
            print(f"[LeafCare AI] Starting REST API on http://localhost:{args.api_port} ...")
            api_proc = subprocess.Popen([sys.executable, "api/server.py"], cwd=PROJECT_ROOT)
            procs.append(api_proc)

        if is_port_in_use(args.ui_port):
            print(f"[LeafCare AI] Web Dashboard already running on http://localhost:{args.ui_port}")
        else:
            print(f"[LeafCare AI] Starting Streamlit Web Dashboard on http://localhost:{args.ui_port} ...")
            ui_proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "streamlit",
                    "run",
                    "app/streamlit_app.py",
                    "--server.port",
                    str(args.ui_port),
                    "--server.headless",
                    "true",
                ],
                cwd=PROJECT_ROOT,
            )
            procs.append(ui_proc)

        if wait_for_port(args.ui_port, timeout_s=25.0):
            url = f"http://localhost:{args.ui_port}"
            print("\n========================================================")
            print("  LeafCare AI is LIVE!")
            print(f"  Web Dashboard : {url}")
            print(f"  REST API      : http://localhost:{args.api_port}/health")
            print("  Press Ctrl+C (or close this window) to stop services.")
            print("========================================================\n")
            if not args.no_browser:
                webbrowser.open(url)
        else:
            print("[LeafCare AI] Warning: Web UI took longer than expected to bind port.")

        while procs:
            for p in list(procs):
                ret = p.poll()
                if ret is not None:
                    procs.remove(p)
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[LeafCare AI] Shutting down services...")
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, signal.default_int_handler)
    main()
