"""Strata RDNA3 Web Control Center launcher (invoked by Strata.exe).

- Default: launches the resident Web Control Center on http://127.0.0.1:18993/ and opens the browser.
  If it is already running, simply opens the browser tab to the live Web UI.
- Set STRATA_CLASSIC_GUI=1 to open the legacy Tkinter desktop manager (`manager_classic.py`).
"""

import os
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    if os.environ.get("STRATA_CLASSIC_GUI") == "1":
        return subprocess.call([sys.executable, "-B", "-X", "utf8", str(ROOT / "manager_classic.py"), *sys.argv[1:]])

    import web_hub

    if "--check" in sys.argv:
        # Lightweight self-check used by installation smoke tests
        _ = web_hub.HUB.list_models()
        return 0

    if web_hub.hub_is_alive():
        webbrowser.open(f"http://{web_hub.HUB_HOST}:{web_hub.HUB_PORT}/")
        return 0

    return web_hub.serve_forever(open_browser=True)


if __name__ == "__main__":
    raise SystemExit(main())
