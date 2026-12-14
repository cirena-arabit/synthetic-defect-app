r"""
run_app.py - start the Synthetic Defect Generator web app on this computer.

  .venv\Scripts\python run_app.py            # opens http://127.0.0.1:8000
  .venv\Scripts\python run_app.py --port 8080 --no-browser

Only this computer can reach it (it listens on 127.0.0.1). Stop with Ctrl+C.
"""
import argparse
import threading
import webbrowser

import uvicorn

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    url = f"http://127.0.0.1:{a.port}"
    if not a.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"Synthetic Defect Generator: {url}   (Ctrl+C to stop)")
    uvicorn.run("app.web.server:app", host="127.0.0.1", port=a.port, log_level="warning")
