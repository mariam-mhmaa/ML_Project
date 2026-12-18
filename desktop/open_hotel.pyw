"""Use the existing local project with Microsoft Edge's application window."""
import os
import sys
import socket
import subprocess
import time
import ctypes
from pathlib import Path
from threading import Thread

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

def launch():
    import uvicorn
    from main import app
    edge = next((p for p in (Path(os.environ[key]) / "Microsoft/Edge/Application/msedge.exe"
                            for key in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")
                            if key in os.environ) if p.exists()), None)
    if edge is None:
        raise RuntimeError("Microsoft Edge is unavailable. Open City Hotel - Browser.cmd instead.")
    profile = Path(os.environ["LOCALAPPDATA"]) / "City Hotel" / "EdgeProfile"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        url = "http://127.0.0.1:%d/" % sock.getsockname()[1]
        config = uvicorn.Config(app, log_config=None, access_log=False)
        server = uvicorn.Server(config)
        worker = Thread(target=server.run, kwargs={"sockets":[sock]}, daemon=True)
        worker.start()
        while worker.is_alive() and not server.started:
            time.sleep(.1)
        if not server.started or len(app.state.models)!=2:
            raise RuntimeError("Check the saved models in artifacts/gui.")
        try:
            if "--check" in sys.argv:
                from urllib.request import urlopen
                print(urlopen(url+"api/status").read(),flush=True)
                return
            # One separate local browser profile per open window.
            import tempfile
            with tempfile.TemporaryDirectory(dir=profile.parent, prefix="HotelWindow-",ignore_cleanup_errors=True) as folder:
                subprocess.run([str(edge),"--app="+url,"--user-data-dir="+folder,"--no-first-run",
                                "--no-default-browser-check","--disable-background-mode"],check=True)
        finally:
            server.should_exit = True
            worker.join(timeout=6)

if __name__ == "__main__":
    try:
        (Path(os.environ["LOCALAPPDATA"])/"City Hotel").mkdir(exist_ok=True)
        launch()
    except Exception as error:
        if "--check" in sys.argv:
            raise
        ctypes.windll.user32.MessageBoxW(0,str(error),"City Hotel",16)
