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

# --- Open the hotel in its own window ---
def launch():
    import uvicorn
    from main import app
    #We look for Microsoft Edge so we can open the GUI in its own window
    edge = next((p for p in (Path(os.environ[key]) / "Microsoft/Edge/Application/msedge.exe"
                            for key in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")
                            if key in os.environ) if p.exists()), None)
    if edge is None:
        raise RuntimeError("Microsoft Edge is unavailable. Open City Hotel - Browser.cmd instead.")
    profile = Path(os.environ["LOCALAPPDATA"]) / "City Hotel" / "EdgeProfile"
    with socket.socket() as sock:
        # --- Choose a free port for this window ---
        #Port 0 lets Windows choose a free port for this desktop session
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        url = "http://127.0.0.1:%d/" % sock.getsockname()[1]
        config = uvicorn.Config(app, log_config=None, access_log=False)
        server = uvicorn.Server(config)
        # --- Start the server in the background ---
        #We run the server in the background while the desktop window is open
        worker = Thread(target=server.run, kwargs={"sockets":[sock]}, daemon=True)
        worker.start()
        while worker.is_alive() and not server.started:
            time.sleep(.1)
        #We wait for the server and both prediction models before showing the form
        if not server.started or len(app.state.models)!=2:
            raise RuntimeError("Check the saved models in artifacts/gui.")
        try:
            # --- Check the app without opening Edge ---
            #With --check we only ask the server for its status
            if "--check" in sys.argv:
                from urllib.request import urlopen
                print(urlopen(url+"api/status").read(),flush=True)
                return
            # One separate local browser profile per open window.
            import tempfile
            # --- Open Edge with a separate profile ---
            #We give this window a temporary Edge profile so it can close separately from other windows
            with tempfile.TemporaryDirectory(dir=profile.parent, prefix="HotelWindow-",ignore_cleanup_errors=True) as folder:
                subprocess.run([str(edge),"--app="+url,"--user-data-dir="+folder,"--no-first-run",
                                "--no-default-browser-check","--disable-background-mode"],check=True)
        finally:
            # --- Stop the server when the window closes ---
            #When the window process ends we ask its own server to stop
            server.should_exit = True
            worker.join(timeout=6)

if __name__ == "__main__":
    try:
        (Path(os.environ["LOCALAPPDATA"])/"City Hotel").mkdir(exist_ok=True)
        launch()
    except Exception as error:
        if "--check" in sys.argv:
            raise
        #We show errors in a message box because the desktop version has no console
        ctypes.windll.user32.MessageBoxW(0,str(error),"City Hotel",16)
