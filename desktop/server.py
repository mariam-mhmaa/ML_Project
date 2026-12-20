"""Private loopback listener for a single desktop window."""
import socket
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import uvicorn
from main import app

with socket.socket() as listener:
    listener.bind(("127.0.0.1",0))
    listener.listen()
    print(listener.getsockname()[1], flush=True)
    uvicorn.Server(uvicorn.Config(app,access_log=False)).run(sockets=[listener])
