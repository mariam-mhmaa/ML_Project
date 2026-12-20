"""Build from repo root with the prepared ML environment and WebView2 SDK."""
import sys, shutil, zipfile, subprocess, os
from pathlib import Path
from PIL import Image, ImageDraw
dst=Path("City Hotel")
base=dst/"runtime"
app=base/"hotel"
def copy(src,out):
    src=Path(src)
    if src.is_dir():
        shutil.copytree(src,out,dirs_exist_ok=True,ignore=shutil.ignore_patterns("__pycache__","*.pyc",".venv","*.zip","*.joblib.tmp"))
    else:
        out.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,out)
for name in ("DLLs","Lib","python.exe","python313.dll","python3.dll","LICENSE.txt","vcruntime140.dll","vcruntime140_1.dll"):
    copy(Path(sys.base_prefix)/name,base/name)
copy(Path(sys.prefix)/"Lib/site-packages",base/"Lib/site-packages")
for name in ("gui","main.py","prepare_gui.py","src","outputs/figures","outputs/supervised_comparison",
             "outputs/clustering/completion/figures","outputs/clustering/completion/index.html",
             "outputs/clustering/completion/freeze.json","docs/clustering/completion_report.md",
             "artifacts/gui","artifacts/clustering/completion"):
    copy(name,app/name)
copy("desktop/server.py",app/"server.py")
print("Runtime ready",flush=True)
with zipfile.ZipFile(".python-runtime/webview.zip") as sdk:
    for name in sdk.namelist():
        if name in ("lib/net462/Microsoft.Web.WebView2.Core.dll","lib/net462/Microsoft.Web.WebView2.WinForms.dll","runtimes/win-x64/native/WebView2Loader.dll","LICENSE.txt"):
            (dst/Path(name).name).write_bytes(sdk.read(name))
icon=Image.new("RGBA",(256,256))
pen=ImageDraw.Draw(icon)
pen.rounded_rectangle((0,0,255,255),54,fill="#3a2119")
pen.pieslice((39,72,217,250),180,360,fill="#d2e2ec")
pen.rounded_rectangle((25,172,231,187),7,fill="#ebcdb7")
pen.rounded_rectangle((110,50,146,64),6,fill="#ebcdb7")
pen.arc((58,92,198,232),205,251,fill="white",width=7)
icon.save(base/"bell.ico")
subprocess.run([str(Path(os.environ['WINDIR'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'),'/nologo','/target:winexe','/platform:x64','/win32icon:'+str(base/'bell.ico'),'/out:'+str(dst/'City Hotel.exe'),'/r:System.Windows.Forms.dll','/r:System.Drawing.dll',*['/r:'+str(x) for x in dst.glob('Microsoft.Web*.dll')],str(Path('desktop/Hotel.cs').resolve())],check=True)
