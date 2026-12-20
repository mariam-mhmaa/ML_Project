"""Optional Windows bootstrap. Never installs into global Python."""
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))


# --- Run a command with the current Python ---
def run(*args):
    subprocess.run([sys.executable, *args], check=True)


# --- Check the installed library versions ---
#We compare the installed version of each library to the version listed in requirements.txt
def dependencies_ready():
    for spec in (ROOT / "requirements.txt").read_text(encoding="utf-8-sig").splitlines():
        if not spec.strip() or spec.startswith("#"):
            continue
        name, version = spec.strip().split("==")
        try:
            if metadata.version(name) != version:
                return False
        except metadata.PackageNotFoundError:
            return False
    return True


# --- Set up Python for this project ---
def prepare():
    #We check the Python version and whether it is 64 bit before setting anything up
    if sys.version_info[:2] != (3, 13) or sys.maxsize <= 2**32:
        raise RuntimeError("Use 64-bit Python 3.13. Existing environments were left untouched.")
    #We look for a project environment that already works before creating another one
    env = next((p for p in (ROOT/".python-runtime/env", ROOT/".venv")
                if (p/"Scripts/python.exe").exists()), None)
    if env is None:
        env = ROOT/".venv"
        if env.exists() and any(env.iterdir()):
            raise RuntimeError("Existing .venv is incomplete. Use a clean project folder.")
        print("Creating a project-only Python environment...")
        run("-m", "venv", str(env))
    #We restart setup with the project's Python so installs stay inside the project
    if Path(sys.prefix).resolve() != env.resolve():
        subprocess.run([str(env/"Scripts/python.exe"), "-u", __file__, *sys.argv[1:]], check=True)
        return

    print("[1/4] Checking dependencies...")
    if not dependencies_ready():
        run("-m", "pip", "install", "-r", "requirements.txt")
    print("[2/4] Checking saved ADR and cancellation models...")
    from prepare_gui import STORE, fit
    # --- Prepare any missing prediction models ---
    for task in ("classification", "regression"):
        #We only train a model here if its saved file is missing
        if not (STORE/(task+".joblib")).is_file():
            print("First-time training can take several minutes. Keep this window open.")
            fit(task)

    print("[3/4] Checking saved clustering models...")
    from src.clustering.completion import load_descriptive_model
    # --- Check the saved K-Means and GMM models ---
    try:
        #We check both clustering models can be loaded before the demo
        for algorithm in ("kmeans", "gmm"):
            load_descriptive_model(algorithm)
    except (FileNotFoundError, ValueError):
        print("Restoring the team's approved configurations...")
        run("-m", "src.clustering.completion", "restore")

    print("[4/4] Verifying predictions with the saved pipelines...")
    import asyncio
    import runpy
    import main
    # --- Get an example booking ---
    #We use the same example booking as the GUI tests
    sample = runpy.run_path("tests/test_hotel_gui.py")["SAMPLE"]

    # --- Try a prediction before opening the GUI ---
    async def check():
        #We start the app's normal model loading steps and try one prediction
        async with main.lifespan(main.app):
            result = main.predict(sample)
            #We check both predictions and both group numbers came back
            if not {"adr", "canceled", "probability", "kmeans", "gmm"} <= result.keys():
                raise RuntimeError("Incomplete prediction. Check the artifacts folder.")
    asyncio.run(check())
    print("Setup complete. Both City Hotel launchers are ready.")
    # --- Open the app after setup ---
    #With --check we can verify setup without opening a window
    if "--check" not in sys.argv:
        main.open_browser() if main.running() else run("main.py")


if __name__ == "__main__":
    try:
        prepare()
    except Exception as exc:
        print("Setup stopped:", exc)
        print("Check the README, your Python version and the error above. No global packages were installed.")
        sys.exit(1)
