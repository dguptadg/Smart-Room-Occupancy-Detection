"""Install the inference environment into this unpacked directory."""
from pathlib import Path
import platform
import subprocess
import sys
import venv


ROOT = Path(__file__).resolve().parent


def main():
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Run this setup with 64-bit Python 3.12.")
    if sys.maxsize <= 2**32:
        raise SystemExit("Run this setup with 64-bit Python 3.12.")
    environment = ROOT / ".venv"
    venv.EnvBuilder(with_pip=True).create(environment)
    python = environment / ("Scripts/python.exe" if platform.system() == "Windows" else "bin/python")
    torch_args = ["torch==2.12.0"]
    if platform.system() in {"Windows", "Linux"} and platform.machine().lower() in {"x86_64", "amd64"}:
        torch_args += ["--index-url", "https://download.pytorch.org/whl/cpu"]
    subprocess.run([str(python), "-m", "pip", "install", *torch_args], cwd=ROOT, check=True)
    subprocess.run([str(python), "-m", "pip", "install", "-r", "requirements.txt"], cwd=ROOT, check=True)
    subprocess.run([str(python), "-m", "silf", "self-test"], cwd=ROOT, check=True)
    print(f"Setup complete. Run Silf commands with {python}")


if __name__ == "__main__":
    main()
