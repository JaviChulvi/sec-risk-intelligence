"""Build the Lambda zip: the hosted handler, the UI assets and the code they import."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def members() -> list[Path]:
    files = [ROOT / "cloud" / "__init__.py", ROOT / "cloud" / "app.py"]
    files += [p for p in (ROOT / "news-calibration").iterdir() if p.suffix in {".py", ".html", ".js", ".css"}]
    files += [
        p
        for p in (ROOT / "src").rglob("*.py")
        if not {"tests", "edgar-crawler", "__pycache__"} & set(p.relative_to(ROOT).parts)
    ]
    files += (ROOT / "output" / "annual_risk_transitions" / "mag7_pilot").rglob("*_factor_index.json")
    return sorted(files)


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "cloud" / "build" / "calibration.zip")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as deps, zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        # requests is imported by shared modules and is not in the Lambda runtime.
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--target", deps, "requests"],
            check=True,
        )
        for path in sorted(Path(deps).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                archive.write(path, path.relative_to(deps).as_posix())
        for path in members():
            archive.write(path, path.relative_to(ROOT).as_posix())
    print(f"{target} · {target.stat().st_size // 1024} KB · {len(members())} archivos")
