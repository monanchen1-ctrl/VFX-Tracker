"""Install pinned inference packages into the project virtual environment."""

from importlib import metadata
import json
from pathlib import Path
from shutil import copyfileobj
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile


SOURCES = {
    "SAM-2": ("facebookresearch/sam2", "2b90b9f5ceec907a1c18123530e92e794ad901a4"),
    "cotracker": ("facebookresearch/co-tracker", "82e02e8029753ad4ef13cf06be7f4fc5facdda4d"),
    "matanyone2": ("pq-yang/MatAnyone2", "0079197acd6d16a741f71558809c06c586c579e0"),
}
CACHE = Path(__file__).resolve().parents[1] / ".cache"


def installed_from(name, revision):
    try:
        distribution = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return False
    origin = json.loads(distribution.read_text("direct_url.json") or "{}")
    return revision in origin.get("url", "") or revision == origin.get("vcs_info", {}).get(
        "commit_id"
    )


def install(source):
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", str(source)],
        check=True,
    )


def install_matanyone(url, revision):
    with TemporaryDirectory(dir=CACHE) as folder:
        archive = Path(folder) / "source.zip"
        with urlopen(url, timeout=60) as response, archive.open("wb") as stream:
            copyfileobj(response, stream)
        with ZipFile(archive) as source:
            source.extractall(folder)
        project = Path(folder) / f"MatAnyone2-{revision}"
        manifest = project / "pyproject.toml"
        contents = manifest.read_text(encoding="utf-8")
        # The package already includes config. The duplicate causes Hatchling to reject the wheel.
        contents = contents.replace('"matanyone2/config" = "matanyone2/config"\n', "")
        manifest.write_text(contents, encoding="utf-8")
        install(project)


def main():
    CACHE.mkdir(exist_ok=True)
    for name, (repo, revision) in SOURCES.items():
        if installed_from(name, revision):
            print(f"{name} {revision[:8]} already installed", flush=True)
            continue
        url = f"https://codeload.github.com/{repo}/zip/{revision}"
        print(f"Installing {name} {revision[:8]} from {url}", flush=True)
        if name == "matanyone2":
            install_matanyone(url, revision)
        else:
            install(url)


if __name__ == "__main__":
    main()
