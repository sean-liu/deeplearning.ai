import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


def restore_model(directory: Path) -> Path:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Select a regular model directory.")
    manifest = directory / "model-weights.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError(f"Model restore manifest is missing: {manifest}")

    record = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError("Model restore manifest must be a JSON object.")
    repo = record.get("repo_id")
    revision = record.get("revision")
    filename = record.get("filename")
    size = record.get("size")
    sha256 = record.get("sha256")
    if not isinstance(filename, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.safetensors", filename):
        raise ValueError("Model manifest has an invalid weight filename.")
    patterns = (
        (repo, r"[A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*"),
        (revision, r"[0-9a-f]{40}"),
        (sha256, r"[0-9a-f]{64}"),
    )
    if not all(isinstance(value, str) and re.fullmatch(pattern, value) for value, pattern in patterns):
        raise ValueError("Model manifest has an invalid repository, revision, or checksum.")
    if type(size) is not int or size <= 0:
        raise ValueError("Model manifest has an invalid file size.")

    destination = directory / filename
    if destination.is_symlink():
        raise FileExistsError(f"Model path is a symlink: {destination}")
    if destination.exists():
        if destination.is_file() and destination.stat().st_size == size:
            with destination.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == sha256:
                    print(f"Verified existing model: {destination}")
                    return destination
        raise FileExistsError(f"Move the existing file before restoring: {destination}")

    url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
    print(f"Downloading {repo}/{filename} ({size:,} bytes)", flush=True)
    digest = hashlib.sha256()
    with TemporaryDirectory(dir=directory, prefix=".restore-weights-") as temporary:
        partial = Path(temporary) / filename
        with urlopen(url, timeout=60) as response, partial.open("wb") as output:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                if output.tell() + len(block) > size:
                    raise ValueError("Download exceeded the model size in the manifest.")
                output.write(block)
                digest.update(block)
        if partial.stat().st_size != size or digest.hexdigest() != sha256:
            raise ValueError("Downloaded model does not match the recorded size and checksum.")
        os.link(partial, destination)
    print(f"Restored {destination}")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Restore model weights from an exported Lab manifest.")
    parser.add_argument("directory", type=Path, help="Model folder containing model-weights.json")
    args = parser.parse_args()
    try:
        restore_model(args.directory.expanduser())
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
