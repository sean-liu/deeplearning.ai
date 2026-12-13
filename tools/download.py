def _export_deeplearning_lab():
    # Keep exporter names local when this script is pasted into a notebook.
    import json
    import os
    import tempfile
    import zipfile
    from pathlib import Path

    DOWNLOAD_ALL_LABS = True
    EXPORT_COMMENT = b"deeplearning.ai/tools/download.py"
    LAB_ZIP, WORKSPACE_ZIP = "lab.zip", "course_labs.zip"
    model_name = "Qwen2.5-Coder-1.5B-Instruct"
    weight_name = "model.safetensors"
    model = dict(
        repo_id=f"Qwen/{model_name}", revision="2e1fd397ee46e1388853d2af2c993145b0f1098a",
        filename=weight_name, size=3087467144,
        sha256="c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8",
    )

    def workspace_root(cwd, module):
        override = os.environ.get("LAB_WORKSPACE_ROOT")
        selected = (cwd / Path(override).expanduser()).resolve(strict=True) if override else None
        home = Path.home().resolve()
        for candidate in (cwd, *cwd.parents):
            git = candidate / ".git"
            if candidate in (home, candidate.parent) or git.exists() or git.is_symlink():
                if candidate != cwd and selected is None:
                    return module if module is not None and candidate in module.parents else None
                break
            marker = candidate / ".lab-workspace-root"
            if selected == candidate or (selected is None and not marker.is_symlink() and marker.is_file()):
                return candidate
        raise ValueError("Workspace root must be at or above the current directory, "
                         "below any home, system root, or Git checkout boundary.")

    def visible(path):
        return not path.name.startswith(".") and not path.is_symlink()

    def is_export(path, *, legacy=False):
        if path.suffix.lower() != ".zip":
            return False
        try:
            with zipfile.ZipFile(path) as archive:
                return archive.comment == EXPORT_COMMENT or (legacy and path.name in (LAB_ZIP, WORKSPACE_ZIP))
        except zipfile.BadZipFile:
            return False

    def raise_walk_error(error):
        raise error

    def report_large_file(path, size):
        size_mb = size / 1_000_000
        if size_mb <= 10:
            return
        suffix = path.suffix.lower()
        model_dirs = {"llm_model", "model", "models", "pretrained_model", "imagenet_base_model"}
        likely_model = (
            suffix in {".safetensors", ".gguf", ".onnx", ".pt", ".pth", ".ckpt", ".keras"}
            or path.name.lower().startswith(("pytorch_model", "variables.data-"))
            or (suffix in {".bin", ".h5", ".hdf5", ".mat"} and model_dirs.intersection(path.parts[:-1]))
        )
        if likely_model or size_mb > 100:
            label = "Possible model" if likely_model else "Large file"
            print(f"{label} kept in ZIP ({size_mb:.1f} MB): {path}")

    try:
        cwd = Path.cwd().resolve()
        sections = {"graded_labs", "ungraded_labs"}
        module = next((p.parent for p in (cwd, *cwd.parents) if p.name in sections), None)
        workspace = workspace_root(cwd, module) if DOWNLOAD_ALL_LABS else None
        root = workspace if workspace is not None else cwd
        name = WORKSPACE_ZIP if workspace is not None else LAB_ZIP
        names = [root.name] if root == module else [
            path.name for path in root.iterdir() if visible(path) and path.is_dir()
        ]
        if len(names) == 1 and not any(c in '<>:"/\\|?*' or ord(c) < 32 for c in names[0]):
            name = f"{names[0]}.zip"
        output = cwd / name
        if output.is_symlink() or (output.exists() and not (output.is_file() and is_export(output))):
            raise FileExistsError(f"Move the existing file or directory before exporting: {output}")
        with tempfile.TemporaryDirectory(dir=cwd, prefix=".download-") as scratch:
            temporary = Path(scratch) / "export.zip"
            temporary.touch(mode=0o600)
            with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.comment = EXPORT_COMMENT
                for directory, dirs, files in os.walk(root, onerror=raise_walk_error):
                    directory = Path(directory)
                    dirs[:] = [name for name in dirs if visible(directory / name)]
                    if directory.parts[-2:] == ("llm_model", model_name):
                        weight = directory / weight_name
                        if visible(weight) and weight.is_file():
                            marker = (directory / "model-weights.json").relative_to(root)
                            archive.writestr(marker.as_posix(), json.dumps(model, indent=2) + "\n")
                            files = [name for name in files if name not in (weight.name, marker.name)]
                            print(f"Skipped {weight.relative_to(root)}; saved {marker}")
                    for name in files:
                        path = directory / name
                        if path != output and visible(path) and path.is_file() and not is_export(path, legacy=True):
                            relative = path.relative_to(root)
                            archive.write(path, relative)
                            report_large_file(relative, archive.getinfo(relative.as_posix()).file_size)
            temporary.replace(output)
        if DOWNLOAD_ALL_LABS and workspace is None:
            print("Workspace root not identified. Set LAB_WORKSPACE_ROOT for a workspace export.")
        print(f"Created {output.name} from {root}")
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    _export_deeplearning_lab()
