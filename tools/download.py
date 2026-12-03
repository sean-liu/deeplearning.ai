def _export_deeplearning_lab():
    # Keep exporter names local when this script is pasted into a notebook.
    import os
    import tempfile
    import zipfile
    from pathlib import Path

    DOWNLOAD_ALL_LABS = True
    EXPORT_COMMENT = b"deeplearning.ai/tools/download.py"
    LAB_ZIP, WORKSPACE_ZIP = "lab.zip", "course_labs.zip"
    LAB_SECTIONS = {"graded_labs", "ungraded_labs"}


    def workspace_root(cwd, module):
        override = os.environ.get("LAB_WORKSPACE_ROOT")
        selected = (cwd / Path(override).expanduser()).resolve(strict=True) if override else None
        home = Path.home().resolve()
        detected = None
        for candidate in (cwd, *cwd.parents):
            git = candidate / ".git"
            if candidate in (home, candidate.parent) or git.exists() or git.is_symlink():
                if candidate == cwd or selected is not None:
                    break
                return detected
            if selected == candidate:
                return candidate
            if selected is not None:
                continue
            marker = candidate / ".lab-workspace-root"
            if not marker.is_symlink() and marker.is_file():
                return candidate
            if candidate == module:
                detected = candidate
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


    def write_archive(root, output):
        if output.is_symlink() or (output.exists() and not (output.is_file() and is_export(output))):
            raise FileExistsError(f"Move the existing file or directory before exporting: {output}")

        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".download-") as scratch:
            temporary = Path(scratch) / "export.zip"
            temporary.touch(mode=0o600)
            with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.comment = EXPORT_COMMENT
                for directory, dirs, files in os.walk(root, onerror=raise_walk_error):
                    directory = Path(directory)
                    dirs[:] = [name for name in dirs if visible(directory / name)]
                    for name in files:
                        path = directory / name
                        if path == output or not visible(path) or not path.is_file():
                            continue
                        if not is_export(path, legacy=True):
                            archive.write(path, path.relative_to(root))
            temporary.replace(output)

    try:
        cwd = Path.cwd().resolve()
        module = next((p.parent for p in (cwd, *cwd.parents) if p.name in LAB_SECTIONS), None)
        workspace = workspace_root(cwd, module) if DOWNLOAD_ALL_LABS else None
        root = workspace if workspace is not None else cwd
        name = WORKSPACE_ZIP if workspace is not None else LAB_ZIP
        names = [root.name] if workspace is not None and workspace == module else [
            path.name for path in root.iterdir() if visible(path) and path.is_dir()
        ]
        if len(names) == 1 and not any(c in '<>:"/\\|?*' or ord(c) < 32 for c in names[0]):
            name = f"{names[0]}.zip"
        output = cwd / name
        write_archive(root, output)
        if DOWNLOAD_ALL_LABS and workspace is None:
            print("Workspace root not identified. Set LAB_WORKSPACE_ROOT for a workspace export.")
        print(f"Created {output.name} from {root}")
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    _export_deeplearning_lab()
