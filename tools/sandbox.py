from pathlib import Path


def resolve_project_root(path: str | Path) -> Path:
    project_root = Path(path).expanduser().resolve()
    if not project_root.is_dir():
        raise NotADirectoryError(
            f"Project root is not a directory: {project_root}"
        )
    return project_root


def resolve_project_path(project_root: Path, path: str | Path) -> Path:
    # Local path object created from model-provided input.
    requested_path = Path(path)

    # Reject home-directory-like paths instead of treating them as relative names.
    if requested_path.parts and requested_path.parts[0].startswith("~"):
        raise PermissionError("Path is outside the project root.")

    # Resolve traversal and existing symlinks before checking containment.
    target = (project_root / requested_path).resolve()

    # Use a path-aware containment check rather than a string-prefix comparison.
    if not target.is_relative_to(project_root):
        raise PermissionError("Path is outside the project root.")

    return target
