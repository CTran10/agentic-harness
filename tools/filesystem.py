import os
from pathlib import Path

from tools.sandbox import resolve_project_path

SEARCHABLE_SUFFIXES: frozenset[str] = frozenset({
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".css",
    ".html",
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
    ".inl",
    ".ipp",
    ".js",
    ".json",
    ".jsx",
    ".md",
    ".py",
    ".scss",
    ".sh",
    ".toml",
    ".ts",
    ".tsx",
    ".yaml",
    ".yml",
})

SKIPPED_DIRECTORY_NAMES: frozenset[str] = frozenset({
    ".git",
    ".venv",
    "__pycache__",
    "build",
    "coverage",
    "dist",
    "node_modules",
})
MAX_SEARCH_RESULTS: int = 50
MAX_MATCH_LENGTH: int = 300
MAX_FILE_READ_CHARS: int = 100_000

#//////////////
# Read file
#//////////////

def read_file(project_root: Path, /, path: str) -> str:
    try:
        #ensure path is valid 
        resolved_path = resolve_project_path(project_root, path)

        #UTF-8 for consistent decoding 
        with open(resolved_path, "r", encoding = "utf-8") as file:
            content = file.read(MAX_FILE_READ_CHARS + 1)

        if len(content) > MAX_FILE_READ_CHARS:
            return (
                content[:MAX_FILE_READ_CHARS]
                + "\n[File truncated at 100,000 characters.]"
            )
        return content

    
    except (OSError, UnicodeError, ValueError) as error:
        return f"Error reading file: {error}"

#//////////////
# Read Directory
#//////////////

def list_directory(project_root: Path, /, path: str = ".") -> str:
    try:
        resolved_path = resolve_project_path(project_root, path)

        return "\n".join(os.listdir(resolved_path))
    
    except (OSError, ValueError) as e:
        return f"Error listing directory: {e}"

#//////////////
# Code Search
#//////////////

def search_code(
    project_root: Path,
    /,
    query: str,
    path: str = ".",
) -> str:

    if not query.strip():
        return "Error searching code: Query cannot be empty"

    try:
        resolved_path: Path = resolve_project_path(project_root, path)

        if not resolved_path.exists():
            return f"Error searching code: Path does not exist: {path}"

        relative_requested_path: Path = resolved_path.relative_to(project_root)

        if any(
            part in SKIPPED_DIRECTORY_NAMES 
            for part in relative_requested_path.parts
        ):
            return f"Error searching code: Directory is excluded: {path}"

        candidate_paths: list[Path] = []

        if resolved_path.is_file():
            candidate_paths.append(resolved_path)
        elif resolved_path.is_dir():
            #os.walk recursively visits directories
            # followlinks = false prevents traversal through directory symlinks
            for current_root, directory_names, file_names in os.walk(
                resolved_path,
                followlinks=False,
            ):
                directory_names[:] = sorted(
                    directory_name
                    for directory_name in directory_names
                    if directory_name not in SKIPPED_DIRECTORY_NAMES
                )

                for file_name in sorted(file_names):
                    candidate_path: Path = Path(current_root) / file_name
                    candidate_paths.append(candidate_path)
        else:
            return(
                "Error searching code: "
                f"Path is not a file or directory: {path}"
            )

        #case-normalized string used for comparison
        needle: str = query.casefold()

        # list of formatted result strings
        matches: list[str] = []

        # count of unreadable files
        skipped_files: int = 0 

        for candidate_path in candidate_paths:

            #filesymlinks are skipped to avoid duplicate or changing targets
            if candidate_path.is_symlink():
                continue

            suffix: str = candidate_path.suffix.lower()

            if suffix not in SEARCHABLE_SUFFIXES:
                continue

            try:
                #validate each file again before opening it
                safe_candidate: Path = resolve_project_path(
                    project_root,
                    candidate_path,
                )

                relative_path: Path = safe_candidate.relative_to(
                    project_root
                )

                with open(
                    safe_candidate,
                    "r",
                    encoding="utf-8",
                ) as file:
                    for line_number, line in enumerate(file, start=1):
                        if needle not in line.casefold():
                            continue

                        #matching soruce line as a string
                        display_line: str = line.strip()

                        if len(display_line) > MAX_MATCH_LENGTH:
                            display_line = (
                                display_line[:MAX_MATCH_LENGTH] + "..."
                            )

                        matches.append(
                            f"{relative_path}:{line_number}: {display_line}"
                        )

                        if len(matches) >= MAX_SEARCH_RESULTS:
                            matches.append(
                                f"[Results limited to "
                                f"{MAX_SEARCH_RESULTS} matches.]" 
                            )
                            return "\n".join(matches)
            except (OSError, UnicodeError, ValueError):
                skipped_files += 1

        # Final string returned to model
        if matches:
            result: str = "\n".join(matches)
        else:
            result = f"No matches found for {query!r} in {path!r}"

        if skipped_files:
            result += f"\n[skipped {skipped_files} unreadable files]"

        return result

    except (OSError, ValueError) as e:
        return f"Error searching code: {e}"


