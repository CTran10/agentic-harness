from collections.abc import Callable
from functools import partial
from pathlib import Path

from tools.base import Tool
from tools.editing import apply_patch
from tools.filesystem import list_directory, read_file, search_code
from tools.git import git_diff, git_status
from tools.testing import run_tests

READ_FILE_TOOL = Tool(
    name = "read_file",
    description="Read the contents of a text file.",
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to the file to read.",
            },
        },
        "required": ["path"],
    },
    handler=read_file,
)

LIST_DIRECTORY_TOOL = Tool(
    name="list_directory",
    description="List files and directories inside a directory.",
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": (
                    "Path to the directory to list."
                    "Defaults to project root"
                )
            },
        },
    },
    handler=list_directory,
)

SEARCH_CODE_TOOL = Tool(
    name="search_code",
    description=(
        "Search project source files recursively for a case-insensitive "
        "substring. Results include paths and line numbers."
    ),
    parameters={
        # parameters is a dictionary containing the JSON Schema.
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Text to find inside project source files.",
            },
            "path": {
                "type": "string",
                "description": (
                    "Project-relative file or directory to search. "
                    "Defaults to the project root."
                ),
            },
        },
        "required": ["query"],
    },
    handler=search_code,
)

APPLY_PATCH_TOOL = Tool(
    name="apply_patch",
    description=(
        "Apply a unified text patch inside the project Git worktree. "
        "Use project-relative paths in patch headers."
    ),
    parameters={
        "type": "object",
        "properties": {
            "patch": {
                "type": "string",
                "description": "Complete unified diff to validate and apply.",
            },
        },
        "required": ["patch"],
    },
    handler=apply_patch,
)

GIT_STATUS_TOOL = Tool(
    name="git_status",
    description="Show changed and untracked files in the project worktree.",
    parameters={
        "type": "object",
        "properties": {},
    },
    handler=git_status,
)

GIT_DIFF_TOOL = Tool(
    name="git_diff",
    description="Show unstaged changes in tracked project files.",
    parameters={
        "type": "object",
        "properties": {},
    },
    handler=git_diff,
)

RUN_TESTS_TOOL = Tool(
    name="run_tests",
    description="Run the trusted test command configured when the agent starts.",
    parameters={
        "type": "object",
        "properties": {},
    },
    handler=run_tests,
)

REGISTERED_TOOLS = [
    READ_FILE_TOOL,
    LIST_DIRECTORY_TOOL,
    SEARCH_CODE_TOOL,
    APPLY_PATCH_TOOL,
    GIT_STATUS_TOOL,
    GIT_DIFF_TOOL,
    RUN_TESTS_TOOL,
]

TOOL_SCHEMAS = [
    tool.schema()
    for tool in REGISTERED_TOOLS
]


def create_tool_handlers(
    project_root: Path,
    test_command: tuple[str, ...],
    remaining_time: Callable[[], float] | None = None,
) -> dict[str, Callable[..., str]]:
    handlers: dict[str, Callable[..., str]] = {
        tool.name: partial(tool.handler, project_root)
        for tool in REGISTERED_TOOLS
        if tool is not RUN_TESTS_TOOL
    }
    if remaining_time is None:
        handlers[RUN_TESTS_TOOL.name] = partial(
            RUN_TESTS_TOOL.handler,
            project_root,
            test_command,
        )
    else:
        handlers[RUN_TESTS_TOOL.name] = lambda: RUN_TESTS_TOOL.handler(
            project_root,
            test_command,
            timeout_seconds=remaining_time(),
        )
    return handlers
