import json
import shlex
from argparse import ArgumentParser
from pathlib import Path

from model import LocalModel
from tools.registry import TOOL_SCHEMAS, create_tool_handlers
from tools.sandbox import resolve_project_root


def main(
    project_root: Path,
    test_command: tuple[str, ...],
) -> None:
    tool_handlers = create_tool_handlers(project_root, test_command)

    model = LocalModel(
        model = "qwen/qwen3-14b",
    )

    messages = [
        {
            "role": "system",
            "content": "You are a helpful software engineering agent."
        }
    ]

    while True:

        user_input = input("\nYou > ")

        if user_input.lower() in {"exit", "quit"}:
            break

        messages.append({
            "role": "user",
            "content": user_input,
        })

        while True: 
            response = model.chat(
                messages,
                tools = TOOL_SCHEMAS,
            )

            if not response.tool_calls:
                messages.append({
                    "role": "assistant", 
                    "content": response.content,
                })
                print(f"\nAgent > {response.content.lstrip()}")
                break

            messages.append(response)

            for tool_call in response.tool_calls:
                tool_name = tool_call.function.name
                arguments = json.loads(
                    tool_call.function.arguments
                )

                handler = tool_handlers.get(tool_name)

                if handler is None:
                    result = f"Unknown tool: {tool_name}"
                else:
                    result = handler(**arguments)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })
                         

if __name__ == "__main__":
    parser = ArgumentParser(
        description="Run the local agent against a project directory."
    )
    parser.add_argument(
        "project_root",
        type=Path,
        help="Directory the agent may inspect.",
    )
    parser.add_argument(
        "--test-command",
        required=True,
        help="Trusted test command, quoted as one argument.",
    )
    arguments = parser.parse_args()

    try:
        project_root = resolve_project_root(arguments.project_root)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    test_command = tuple(shlex.split(arguments.test_command))
    if not test_command:
        parser.error("Test command cannot be empty.")

    main(project_root, test_command)
