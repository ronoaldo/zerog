"""Safety policy builders and interactive confirmation handler for zerog."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

MUTATING_TOOLS = ("run_command", "edit_file", "create_file")
SAFE_TOOLS = (
    "view_file",
    "list_directory",
    "search_directory",
    "find_file",
    "search_web",
    "read_url_content",
    "generate_image",
    "generate_3d",
)


class InteractiveApprover:
    """Prompts the user in the terminal before executing mutating tools."""

    def __init__(self) -> None:
        self._always_allowed: set[str] = set()

    def _prompt_sync(self, tool_name: str, args_summary: str) -> bool:
        print(f"\n[permission] Tool '{tool_name}' requested:", file=sys.stderr)
        if args_summary:
            print(f"  {args_summary}", file=sys.stderr)
        try:
            answer = input("Allow? [y]es / [N]o / [a]lways for this tool: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("", file=sys.stderr)
            return False

        if answer in ("a", "always"):
            self._always_allowed.add(tool_name)
            return True
        return answer in ("y", "yes")

    async def __call__(self, tool_call: Any) -> bool:
        tool_name = getattr(tool_call, "name", None) or str(tool_call)
        if tool_name in self._always_allowed:
            return True

        raw_args = getattr(tool_call, "arguments", None) or getattr(tool_call, "args", None)
        if isinstance(raw_args, dict):
            args_summary = json.dumps(raw_args, ensure_ascii=False)
        elif raw_args is not None:
            args_summary = str(raw_args)
        else:
            args_summary = ""
        if len(args_summary) > 300:
            args_summary = args_summary[:297] + "..."

        return await asyncio.to_thread(self._prompt_sync, tool_name, args_summary)


def build_policies(
    *,
    auto_approve: bool,
    interactive: bool,
    approver: Any = None,
) -> list[Any]:
    """Build SDK policy list for interactive, auto-approved, print, or web mode."""
    from google.antigravity.hooks import policy

    if auto_approve:
        return [policy.allow_all()]

    allow_safe = [policy.allow(tool_name) for tool_name in SAFE_TOOLS]
    if not interactive:
        return [*allow_safe, *(policy.deny(tool_name) for tool_name in MUTATING_TOOLS)]

    handler = approver if approver is not None else InteractiveApprover()
    return [*allow_safe, *(policy.ask_user(tool_name, handler=handler) for tool_name in MUTATING_TOOLS)]
