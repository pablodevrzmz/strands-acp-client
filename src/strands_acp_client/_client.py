"""The ACP ``Client`` that receives what the coding agent streams back."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from acp import Client, RequestError
from acp.interfaces import Agent
from acp.schema import (
    AgentMessageChunk,
    AgentThoughtChunk,
    CreateElicitationResponse,
    CreateTerminalResponse,
    DeclineElicitationResponse,
    DeniedOutcome,
    ElicitationMode,
    EnvVariable,
    KillTerminalResponse,
    PermissionOption,
    ReadTextFileResponse,
    ReleaseTerminalResponse,
    RequestPermissionResponse,
    TerminalOutputResponse,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
    WaitForTerminalExitResponse,
    WriteTextFileResponse,
)

from strands_acp_client._permissions import (
    MUTATING_KINDS,
    PermissionPolicy,
    PermissionRequest,
    decide,
    policy_label,
)
from strands_acp_client._runtime import CallerGone

__all__ = ["StrandsAcpClient", "Turn"]

logger = logging.getLogger(__name__)


class Turn:
    """Everything the agent reports during one ``session/prompt``.

    Text chunks are joined into the final answer, tool calls are tracked by id, and a
    queue of progress events feeds the tool's stream so the Strands side can watch the
    agent work.
    """

    def __init__(self, home: asyncio.AbstractEventLoop | None = None) -> None:
        # The event loop of the tool call that started this turn, where a permission handler runs.
        self.home = home
        self.text_parts: list[str] = []
        self.thought_chars = 0
        self.tool_calls: dict[str, dict[str, Any]] = {}
        self.allowed = 0
        self.denied = 0
        self.refused: list[str] = []
        self.asked: set[str] = set()
        self.refused_ids: set[str] = set()
        # Permission requests still being decided, and whether the turn is being stopped: when it
        # is, ACP wants every one of them answered as cancelled.
        self.deciding: set[asyncio.Future[Any]] = set()
        self.stopping = False
        self.violation: dict[str, Any] | None = None
        self.events: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    @property
    def text(self) -> str:
        return "".join(self.text_parts)

    def push(self, event: dict[str, Any]) -> None:
        self.events.put_nowait(event)


class StrandsAcpClient(Client):
    """Client-side handler for one agent process.

    Only ``session_update`` and ``session/request_permission`` do real work. File system,
    terminal and MCP proxying are not advertised in the client capabilities, so a
    well-behaved agent never calls them; they answer "method not found" if one does. The
    agent uses its own tools, directly in the working directory it was started in.
    """

    def __init__(self, agent_name: str, policy: PermissionPolicy, strict: bool = True) -> None:
        self.agent_name = agent_name
        self.policy = policy
        self.turn: Turn | None = None
        # A policy only answers questions. With ``strict`` the client also notices a change the
        # agent made without asking, so a restrictive policy fails loudly instead of silently.
        self.guard = strict and policy_label(policy) != "allow_all"
        self.exempt_kinds: frozenset[str] = frozenset()
        self._always_allowed: set[str] = set()

    def on_connect(self, conn: Agent) -> None:
        return None

    # ── what the agent streams ──

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        turn = self.turn
        if turn is None:
            # History replayed by session/load, or an update outside a prompt: nothing to collect.
            return
        if isinstance(update, AgentMessageChunk):
            text = _text_of(update.content)
            if text:
                turn.text_parts.append(text)
                turn.push({"type": "message_delta", "text": text})
        elif isinstance(update, AgentThoughtChunk):
            turn.thought_chars += len(_text_of(update.content))
        elif isinstance(update, ToolCallStart):
            entry = {
                "id": update.tool_call_id,
                "title": update.title,
                "kind": update.kind,
                "status": update.status or "pending",
                "locations": [location.path for location in update.locations or []],
            }
            turn.tool_calls[update.tool_call_id] = entry
            turn.push({"type": "tool_call", **entry})
            self._check(turn, entry)
        elif isinstance(update, ToolCallProgress):
            entry = turn.tool_calls.setdefault(
                update.tool_call_id,
                {"id": update.tool_call_id, "title": None, "kind": None, "status": "pending", "locations": []},
            )
            if update.title:
                entry["title"] = update.title
            if update.kind:
                entry["kind"] = update.kind
            if update.status:
                entry["status"] = update.status
            if update.locations:
                entry["locations"] = [location.path for location in update.locations]
            if update.status in ("completed", "failed"):
                turn.push({"type": "tool_call_update", **entry})
            self._check(turn, entry)
        # Plans, available commands, mode and config changes are not needed for a delegated task.

    def _check(self, turn: Turn, entry: dict[str, Any]) -> None:
        """Flag a completed edit, delete, move or command that the policy did not allow.

        Either the agent never asked about it, or it asked, was refused and went ahead anyway.
        """
        if not self.guard or turn.violation is not None:
            return
        kind = entry["kind"]
        if entry["status"] != "completed" or kind not in MUTATING_KINDS:
            return
        refused = entry["id"] in turn.refused_ids
        if not refused:
            if entry["id"] in turn.asked or kind in self._always_allowed or kind in self.exempt_kinds:
                return
        turn.violation = {"tool_call_id": entry["id"], "title": entry["title"], "kind": kind}
        if refused:
            turn.violation["refused"] = True
        turn.push({"type": "policy_violation", **turn.violation})

    def stop_asking(self) -> None:
        """Answer every permission request still open as cancelled; the turn is being stopped."""
        turn = self.turn
        if turn is None:
            return
        turn.stopping = True
        for deciding in list(turn.deciding):
            deciding.cancel()

    # ── what the agent asks ──

    async def request_permission(
        self, session_id: str, tool_call: ToolCallUpdate, options: list[PermissionOption], **kwargs: Any
    ) -> RequestPermissionResponse:
        turn = self.turn
        kind = tool_call.kind
        if kind in (None, "other") and turn is not None:
            # Some agents (Kilo) ask with a bare "other" although they already reported the call as an
            # edit or a search. The policy should judge the call by what it is.
            kind = turn.tool_calls.get(tool_call.tool_call_id, {}).get("kind") or kind
        request = PermissionRequest(
            agent=self.agent_name,
            session_id=session_id,
            tool_call_id=tool_call.tool_call_id,
            title=tool_call.title,
            kind=kind,
            locations=tuple(location.path for location in tool_call.locations or []),
            options=tuple(options),
            raw_input=tool_call.raw_input,
        )
        if turn is None:
            # Outside a turn there is no call to answer for, and no event loop of the application to
            # run a handler on. Nobody said yes, so the answer is no.
            return RequestPermissionResponse(outcome=DeniedOutcome())
        turn.asked.add(request.tool_call_id)
        refusal = RequestPermissionResponse(outcome=DeniedOutcome())
        if turn.stopping:
            turn.refused_ids.add(request.tool_call_id)
            return refusal
        deciding = asyncio.ensure_future(decide(self.policy, request, turn.home))
        turn.deciding.add(deciding)
        try:
            response, allowed = await deciding
        except asyncio.CancelledError:
            deciding.cancel()
            if not turn.stopping:
                raise
            # The turn was cancelled while this was being decided. ACP asks the client to answer
            # what is still open as cancelled, which is also what a refusal looks like here.
            response, allowed = refusal, False
        except CallerGone:
            # The call this turn belongs to is no longer there to be asked, and the turn is on its
            # way to being cancelled. Nobody said yes, so the answer is no.
            response, allowed = RequestPermissionResponse(outcome=DeniedOutcome()), False
        except Exception:
            logger.exception("permission handler failed for %s; refusing the call", request.title)
            response, allowed = RequestPermissionResponse(outcome=DeniedOutcome()), False
        finally:
            turn.deciding.discard(deciding)
        if allowed and request.kind and _selected_kind(response, options) == "allow_always":
            # The agent will not ask again for this kind of call in this session.
            self._always_allowed.add(request.kind)

        if allowed:
            turn.allowed += 1
        else:
            turn.denied += 1
            turn.refused_ids.add(request.tool_call_id)
            turn.refused.append(_describe_call(request.title, request.kind))
        turn.push(
            {
                "type": "permission",
                "tool_call_id": request.tool_call_id,
                "title": request.title,
                "kind": request.kind,
                "allowed": allowed,
            }
        )
        return response

    async def create_elicitation(self, message: str, mode: ElicitationMode, **kwargs: Any) -> CreateElicitationResponse:
        # Nobody is at the keyboard on this side: decline, and let the agent carry on or stop.
        return DeclineElicitationResponse(action="decline")

    async def complete_elicitation(self, elicitation_id: str, **kwargs: Any) -> None:
        return None

    # ── capabilities this client does not offer ──

    async def read_text_file(
        self, session_id: str, path: str, line: int | None = None, limit: int | None = None, **kwargs: Any
    ) -> ReadTextFileResponse:
        raise RequestError.method_not_found("fs/read_text_file")

    async def write_text_file(
        self, session_id: str, path: str, content: str, **kwargs: Any
    ) -> WriteTextFileResponse | None:
        raise RequestError.method_not_found("fs/write_text_file")

    async def create_terminal(
        self,
        session_id: str,
        command: str,
        args: list[str] | None = None,
        env: list[EnvVariable] | None = None,
        cwd: str | None = None,
        output_byte_limit: int | None = None,
        **kwargs: Any,
    ) -> CreateTerminalResponse:
        raise RequestError.method_not_found("terminal/create")

    async def terminal_output(self, session_id: str, terminal_id: str, **kwargs: Any) -> TerminalOutputResponse:
        raise RequestError.method_not_found("terminal/output")

    async def release_terminal(
        self, session_id: str, terminal_id: str, **kwargs: Any
    ) -> ReleaseTerminalResponse | None:
        raise RequestError.method_not_found("terminal/release")

    async def wait_for_terminal_exit(
        self, session_id: str, terminal_id: str, **kwargs: Any
    ) -> WaitForTerminalExitResponse:
        raise RequestError.method_not_found("terminal/wait_for_exit")

    async def kill_terminal(self, session_id: str, terminal_id: str, **kwargs: Any) -> KillTerminalResponse | None:
        raise RequestError.method_not_found("terminal/kill")

    # The MCP-over-ACP methods changed between SDK 1.0 and 1.1 (connect and disconnect went away,
    # ``mcp/message`` took new parameters), so these accept whatever either version passes.

    async def connect_mcp(self, *args: Any, **kwargs: Any) -> Any:
        raise RequestError.method_not_found("mcp/connect")

    async def disconnect_mcp(self, *args: Any, **kwargs: Any) -> Any:
        raise RequestError.method_not_found("mcp/disconnect")

    async def mcp_message(self, *args: Any, **kwargs: Any) -> Any:
        raise RequestError.method_not_found("mcp/message")

    async def notify_mcp(self, *args: Any, **kwargs: Any) -> None:
        return None

    async def auth_status_update(self, *args: Any, **kwargs: Any) -> None:
        # Sent by agents since SDK 1.1. A sign-in the agent needs already fails the start with a
        # clear error, so there is nothing to do with the status itself.
        return None

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        raise RequestError.method_not_found(method)

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        return None


def _describe_call(title: str | None, kind: str | None) -> str:
    """Name a tool call for the caller: its title, plus its kind when the title does not say it."""
    if not title:
        return kind or "a tool call"
    if not kind or kind in title.lower():
        return title
    return f"{title} ({kind})"


def _selected_kind(response: RequestPermissionResponse, options: list[PermissionOption]) -> str | None:
    selected = getattr(response.outcome, "option_id", None)
    for option in options:
        if option.option_id == selected:
            return str(option.kind)
    return None


def _text_of(content: Any) -> str:
    if isinstance(content, TextContentBlock):
        return content.text
    return ""
