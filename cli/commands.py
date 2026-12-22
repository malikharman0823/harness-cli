"""Slash command handling for Harness CLI."""

from __future__ import annotations

from dataclasses import dataclass

from ai.gateway import ModelGateway
from cli.display import HarnessDisplay
from cli.session import SessionManager
from shared.config import HarnessConfig


@dataclass
class CommandResult:
    """Result of executing a slash command."""

    handled: bool
    should_exit: bool = False
    enter_multiline: bool = False


class CommandHandler:
    """Handles all /slash commands separately from LLM prompts."""

    def __init__(
        self,
        config: HarnessConfig,
        session: SessionManager,
        gateway: ModelGateway,
        display: HarnessDisplay,
        connected: bool,
    ) -> None:
        self._config = config
        self._session = session
        self._gateway = gateway
        self._display = display
        self._connected = connected

    def handle(self, raw_input: str) -> CommandResult:
        """Parse and execute a slash command if input starts with '/'."""
        stripped = raw_input.strip()
        if not stripped.startswith("/"):
            return CommandResult(handled=False)

        cmd = stripped.split()[0].lower()

        if cmd == "/help":
            self._display.render_help()
        elif cmd == "/exit":
            self._display.render_info("Exiting Harness. Goodbye!")
            return CommandResult(handled=True, should_exit=True)
        elif cmd == "/clear":
            self._display.clear()
        elif cmd == "/history":
            self._display.render_history(self._session.get_messages())
        elif cmd == "/status":
            self._display.render_status(self._config, self._session, self._connected)
        elif cmd == "/model":
            self._display.render_model_info(
                self._gateway.get_model_info(),
                self._config.masked_api_key(),
            )
        elif cmd == "/context":
            self._display.render_context_usage(self._config, self._session)
        elif cmd == "/last":
            last = self._session.get_last_analysis()
            if last is None:
                self._display.render_info("No previous request analysis in this session.")
            else:
                self._display.render_analysis(last)
        elif cmd == "/multiline":
            return CommandResult(handled=True, enter_multiline=True)
        elif cmd == "/reset":
            new_id = self._session.reset_session()
            self._display.render_info(f"Session reset. New session ID: {new_id}")
        elif cmd == "/version":
            self._display.render_info(f"{self._config.app_name} v{self._config.app_version}")
        else:
            self._display.render_error(
                f"Unknown command '{cmd}'. Type /help to see available commands."
            )

        return CommandResult(handled=True)
