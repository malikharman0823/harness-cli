"""Application entry point for Harness."""

from __future__ import annotations

import asyncio
import logging

from ai.analyzer import RequestAnalyzer
from ai.gateway import ModelGateway, ModelGatewayError
from cli.display import HarnessDisplay
from cli.session import SessionManager
from cli.terminal import HarnessTerminal
from shared.config import HarnessConfig
from shared.logging import log_event, setup_logging


async def async_main() -> None:
    """Initialize the analyzer and CLI and start the interactive CLI."""
    config = HarnessConfig.from_env()
    logger = setup_logging(log_dir=config.log_dir, log_level=config.log_level)

    log_event(logger, logging.INFO, "Application started", status="starting")

    gateway = ModelGateway(config=config, logger=logger)
    is_valid, config_err = gateway.validate_config()
    connected = False
    status_note: str | None = None

    if is_valid:
        try:
            gateway.initialize_model()
            connected = True
        except ModelGatewayError as exc:
            status_note = str(exc)
            log_event(
                logger,
                logging.WARNING,
                f"Model initialization warning: {exc}",
                status="warning",
                error_type=type(exc).__name__,
            )
    else:
        status_note = config_err

    analyzer = RequestAnalyzer(gateway=gateway, config=config, logger=logger)
    session = SessionManager()
    log_event(
        logger,
        logging.INFO,
        "Session created",
        session_id=session.session_id,
        status="ready",
    )

    display = HarnessDisplay()
    terminal = HarnessTerminal(
        config=config,
        session=session,
        gateway=gateway,
        analyzer=analyzer,
        display=display,
        connected=connected,
        logger=logger,
    )
    await terminal.run(status_note=status_note)


def main() -> None:
    """Synchronous entry point."""
    try:
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            runner.run(async_main())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
