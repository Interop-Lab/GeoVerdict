"""Shared logging configuration for scripts, workers, and agents."""

import logging
import sys
from pathlib import Path
from typing import Optional, TextIO


def _reconfigure_utf8(stream: TextIO) -> None:
    """Best-effort UTF-8 stream configuration without reopening buffers."""
    try:
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _console_log_stream() -> TextIO:
    """Return the console stream used by the root logger."""
    stream = sys.stdout
    if stream is None or getattr(stream, "closed", False):
        stream = sys.stderr
    _reconfigure_utf8(stream)
    return stream


class _SafeStreamHandler(logging.StreamHandler):
    """Fall back to stderr if stdout is closed by the host process."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            super().emit(record)
        except ValueError as exc:
            if "closed file" not in str(exc).lower():
                raise
            if self.stream is not sys.stderr:
                self.stream = sys.stderr
                _reconfigure_utf8(self.stream)
                super().emit(record)
            else:
                raise


class ColoredFormatter(logging.Formatter):
    """Colorize console logs for agent roles and workflow stages."""
    GREY = "\x1b[38;5;244m"
    YELLOW = "\x1b[33m"
    RED = "\x1b[31m"
    RESET = "\x1b[0m"

    CYAN = "\x1b[36m"
    GREEN = "\x1b[32m"
    MAGENTA = "\x1b[35m"
    BLUE = "\x1b[34m"
    ORANGE = "\x1b[33m"
    BOLD_WHITE = "\x1b[1;37m"

    def format(self, record: logging.LogRecord) -> str:
        try:
            message = record.getMessage()
            import re

            # Highlight role and stage prefixes.
            if "[Supervisor]" in message:
                message = message.replace("[Supervisor]", f"{self.CYAN}[Supervisor]{self.RESET}")
            if "[Supervisor->Locator]" in message:
                message = message.replace("[Supervisor->Locator]", f"{self.CYAN}[Supervisor->Locator]{self.RESET}")
            if "[Locator" in message:
                message = re.sub(r"\[Locator(.*?)\]", f"{self.MAGENTA}[Locator\\1]{self.RESET}", message)
            if "[Scout" in message:
                message = re.sub(r"\[Scout(.*?)\]", f"{self.GREEN}[Scout\\1]{self.RESET}", message)
            if "[VisionAgent]" in message:
                message = message.replace("[VisionAgent]", f"{self.BLUE}[VisionAgent]{self.RESET}")
            if "[Tool Call]" in message:
                message = message.replace("[Tool Call]", f"{self.GREEN}[Tool Call]{self.RESET}")
            if "[CSG]" in message:
                message = message.replace("[CSG]", f"{self.ORANGE}[CSG]{self.RESET}")
            if "[Workflow]" in message:
                message = message.replace("[Workflow]", f"{self.BOLD_WHITE}[Workflow]{self.RESET}")
            message = re.sub(r"(\[Stage \d+/\d+\])", f"{self.BOLD_WHITE}\\1{self.RESET}", message)
            message = re.sub(r"(\[Round \d+\])", f"{self.GREEN}\\1{self.RESET}", message)

            # Highlight large separators and step counters.
            if "===" in message:
                message = f"{self.BOLD_WHITE}{message}{self.RESET}"
            if "Reasoning steps:" in message:
                message = re.sub(r"(Reasoning steps: \d+/\d+)", f"{self.YELLOW}\\1{self.RESET}", message)

            asctime = self.formatTime(record, self.datefmt)
            level_str = record.levelname
            if record.levelno == logging.WARNING:
                level_str = f"{self.YELLOW}{level_str}{self.RESET}"
            elif record.levelno >= logging.ERROR:
                level_str = f"{self.RED}{level_str}{self.RESET}"

            asctime_part = f"{self.GREY}[{asctime}]{self.RESET}"
            level_part = f"[{level_str}]"
            name_part = f"{self.GREY}[{record.name}]{self.RESET}"

            return f"{asctime_part} {level_part} {name_part} {message}"
        except Exception:
            return super().format(record)


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    format_string: Optional[str] = None,
) -> None:
    """Configure root logging handlers."""
    log_level = getattr(logging, level.upper(), logging.INFO)

    if format_string is None:
        format_string = "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"

    formatter = logging.Formatter(format_string, datefmt="%Y-%m-%d %H:%M:%S")

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    root_logger.handlers.clear()

    if sys.platform == "win32":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            kernel32.SetConsoleOutputCP(65001)

            # Enable ANSI color escape support in Windows consoles.
            STD_OUTPUT_HANDLE = -11
            hOut = kernel32.GetStdHandle(STD_OUTPUT_HANDLE)
            dwMode = ctypes.c_ulong()
            if kernel32.GetConsoleMode(hOut, ctypes.byref(dwMode)):
                dwMode.value |= 4  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
                kernel32.SetConsoleMode(hOut, dwMode)
        except Exception:
            pass

    console_handler = _SafeStreamHandler(_console_log_stream())
    console_handler.setLevel(log_level)
    # Use the colored formatter for console output.
    console_formatter = ColoredFormatter(format_string, datefmt="%Y-%m-%d %H:%M:%S")
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    """Return the named logger."""
    return logging.getLogger(name)
