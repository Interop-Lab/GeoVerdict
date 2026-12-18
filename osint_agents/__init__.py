import os

# Initialize package-level logging from environment defaults.
from osint_agents.utils.logger import setup_logging

log_level = os.getenv("OSINT_LOG_LEVEL", "INFO")
log_file = os.getenv("OSINT_LOG_FILE", None)

setup_logging(level=log_level, log_file=log_file)

__version__ = "0.1.0"

