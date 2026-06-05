import logging
import json
import sys
from logging.handlers import RotatingFileHandler
from datetime import datetime, timezone

_configured = False


class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "module": record.module,
            "function": record.funcName,
            "message": record.getMessage(),
        }
        if hasattr(record, "extra_data") and isinstance(record.extra_data, dict):
            log_record.update(record.extra_data)
        return json.dumps(log_record)


def configure_logging(
    app_log_file: str,
    llm_log_file: str,
    app_max_bytes: int = 5_000_000,
    llm_max_bytes: int = 10_000_000,
    backup_count: int = 3,
) -> None:
    global _configured
    if _configured:
        return
    _configured = True

    formatter = JSONFormatter()

    # Main velocity logger
    app_logger = logging.getLogger("velocity")
    app_logger.setLevel(logging.DEBUG)
    if not app_logger.handlers:
        fh = RotatingFileHandler(app_log_file, maxBytes=app_max_bytes, backupCount=backup_count)
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(formatter)
        app_logger.addHandler(fh)

        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.INFO)
        ch.setFormatter(formatter)
        app_logger.addHandler(ch)

    # Dedicated LLM call logger (no propagation to avoid double-logging)
    llm_logger = logging.getLogger("velocity.llm")
    llm_logger.setLevel(logging.DEBUG)
    llm_logger.propagate = False
    if not llm_logger.handlers:
        lfh = RotatingFileHandler(llm_log_file, maxBytes=llm_max_bytes, backupCount=backup_count)
        lfh.setLevel(logging.DEBUG)
        lfh.setFormatter(formatter)
        llm_logger.addHandler(lfh)


def get_logger(name: str) -> logging.Logger:
    full_name = f"velocity.{name}" if not name.startswith("velocity") else name
    return logging.getLogger(full_name)
