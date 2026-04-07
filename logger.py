"""
Structured logging setup using loguru.
Every service imports `logger` from here — consistent format across all containers.
"""
import sys
from loguru import logger
from config import settings

# Remove default handler
logger.remove()

LOG_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
    "<level>{message}</level>"
    "{extra}"
)

# Stdout — human-readable in dev, JSON in prod
if settings.environment == "production":
    logger.add(
        sys.stdout,
        format="{message}",
        level=settings.log_level,
        serialize=True,      # emits JSON lines
        enqueue=True,
        backtrace=False,
        diagnose=False,
    )
else:
    logger.add(
        sys.stdout,
        format=LOG_FORMAT,
        level=settings.log_level,
        colorize=True,
        enqueue=True,
        backtrace=True,
        diagnose=True,
    )

# Rotating file log — always written regardless of environment
logger.add(
    "logs/{time:YYYY-MM-DD}.log",
    format=LOG_FORMAT,
    level="DEBUG",
    rotation="00:00",         # new file at midnight
    retention="14 days",
    compression="gz",
    enqueue=True,
    backtrace=True,
    diagnose=True,
)

__all__ = ["logger"]
