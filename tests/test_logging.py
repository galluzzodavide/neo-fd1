"""Tests for tinygfm.utils.logging."""

import logging

import pytest

from tinygfm.utils.logging import configure_root_logger, get_logger


def _clear(name: str) -> logging.Logger:
    """Return logger with handlers reset so tests start clean."""
    logger = logging.getLogger(name)
    logger.handlers.clear()
    return logger


# ---------------------------------------------------------------------------
# get_logger
# ---------------------------------------------------------------------------

class TestGetLogger:
    def test_returns_logger(self):
        _clear("tinygfm.tl.basic")
        result = get_logger("tinygfm.tl.basic")
        assert isinstance(result, logging.Logger)

    def test_logger_name(self):
        name = "tinygfm.tl.name"
        _clear(name)
        assert get_logger(name).name == name

    def test_has_stdout_handler(self):
        name = "tinygfm.tl.stdout"
        _clear(name)
        logger = get_logger(name)
        stream_handlers = [
            h for h in logger.handlers if isinstance(h, logging.StreamHandler)
        ]
        assert len(stream_handlers) >= 1

    def test_no_duplicate_handlers(self):
        name = "tinygfm.tl.dedup"
        _clear(name)
        logger = get_logger(name)
        n = len(logger.handlers)
        get_logger(name)   # second call
        assert len(logger.handlers) == n

    def test_same_object_returned(self):
        name = "tinygfm.tl.same"
        _clear(name)
        assert get_logger(name) is get_logger(name)

    def test_default_level_info(self):
        name = "tinygfm.tl.lvl_default"
        _clear(name)
        assert get_logger(name).level == logging.INFO

    def test_custom_level(self):
        name = "tinygfm.tl.lvl_custom"
        _clear(name)
        assert get_logger(name, level=logging.DEBUG).level == logging.DEBUG

    def test_file_handler_created(self, tmp_path):
        name = "tinygfm.tl.file_h"
        _clear(name)
        log_path = tmp_path / "test.log"
        logger = get_logger(name, log_file=log_path)
        file_handlers = [h for h in logger.handlers if isinstance(h, logging.FileHandler)]
        assert len(file_handlers) == 1
        assert log_path.exists()

    def test_file_handler_writes(self, tmp_path):
        name = "tinygfm.tl.write"
        _clear(name)
        log_path = tmp_path / "out.log"
        logger = get_logger(name, log_file=log_path)
        logger.info("sentinel message xyz")
        for h in logger.handlers:
            h.flush()
        assert "sentinel message xyz" in log_path.read_text()

    def test_file_parent_dir_created(self, tmp_path):
        name = "tinygfm.tl.nested"
        _clear(name)
        log_path = tmp_path / "sub" / "nested" / "test.log"
        get_logger(name, log_file=log_path)
        assert log_path.parent.exists()

    def test_no_file_handler_without_log_file(self):
        name = "tinygfm.tl.no_file"
        _clear(name)
        logger = get_logger(name)
        file_handlers = [h for h in logger.handlers if isinstance(h, logging.FileHandler)]
        assert len(file_handlers) == 0


# ---------------------------------------------------------------------------
# configure_root_logger
# ---------------------------------------------------------------------------

class TestConfigureRootLogger:
    def test_tinygfm_logger_has_handlers(self):
        _clear("tinygfm")
        configure_root_logger()
        assert len(logging.getLogger("tinygfm").handlers) > 0

    def test_with_file(self, tmp_path):
        _clear("tinygfm")
        log_path = tmp_path / "root.log"
        configure_root_logger(log_file=log_path)
        assert log_path.exists()
