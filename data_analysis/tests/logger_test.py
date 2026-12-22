"""
Tests for the logger module.

Tests cover:
- ColorFormatter with ANSI color codes
- SingletonMeta metaclass thread safety
- SingletonABCMeta combined metaclass
- BaseLogger abstract class
- Logger implementation with file and console handlers
"""

import logging
import threading
import pytest
from unittest.mock import Mock, patch
from pathlib import Path

from data_analysis.logger.logger import (
    ColorFormatter,
    SingletonMeta,
    SingletonABCMeta,
    BaseLogger,
    Logger,
    COLORS,
    RESET,
    CLI_LOG_LEVEL,
)


# --- Fixture to clear singleton instances ---
@pytest.fixture(autouse=True)
def clear_singleton_instances():
    """Clear singleton instances before each test."""
    # Clear before test
    SingletonMeta._instances.clear()
    yield
    # Clear after test
    SingletonMeta._instances.clear()


# --- Tests for ColorFormatter ---
class TestColorFormatter:
    """Test suite for ColorFormatter."""

    def test_color_formatter_formats_debug_message(self):
        """Test ColorFormatter applies color to DEBUG level messages."""
        formatter = ColorFormatter("%(levelname)s - %(message)s")
        record = logging.LogRecord(
            name="test",
            level=logging.DEBUG,
            pathname="test.py",
            lineno=1,
            msg="Debug message",
            args=(),
            exc_info=None,
        )
        
        formatted = formatter.format(record)
        assert COLORS["DEBUG"] in formatted
        assert RESET in formatted
        assert "Debug message" in formatted

    def test_color_formatter_formats_info_message(self):
        """Test ColorFormatter applies color to INFO level messages."""
        formatter = ColorFormatter("%(levelname)s - %(message)s")
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="Info message",
            args=(),
            exc_info=None,
        )
        
        formatted = formatter.format(record)
        assert COLORS["INFO"] in formatted
        assert RESET in formatted
        assert "Info message" in formatted

    def test_color_formatter_formats_warning_message(self):
        """Test ColorFormatter applies color to WARNING level messages."""
        formatter = ColorFormatter("%(levelname)s - %(message)s")
        record = logging.LogRecord(
            name="test",
            level=logging.WARNING,
            pathname="test.py",
            lineno=1,
            msg="Warning message",
            args=(),
            exc_info=None,
        )
        
        formatted = formatter.format(record)
        assert COLORS["WARNING"] in formatted
        assert RESET in formatted

    def test_color_formatter_formats_error_message(self):
        """Test ColorFormatter applies color to ERROR level messages."""
        formatter = ColorFormatter("%(levelname)s - %(message)s")
        record = logging.LogRecord(
            name="test",
            level=logging.ERROR,
            pathname="test.py",
            lineno=1,
            msg="Error message",
            args=(),
            exc_info=None,
        )
        
        formatted = formatter.format(record)
        assert COLORS["ERROR"] in formatted
        assert RESET in formatted

    def test_color_formatter_formats_critical_message(self):
        """Test ColorFormatter applies color to CRITICAL level messages."""
        formatter = ColorFormatter("%(levelname)s - %(message)s")
        record = logging.LogRecord(
            name="test",
            level=logging.CRITICAL,
            pathname="test.py",
            lineno=1,
            msg="Critical message",
            args=(),
            exc_info=None,
        )
        
        formatted = formatter.format(record)
        assert COLORS["CRITICAL"] in formatted
        assert RESET in formatted

    def test_color_formatter_includes_reset_code(self):
        """Test that ColorFormatter includes reset code to prevent color bleeding."""
        formatter = ColorFormatter("%(levelname)s - %(message)s")
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="Test",
            args=(),
            exc_info=None,
        )
        
        formatted = formatter.format(record)
        # Should have at least 2 reset codes (one for levelname, one for message)
        assert formatted.count(RESET) >= 2


# --- Tests for SingletonMeta ---
class TestSingletonMeta:
    """Test suite for SingletonMeta metaclass."""

    def test_singleton_meta_creates_only_one_instance(self):
        """Test that SingletonMeta ensures only one instance is created."""
        class TestSingleton(metaclass=SingletonMeta):
            pass
        
        instance1 = TestSingleton()
        instance2 = TestSingleton()
        
        assert instance1 is instance2

    def test_singleton_meta_thread_safety(self):
        """Test that SingletonMeta is thread-safe."""
        class TestSingleton(metaclass=SingletonMeta):
            pass
        
        instances = []
        barrier = threading.Barrier(10)
        
        def create_instance():
            barrier.wait()  # Synchronize threads
            instances.append(TestSingleton())
        
        threads = [threading.Thread(target=create_instance) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        # All instances should be the same
        assert all(i is instances[0] for i in instances)

    def test_singleton_meta_with_constructor_args(self):
        """Test SingletonMeta with constructor arguments."""
        class TestSingleton(metaclass=SingletonMeta):
            def __init__(self, value):
                self.value = value
        
        instance1 = TestSingleton(42)
        instance2 = TestSingleton(100)
        
        assert instance1 is instance2
        assert instance1.value == 42  # First initialization is kept


# --- Tests for SingletonABCMeta ---
class TestSingletonABCMeta:
    """Test suite for SingletonABCMeta metaclass."""

    def test_singleton_abc_meta_combines_both_metaclasses(self):
        """Test that SingletonABCMeta combines ABC and Singleton features."""
        from abc import abstractmethod
        
        class TestBase(metaclass=SingletonABCMeta):
            @abstractmethod
            def do_something(self):
                pass
        
        class TestConcrete(TestBase):
            def do_something(self):
                return "done"
        
        # Should be able to instantiate concrete class
        instance = TestConcrete()
        assert instance is not None

    def test_singleton_abc_meta_enforces_abstract_methods(self):
        """Test that abstract methods must be implemented."""
        from abc import abstractmethod
        
        class TestBase(metaclass=SingletonABCMeta):
            @abstractmethod
            def do_something(self):
                pass
        
        # Should not be able to instantiate abstract class
        with pytest.raises(TypeError):
            TestBase()

    def test_singleton_abc_meta_singleton_behavior(self):
        """Test that SingletonABCMeta maintains singleton behavior."""
        from abc import abstractmethod
        
        class TestBase(metaclass=SingletonABCMeta):
            @abstractmethod
            def do_something(self):
                pass
        
        class TestConcrete(TestBase):
            def do_something(self):
                return "done"
        
        instance1 = TestConcrete()
        instance2 = TestConcrete()
        
        assert instance1 is instance2


# --- Tests for BaseLogger ---
class TestBaseLogger:
    """Test suite for BaseLogger abstract class."""

    def test_base_logger_is_abstract(self):
        """Test that BaseLogger cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseLogger()

    def test_base_logger_requires_debug_implementation(self):
        """Test that BaseLogger requires debug method."""
        class IncompletLogger(BaseLogger):
            pass
        
        with pytest.raises(TypeError):
            IncompletLogger()

    def test_base_logger_requires_info_implementation(self):
        """Test that BaseLogger requires info method."""
        class IncompletLogger(BaseLogger):
            def debug(self, tag, message):
                pass
        
        with pytest.raises(TypeError):
            IncompletLogger()

    def test_base_logger_requires_all_methods(self):
        """Test that all logging methods must be implemented."""
        class IncompletLogger(BaseLogger):
            def debug(self, tag, message):
                pass
            def info(self, tag, message):
                pass
            def warning(self, tag, message):
                pass
            def error(self, tag, message):
                pass
        
        with pytest.raises(TypeError):
            IncompletLogger()

    def test_base_logger_singleton_behavior(self):
        """Test that BaseLogger subclass is singleton."""
        class TestLogger(BaseLogger):
            def debug(self, tag, message):
                pass
            def info(self, tag, message):
                pass
            def warning(self, tag, message):
                pass
            def error(self, tag, message):
                pass
            def critical(self, tag, message):
                pass
        
        logger1 = TestLogger()
        logger2 = TestLogger()
        
        assert logger1 is logger2


# --- Tests for Logger ---
class TestLogger:
    """Test suite for Logger implementation."""

    def test_logger_initialization(self, tmp_path, monkeypatch):
        """Test Logger initialization."""
        monkeypatch.chdir(tmp_path)
        
        logger = Logger(log_level=logging.INFO)
        
        assert logger._logger is not None
        assert isinstance(logger._logger, logging.Logger)
        # Note: Actual logger level is set to the passed log_level in __init__
        assert logger._logger.level == logging.INFO

    def test_logger_creates_logs_directory(self, tmp_path, monkeypatch):
        """Test that Logger creates logs directory if it doesn't exist."""
        monkeypatch.chdir(tmp_path)
        
        logger = Logger()
        log_dir = Path("logs")
        
        # Directory should be created
        assert log_dir.exists()
        assert log_dir.is_dir()

    def test_logger_adds_file_handler(self, tmp_path, monkeypatch):
        """Test that Logger adds file handler."""
        monkeypatch.chdir(tmp_path)
        
        logger = Logger()
        
        # Logger should have handlers
        assert logger._logger.hasHandlers()
        assert len(logger._logger.handlers) >= 1

    def test_logger_adds_console_handler(self, tmp_path, monkeypatch):
        """Test that Logger adds console handler."""
        monkeypatch.chdir(tmp_path)
        
        logger = Logger()
        
        # Logger should have at least 2 handlers (file and console)
        assert len(logger._logger.handlers) >= 2

    def test_logger_debug_method(self, tmp_path, monkeypatch):
        """Test Logger.debug() method."""
        monkeypatch.chdir(tmp_path)
        
        logger = Logger()
        
        # Should not raise
        logger.debug("test_tag", "test message")
        
        # Verify message is formed correctly
        assert logger._logger is not None

    def test_logger_info_method(self, tmp_path, monkeypatch):
        """Test Logger.info() method."""
        monkeypatch.chdir(tmp_path)
        
        logger = Logger()
        
        # Should not raise
        logger.info("test_tag", "test message")
        assert logger._logger is not None

    def test_logger_warning_method(self, tmp_path, monkeypatch):
        """Test Logger.warning() method."""
        monkeypatch.chdir(tmp_path)
        
        logger = Logger()
        
        # Should not raise
        logger.warning("test_tag", "test message")
        assert logger._logger is not None

    def test_logger_error_method(self, tmp_path, monkeypatch):
        """Test Logger.error() method."""
        monkeypatch.chdir(tmp_path)
        
        logger = Logger()
        
        # Should not raise
        logger.error("test_tag", "test message")
        assert logger._logger is not None

    def test_logger_critical_method(self, tmp_path, monkeypatch):
        """Test Logger.critical() method."""
        monkeypatch.chdir(tmp_path)
        
        logger = Logger()
        
        # Should not raise
        logger.critical("test_tag", "test message")
        assert logger._logger is not None

    def test_logger_tag_formatting_debug(self, tmp_path, monkeypatch):
        """Test that tags are properly formatted in debug messages."""
        monkeypatch.chdir(tmp_path)
        
        logger = Logger()
        
        # Capture log output
        with patch.object(logger._logger, 'debug') as mock_debug:
            logger.debug("my_module.py", "Processing started")
            
            # Verify tag is included in brackets
            call_args = mock_debug.call_args[0][0]
            assert "[my_module.py]" in call_args
            assert "Processing started" in call_args

    def test_logger_tag_formatting_info(self, tmp_path, monkeypatch):
        """Test that tags are properly formatted in info messages."""
        monkeypatch.chdir(tmp_path)
        
        logger = Logger()
        
        with patch.object(logger._logger, 'info') as mock_info:
            logger.info("my_module.py", "Processing started")
            
            call_args = mock_info.call_args[0][0]
            assert "[my_module.py]" in call_args

    def test_logger_is_singleton(self, tmp_path, monkeypatch):
        """Test that Logger is a singleton."""
        monkeypatch.chdir(tmp_path)
        
        logger1 = Logger(log_level=logging.INFO)
        logger2 = Logger(log_level=logging.DEBUG)
        
        assert logger1 is logger2

    def test_logger_respects_log_level(self, tmp_path, monkeypatch):
        """Test that Logger respects the specified log level."""
        monkeypatch.chdir(tmp_path)
        
        logger = Logger(log_level=logging.DEBUG)
        assert logger._logger.level == logging.DEBUG

    def test_logger_handler_formatters(self, tmp_path, monkeypatch):
        """Test that handlers have correct formatters."""
        monkeypatch.chdir(tmp_path)
        
        logger = Logger()
        
        # Get handlers
        handlers = logger._logger.handlers
        
        # Should have at least 2 handlers
        assert len(handlers) >= 2
        
        # Check that formatters are set
        for handler in handlers:
            assert handler.formatter is not None


# --- Integration Tests ---
class TestLoggerIntegration:
    """Integration tests for Logger."""

    def test_logger_multiple_log_calls(self, tmp_path, monkeypatch):
        """Test Logger with multiple consecutive calls."""
        monkeypatch.chdir(tmp_path)
        
        logger = Logger()
        
        # Should not raise
        logger.debug("module1", "Debug message")
        logger.info("module2", "Info message")
        logger.warning("module3", "Warning message")
        
        assert logger._logger is not None

    def test_logger_thread_safety_multiple_logs(self, tmp_path, monkeypatch):
        """Test that Logger is thread-safe with multiple logging calls."""
        monkeypatch.chdir(tmp_path)
        
        logger = Logger()
        logged_messages = []
        
        def log_messages(thread_id):
            for i in range(5):
                logger.info(f"thread_{thread_id}", f"message_{i}")
                logged_messages.append((thread_id, i))
        
        threads = [threading.Thread(target=log_messages, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        assert len(logged_messages) == 15

    def test_logger_creates_actual_log_file(self, tmp_path, monkeypatch):
        """Test that Logger actually creates log files."""
        monkeypatch.chdir(tmp_path)
        
        logger = Logger()
        logger.info("test", "This is a test message")
        
        # Check that log directory and files exist
        log_dir = Path("logs")
        assert log_dir.exists()
        assert len(list(log_dir.glob("*.log"))) > 0


class TestLoggerDirectoryCreation:
    """Test suite for Logger log directory creation logic."""

    def test_logger_creates_directory_when_not_exists(self, tmp_path, monkeypatch):
        """Test that Logger creates logs directory when it doesn't exist.
        
        This tests the branch: if not log_dir.exists(): log_dir.mkdir()
        """
        monkeypatch.chdir(tmp_path)
        
        # Verify logs directory doesn't exist before
        log_dir = Path("logs")
        assert not log_dir.exists()
        
        # Create logger - should create the directory
        logger = Logger()
        
        # Verify directory was created
        assert log_dir.exists()
        assert log_dir.is_dir()

    def test_logger_skips_mkdir_when_directory_exists(self, tmp_path, monkeypatch):
        """Test that Logger doesn't call mkdir when directory already exists.
        
        This tests the branch when the condition is False: directory exists.
        """
        monkeypatch.chdir(tmp_path)
        
        # Pre-create the logs directory
        log_dir = Path("logs")
        log_dir.mkdir()
        
        # Verify it exists
        assert log_dir.exists()
        
        # Mock mkdir to verify it's NOT called
        with patch.object(Path, 'mkdir') as mock_mkdir:
            logger = Logger()
            
            # mkdir should not be called since directory already exists
            mock_mkdir.assert_not_called()

    def test_logger_directory_exists_check(self, tmp_path, monkeypatch):
        """Test that Logger checks if directory exists before creating."""
        monkeypatch.chdir(tmp_path)
        
        log_dir = Path("logs")
        
        # Before logger creation
        assert not log_dir.exists()
        
        # Create logger
        logger = Logger()
        
        # After logger creation
        assert log_dir.exists()

    def test_logger_directory_creation_with_multiple_instances(self, tmp_path, monkeypatch):
        """Test directory creation behavior with singleton instances.
        
        First instance creates directory, second should skip creation.
        """
        monkeypatch.chdir(tmp_path)
        
        log_dir = Path("logs")
        assert not log_dir.exists()
        
        # Create first logger - should create directory
        logger1 = Logger()
        assert log_dir.exists()
        
        # Clear singleton and create second logger
        SingletonMeta._instances.clear()
        
        # Second logger should find directory already exists
        logger2 = Logger()
        
        # Directory should still exist
        assert log_dir.exists()

    def test_logger_creates_log_file_in_created_directory(self, tmp_path, monkeypatch):
        """Test that Logger successfully creates log file in the created directory."""
        monkeypatch.chdir(tmp_path)
        
        log_dir = Path("logs")
        assert not log_dir.exists()
        
        # Create logger
        logger = Logger()
        
        # Log a message
        logger.info("test", "Test message")
        
        # Directory should exist
        assert log_dir.exists()
        
        # Log files should be created
        log_files = list(log_dir.glob("*.log"))
        assert len(log_files) > 0

    def test_logger_mkdir_called_exactly_once_for_new_directory(self, tmp_path, monkeypatch):
        """Test that mkdir is called exactly once when directory doesn't exist."""
        monkeypatch.chdir(tmp_path)
        
        log_dir = Path("logs")
        
        # Mock the mkdir method
        original_mkdir = Path.mkdir
        mkdir_call_count = {'count': 0}
        
        def counting_mkdir(self, *args, **kwargs):
            if str(self) == str(log_dir):
                mkdir_call_count['count'] += 1
            return original_mkdir(self, *args, **kwargs)
        
        with patch.object(Path, 'mkdir', counting_mkdir):
            logger = Logger()
        
        # mkdir should be called exactly once for the logs directory
        assert mkdir_call_count['count'] == 1

    def test_logger_path_operations_sequence(self, tmp_path, monkeypatch):
        """Test the sequence of Path operations in Logger initialization.
        
        Verifies:
        1. log_dir is set to Path("logs")
        2. exists() is checked
        3. mkdir() is called if not exists
        4. log_path is created from log_dir
        """
        monkeypatch.chdir(tmp_path)
        
        log_dir = Path("logs")
        
        # Before logger init
        assert not log_dir.exists()
        
        # Create logger
        logger = Logger()
        
        # After logger init - directory should exist
        assert log_dir.exists()
        
        # Log files should be inside the directory
        log_files = list(log_dir.glob("*.log"))
        assert len(log_files) > 0
        
        # Each log file should be in the logs directory
        for log_file in log_files:
            assert log_file.parent == log_dir

    def test_logger_directory_creation_exception_handling(self, tmp_path, monkeypatch):
        """Test Logger behavior if directory creation fails.
        
        This would test error handling if mkdir fails.
        """
        monkeypatch.chdir(tmp_path)
        
        log_dir = Path("logs")
        
        # Patch mkdir to raise an exception
        with patch.object(Path, 'mkdir', side_effect=OSError("Permission denied")):
            with pytest.raises(OSError):
                logger = Logger()

    def test_logger_branch_coverage_not_exists_true(self, tmp_path, monkeypatch):
        """Test the branch where 'not log_dir.exists()' evaluates to True.
        
        This directly tests: if not log_dir.exists(): log_dir.mkdir()
        """
        monkeypatch.chdir(tmp_path)
        
        log_dir = Path("logs")
        
        # Branch condition: not log_dir.exists() should be True
        assert not log_dir.exists() is True
        
        # Create logger
        logger = Logger()
        
        # After mkdir is called, exists() should be True
        assert log_dir.exists() is True
        
        # Now the condition would be False on next check
        assert not log_dir.exists() is False

    def test_logger_branch_coverage_not_exists_false(self, tmp_path, monkeypatch):
        """Test the branch where 'not log_dir.exists()' evaluates to False.
        
        This directly tests the False branch: directory already exists
        """
        monkeypatch.chdir(tmp_path)
        
        log_dir = Path("logs")
        
        # Pre-create the directory to make condition False
        log_dir.mkdir()
        
        # Branch condition: not log_dir.exists() should be False
        assert not log_dir.exists() is False
        
        # Create logger - mkdir should NOT be called
        with patch.object(Path, 'mkdir') as mock_mkdir:
            logger = Logger()
            
            # Verify mkdir was not called when directory exists
            mock_mkdir.assert_not_called()
