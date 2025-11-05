from abc import ABC, abstractmethod
from pathlib import Path
from queue import Queue
from threading import Event

from utils.logger import get_logger


class Service(ABC):
    """
    Base service class.

    load and warmup are heavy operations and must be called from the main thread before
    any run threads are started. run executes per-session and must return when session_event is set.
    """

    def __init__(self, shutdown_signal: Event):
        self.shutdown_signal = shutdown_signal
        self.logger = get_logger(self.__class__.__name__)

    @abstractmethod
    def load(self) -> None:
        """Load models and heavy resources. Call from main thread."""
        pass

    @abstractmethod
    def warmup(self) -> None:
        """Run lightweight warmup in main thread."""
        pass

    @abstractmethod
    def run(
        self,
        input_queue: Queue,
        output_queue: Queue,
        session_dir: Path,
        session_event: Event,
    ) -> None:
        """Session-scoped run loop. Should export session data before returning."""
        pass

    @abstractmethod
    def export_session_data(self, session_dir: Path) -> None:
        """Export all session data to the given directory."""
        pass
