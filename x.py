from abc import ABC, abstractmethod
from pathlib import Path
from queue import Queue
from threading import Barrier, Event

from src.utils.logger import get_logger
from projectmanager import ProjectManager
from main import StreamingLipsyncApp

class Service(ABC):
    """
    Abstract base class for all services (LLM, TTS, ASR, etc.).
    Defines the lifecycle and ensures consistent logging, synchronization,
    and session data exporting.
    """


    

    def __init__(
        self, output_dir: Path,
        startup_barrier: Barrier,
        shutdown_signal: Event,
        base_dir: Path, 
        models_dir: Path,
    ):
        
        """
        Args:
            output_dir (Path): Root directory where service outputs are stored.
            startup_barrier (Barrier): Synchronization barrier to ensure all services
                                       are loaded and warmed up before starting.
            shutdown_signal (Event): Shared event to signal graceful shutdown across services.
        """
        self.output_dir = output_dir
        self.startup_barrier = startup_barrier
        self.shutdown_signal = shutdown_signal
        # self.logger = get_logger(self.__class__.__name__)
        # self.output_dir.mkdir(parents=True, exist_ok=True)
        self.load(base_dir, models_dir)
        self.warmup()

    @abstractmethod
    def load(self, base_dir, models_dir) -> None:
        """Load models or resources required for this service."""
        project_manager = ProjectManager(base_dir, models_dir)
        self.stream_lipsync_app= StreamingLipsyncApp(project_manager) 


    @abstractmethod
    def warmup(self) -> None:
        """Run any warmup/inference passes required before serving requests."""
        
        pass

    @abstractmethod
    def run(self, input_queue: Queue, output_queue: Queue) -> None:
        """
        Main event loop of the service. Reads from input_queue, processes data,
        writes results to output_queue. Should exit cleanly when self.shutdown_signal is set.
        """

        while not input_queue.empty():
            audio_array = input_queue.get()
            audio_segment = self.stream_lipsync_app.numpy_to_audiosegment(audio_array, sample_rate=24000)
            frames_generator = self.stream_lipsync_app.run(audio_segment)
            for frames in frames_generator:
                # print(frames.shape) ## batch_size, height, width, channels 
                for frame in frames:
                    output_queue.put(frame)  # Stream frames to output queue

    @abstractmethod
    def reset(self) -> None:
        pass

    @abstractmethod
    def export_session_data(self) -> None:
        """
        Export all data generated during the session (text logs, audio files, etc.)
        to self.output_dir. Each service defines its own format.
        """
        pass

    def start(self, input_queue: Queue, output_queue: Queue) -> None:
        """
        Entry point for the service thread.
        Handles load, warmup, synchronization, main loop, and shutdown.
        Args:
            input_queue (Queue): Queue for incoming data/messages.
            output_queue (Queue): Queue for outgoing results.
        """
        try:
            self.logger.info("Waiting at startup barrier")
            self.startup_barrier.wait()

            self.logger.info("Service started")
            self.run(input_queue, output_queue)

        except Exception as e:
            self.logger.exception(f"Fatal error in {self.__class__.__name__}: {e}")
            self.shutdown_signal.set()
            raise
        finally:
            self.logger.info("Service terminated")