# # ==============================================================
# # Global ONNXRuntime configuration
# # ==============================================================
# import os

# os.environ["ORT_DISABLE_PER_SESSION_THREADS"] = "1"
# os.environ["ORT_DISABLE_PER_MODEL_THREADS"] = "1"
# os.environ["ORT_NUM_THREADS"] = "1"
# os.environ["ORT_CUDA_UNIFIED_MEMORY"] = "1"
# os.environ["ORT_DISABLE_MEMORY_ARENA_SHARING"] = "0"
# import torch.cuda
# from contextlib import contextmanager

# from pathlib import Path
# from queue import Empty, Queue
# from threading import Event, Thread
# from time import perf_counter

# import cv2
# import numpy as np
# import opuslib

# from base import Service
# from main import StreamingLipsyncApp
# from projectmanager import ProjectManager

# from utils.constants import (
#     AUDIO_CHANNELS,
#     END_OF_INTERVIEW,
#     INT16_MAX,
#     LIPSYNC_FPS,
#     LIPSYNC_FRAMES_CHANNELS,
#     LIPSYNC_FRAMES_HEIGHT,
#     LIPSYNC_FRAMES_WIDTH,
#     SYSTEM_Q_TIMEOUT,
#     TTS_AUDIO_FORMAT,
#     TTS_OUTPUT_SR,
#     TURN_TOKEN,
#     AudioType,
#     VideoType,
# )
# from utils.paths import LIPSYNC_BASE_DIR, LIPSYNC_MODELS_DIR
# from video_logger import VideoLogger



# class LipSync(Service):
#     def __init__(
#         self,
#         shutdown_signal: Event,
#         device,
#         base_dir: Path = Path("/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync"),
#         models_dir: Path = Path("/home/administrator/disk2/alaa/RT_LaSync/checkpoints"),
#         jpeg_quality: int = 55,
#         encoder_workers: int = 2,
#     ):
#         super().__init__(shutdown_signal)
#         self.base_dir = base_dir
#         self.model_dir = models_dir
#         self.device = device
#         self.frames_width = LIPSYNC_FRAMES_WIDTH
#         self.frames_height = LIPSYNC_FRAMES_HEIGHT
#         self.frames_channels = LIPSYNC_FRAMES_CHANNELS
#         self.fps = LIPSYNC_FPS
#         self.session_done = None

#         self.frame_duration = 1.0 / self.fps
#         self.jpeg_quality = jpeg_quality
#         self.cv2_jpeg_param = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
#         self.encoder_workers = encoder_workers

#         self.cuda_primary_context = None

#         # worker Logic
#         # This queue will hold jobs (client sessions) for the persistent worker
#         # maxsize=1 means it can only handle one client at a time.
#         self.job_queue = Queue(maxsize=1)
#         self.persistent_worker_thread = None

#     def warmup(self) -> None:
#         """Warmup is now handled by the persistent worker in load() now and here we no need"""
#         self.logger.warning("LipSync.warmup() called, but warmup is now handled by the persistent worker.")

#     def export_session_data(self, session_dir: Path) -> None:
#         pass

#     def load_video(self, video_path) -> list[tuple[np.ndarray, np.ndarray]]:
#         assert video_path.exists(), f"Missing reference video: {video_path}"

#         cap = cv2.VideoCapture(str(video_path))

#         frames = []
#         while True:
#             ret, frame = cap.read()
#             if not ret:
#                 break
#             frame = cv2.resize(frame, (self.frames_width, self.frames_height))
#             frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#             frames.append(frame)
#         cap.release()
#         return frames

#     def load(self) -> None:
#         self.logger.info("Loading lipsync model...")

#         # # Establish primary CUDA context
#         # if self.device.type == "cuda":
#         #     # ... (your existing CUDA context setup) ...
#         #     if self.device.index is None:
#         #         device_idx = 0
#         #     else:
#         #         device_idx = self.device.index
#         #     torch.cuda.set_device(device_idx)
#         #     self.cuda_primary_context = torch.cuda.get_device_capability(device_idx)
#         #     _ = torch.zeros(1, device=self.device)
#         #     torch.cuda.synchronize()

#         assert self.base_dir.exists() and self.model_dir.exists()
#         project_manager = ProjectManager(self.base_dir, self.model_dir, self.device.type)
#         self.stream_lipsync_app = StreamingLipsyncApp(project_manager)

#         self.audio_sample_rate = TTS_OUTPUT_SR
#         self.audio_channels = AUDIO_CHANNELS
#         self.samples_per_frame = int(self.audio_sample_rate / self.fps)
#         self.silent_audio = np.zeros((self.samples_per_frame, self.audio_channels), dtype=TTS_AUDIO_FORMAT).reshape(-1)

#         ref_video_path = self.base_dir.joinpath("data", "ref_videos", "part3.mp4")
#         self.idle_frames = self.load_video(ref_video_path)

#         assert len(self.idle_frames), f"Failed to load any idle frames from: {ref_video_path}"

#         self.logger.info(f"Loaded {len(self.idle_frames)} idle frames from {ref_video_path}")

#         # : Start the worker on load() ===
#         self.logger.info("Models loaded. Starting persistent hot worker...")
#         self.persistent_worker_thread = Thread(target=self._persistent_worker_loop)
#         self.persistent_worker_thread.start()

#         self.logger.info("LipSync service is loaded and worker is warming up in background.")

#     def _persistent_worker_loop(self):
#         """
#         This is the single, long-running thread.
#         It warms up ONCE, then processes client sessions as they come in.
#         """
#         self.logger.info("Persistent worker thread started.")

#         with self.cuda_context():
#             # here warmup in the background

#             self.logger.info("Worker: Warming up LipSync pipeline...")
#             t_warmup_start = perf_counter()
#             try:
#                 # This call warms up the CUDA context for THIS thread
#                 self.stream_lipsync_app.lipsync_block.warmup()
#                 t_warmup_end = perf_counter()
#                 self.logger.info(f"✅ Worker is Ready. Warmup took {(t_warmup_end - t_warmup_start):.2f}s ✅✅✅")
#             except Exception as e:
#                 self.logger.exception(f"CRITICAL: Persistent worker warmup failed: {e}")
#                 return  # This worker is dead

#             # --- job loop ---
#             self.logger.info("Worker is ready and waiting for a session.")
#             while not self.shutdown_signal.is_set():
#                 try:
#                     # Wait for the main 'run' method to give us a client's queues
#                     job = self.job_queue.get(timeout=1.0)

#                     if job is None:  # Just looping
#                         continue

#                     # We got a job!
#                     input_queue, output_queue, session_dir, session_event = job
#                     self.logger.info(f"Worker picked up new session: {session_dir}")

#                     # Run the actual inference loop for this client
#                     # This call will block until the client session is finished
#                     self._process_client_session(input_queue, output_queue, session_dir, session_event)

#                     self.logger.info(f"Worker finished session. Returning to pool.")

#                 except Empty:
#                     # Just looping, waiting for a job
#                     continue
#                 except Exception as e:
#                     self.logger.exception(f"Error in persistent worker job loop: {e}")
#                     # Try to recover by waiting for the next job

#         self.logger.info("Persistent worker thread shutting down.")

#     def run(self, input_queue: Queue[AudioType], output_queue: Queue, session_dir: Path, session_event: Event):
#         """
#         This function is now called by the main thread when a client connects.
#         It NO LONGER does the work. It just submits the job to the hot worker.
#         """
#         print(f"\n\n __________________Client connected: {session_dir} ___________________\n\n")

#         if not self.persistent_worker_thread or not self.persistent_worker_thread.is_alive():
#             self.logger.error("Persistent worker is not running. Cannot process request.")
#             session_event.set()
#             return

#         try:
#             # === NEW: Submit the job to the hot worker ===
#             job = (input_queue, output_queue, session_dir, session_event)
#             # This will block if the worker is already busy (maxsize=1)
#             self.job_queue.put(job, timeout=5.0)
#             self.logger.info("Session submitted to the hot worker pool.")

#             # Now, this 'run' thread just waits until the session is done.
#             # The _persistent_worker_loop is doing all the processing.
#             session_event.wait()
#             self.logger.info(f"Session {session_dir} is complete. 'run' method exiting.")

#         except Exception as e:
#             self.logger.exception(f"Failed to submit job to worker: {e}")
#             session_event.set()

#     def _process_client_session(
            
#         self, input_queue: Queue[AudioType], output_queue: Queue, session_dir: Path, session_event: Event
#     ):
#         """
#         This is the *actual* inference loop, formerly the main part of 'run'.
#         It runs *inside* the persistent worker thread.
#         """
#         encode_queue: Queue = Queue()
#         encoder_thread = Thread(
#             target=self._encoder_worker, args=(encode_queue, output_queue, session_dir, session_event)
#         )

#         encoder_thread.start()

#         mic_enabled = False
#         ref_idx = 0

#         # for _ in range(self.fps * 10):
#         #     ref_idx = self._insert_idle_frame(encode_queue, ref_idx, mic_enabled)

#         # Note: No warmup here! It's already done.
#         self.logger.info("Worker starting processing loop for client, ready for audio.")

#         while not session_event.is_set() and not self.shutdown_signal.is_set():
#             try:
#                 # === THIS 'GET' IS NOW INSTANTLY HOT ===
#                 item = input_queue.get(timeout=SYSTEM_Q_TIMEOUT)

#                 if item is TURN_TOKEN:
#                     self.logger.warning("Received TURN_TOKEN")
#                     mic_enabled = not mic_enabled
#                     encode_queue.put(item)
#                     ref_idx = self._insert_idle_frame(encode_queue, ref_idx, mic_enabled)
#                     continue

#                 elif item is END_OF_INTERVIEW:
#                     self.logger.warning("Received END_OF_INTERVIEW")
#                     encode_queue.put(item)
#                     break  # Break from this client's loop

#                 if item.dtype != TTS_AUDIO_FORMAT:
#                     item = item.astype(TTS_AUDIO_FORMAT) / INT16_MAX
#                     # here data of audio is np.float32

#                 t0 = perf_counter()
#                 audio_segment = self.stream_lipsync_app.numpy_to_audiosegment(item, sample_rate=self.audio_sample_rate)
#                 # frames_generator = self.stream_lipsync_app.run(audio_segment)
                
#                 # We tell the pipeline to start generating from this frame.
#                 frames_generator = self.stream_lipsync_app.run(
#                     audio_segment, 
#                     start_frame_pointer=ref_idx  # <-- NEW PARAMETER
#                 )

#                 for frames_batch, audio_chunk in frames_generator:
#                     # === FASTER CTRL+C / SHUTDOWN CHECK ===
#                     if session_event.is_set() or self.shutdown_signal.is_set():
#                         self.logger.warning("Shutdown detected mid-chunk, stopping generation.")
#                         break  # Breaks from the inner 'for' loop

#                     assert audio_chunk is not None
#                     samples = np.array(audio_chunk.get_array_of_samples(), dtype=np.int16)
#                     if self.audio_channels > 1:
#                         samples = samples.reshape(-1, self.audio_channels)
#                     assert samples.ndim == 1
#                     audio_slices = np.array_split(samples, len(frames_batch), axis=0)
#                     for frame_rgb, audio_slice in zip(frames_batch, audio_slices):
#                         encode_queue.put((audio_slice, frame_rgb))

# # === FIX PART 2: Get the new pointer OUT ===
#                 # After the loop, the pipeline's internal pointer is updated.
#                 # We sync our loop's 'ref_idx' to match it.
#                 ref_idx = self.stream_lipsync_app.lipsync_block.pipeline.frame_pointer
               
               
#                 elapsed_ms = (perf_counter() - t0) * 1_000
#                 self.logger.debug(f"Processed chunk of len {len(audio_segment):.2f}ms in {elapsed_ms:.2f}ms")

#             except Empty:
#                 ref_idx = self._insert_idle_frame(encode_queue, ref_idx, mic_enabled)
#             except Exception as e:
#                 self.logger.exception(f"Recoverable error in client session: {e}")
#                 break  # Stop processing for this client

#         encoder_thread.join(timeout=1)
#         self.logger.info(f"Client processing finished for {session_dir}.")

#     def _insert_idle_frame(self, encode_queue: Queue, ref_idx: int, mic_enabled: bool = False):
#         # (This is your existing helper function, unchanged)
#         encode_queue.put((self.silent_audio, self.idle_frames[ref_idx]))
#         return (ref_idx + 1) % len(self.idle_frames)

#     def _encoder_worker(
#         self, encode_queue: Queue[VideoType], output_queue: Queue, session_dir: Path, session_event: Event
#     ):
#         # (This is your existing helper function, unchanged)
#         logger_queue = Queue()
#         video_logger = VideoLogger(self.shutdown_signal, video_output_name="Lipsync.mp4", mode="av")
#         Thread(target=video_logger.run, args=(logger_queue, None, session_dir, session_event)).start()

#         opus_encoder = opuslib.Encoder(TTS_OUTPUT_SR, 1, opuslib.APPLICATION_AUDIO)
#         while not session_event.is_set() and not self.shutdown_signal.is_set():
#             try:
#                 item = encode_queue.get(timeout=SYSTEM_Q_TIMEOUT)

#                 if item is TURN_TOKEN:
#                     self.logger.warning("Received TURN_TOKEN")
#                     output_queue.put(item)
#                     continue
#                 elif item is END_OF_INTERVIEW:
#                     self.logger.warning("Received END_OF_INTERVIEW")
#                     output_queue.put(item)
#                     break

#                 audio_np, frame_rgb = item

#                 logger_queue.put(item)

#                 jpeg_frame = cv2.imencode(".jpg", cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR), self.cv2_jpeg_param)[1]
#                 encoded_audio = opus_encoder.encode(audio_np.astype(np.int16).tobytes(), len(audio_np))
#                 output_queue.put((encoded_audio, jpeg_frame.tobytes()))
#             except Empty:
#                 continue
#             except Exception as e:
#                 self.logger.exception(f"Recoverable error in LipSync encoder worker: {e}")
#                 break

#     @contextmanager
#     def cuda_context(self):
#         """Context manager to ensure CUDA context is active"""
#         if self.device.type == "cuda":
#             device_idx = self.device.index if self.device.index is not None else 0
#             torch.cuda.set_device(device_idx)
#         yield


# def test_lipsync_fps(tmp_path: Path, wav_path: Path, device):
#     import threading
#     import time
#     import librosa
#     import soundfile as sf

#     shutdown_signal = threading.Event()
#     session_event = threading.Event()
#     input_q = Queue()
#     output_q = Queue()
#     session_dir = tmp_path

#     data, sr = sf.read(str(wav_path), always_2d=True)
#     if sr != TTS_OUTPUT_SR:
#         data = librosa.resample(data.T, orig_sr=sr, target_sr=TTS_OUTPUT_SR).T
#     wav_np = data.astype(TTS_AUDIO_FORMAT)

#     print("--- Loading Service (This will trigger background warmup) ---")
#     svc = LipSync(shutdown_signal, device)
#     svc.load()
#     print("--- Service Loaded. Worker is warming up. ---")

#     # Give the worker a few seconds to warm up before we start the test
#     # In a real app, you'd have a health check to see if the worker is hot
#     print("Waiting 15s for worker to get hot...")
#     time.sleep(15)
#     print("--- Starting Test Thread (svc.run) ---")

#     # svc.run will now block until the session is over
#     thread = threading.Thread(target=svc.run, args=(input_q, output_q, session_dir, session_event))
#     thread.start()

#     start_time = time.perf_counter()
#     first_frame_time = None
#     frame_count = 0
#     MAX_FRAMES = 1000  # Stop after 1000 frames for this test

#     try:
#         # --- Put your audio chunks ---
#         input_q.put(wav_np)
#         input_q.put(wav_np)
#         input_q.put(wav_np)

#         # --- Send the "clean stop" signal ---
#         print("All audio sent. Sending END_OF_INTERVIEW signal...")
#         input_q.put(END_OF_INTERVIEW)

#         # --- Listen for results ---
#         while True:
#             try:
#                 item = output_q.get(timeout=1)

#                 if item is END_OF_INTERVIEW:
#                     print("Worker acknowledged END_OF_INTERVIEW. Main thread stopping.")
#                     break

#                 if item is TURN_TOKEN:
#                     continue

#                 if first_frame_time is None:
#                     first_frame_time = time.perf_counter()
#                     ttfb_ms = (first_frame_time - start_time) * 1000
#                     print(f"!!! Time to first batch: {ttfb_ms:.2f} ms !!!")

#                 frame_count += 1
#                 if frame_count >= MAX_FRAMES:
#                     print(f"Reached max frames ({MAX_FRAMES}). Stopping test.")
#                     break

#             except Empty:
#                 if not thread.is_alive() or session_event.is_set():
#                     print("Worker thread finished. Stopping.")
#                     break
#                 continue

#     except KeyboardInterrupt:
#         print("\nCtrl+C detected! Telling worker thread to stop...")

#     finally:
#         # This 'finally' block runs for BOTH a clean stop AND a Ctrl+C stop
#         print("Setting shutdown events and joining thread...")
#         session_event.set()  # Tell the client session to end
#         shutdown_signal.set()  # Tell the whole service (and worker) to end
#         thread.join(timeout=5)  # Wait for the 'run' method to exit

#         # Also wait for the persistent worker to die
#         if svc.persistent_worker_thread:
#             print("Joining persistent worker thread...")
#             svc.persistent_worker_thread.join(timeout=5)

#     elapsed = time.perf_counter() - start_time
#     fps = frame_count / elapsed if elapsed > 0 else 0

#     print("\n--- TEST RESULTS ---")
#     print(f"Frames: {frame_count}")
#     print(f"Elapsed: {elapsed:.2f}s")
#     print(f"FPS: {fps:.2f}")
#     if first_frame_time:
#         ttfb_ms = (first_frame_time - start_time) * 1000
#         print(f"Time to first batch: {ttfb_ms:.2f} ms")
#     else:
#         print("Time to first batch: N/A (no frames received)")
#     print("Test finished.")




# if __name__ == "__main__":
#     import torch

#     test_lipsync_fps(
#         tmp_path=Path("./out"),
#         wav_path=Path("/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/data/Scene/segment3.wav"),
#         device=torch.device("cuda"),
#     )













# ==============================================================
# Global ONNXRuntime configuration
# ==============================================================
import os

os.environ["ORT_DISABLE_PER_SESSION_THREADS"] = "1"
os.environ["ORT_DISABLE_PER_MODEL_THREADS"] = "1"
os.environ["ORT_NUM_THREADS"] = "1"
os.environ["ORT_CUDA_UNIFIED_MEMORY"] = "1"
os.environ["ORT_DISABLE_MEMORY_ARENA_SHARING"] = "0"
import torch.cuda
from contextlib import contextmanager

from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from time import perf_counter

import cv2
import numpy as np
import opuslib

from base import Service
from main import StreamingLipsyncApp
from projectmanager import ProjectManager

from utils.constants import (
    AUDIO_CHANNELS,
    END_OF_INTERVIEW,
    INT16_MAX,
    LIPSYNC_FPS,
    LIPSYNC_FRAMES_CHANNELS,
    LIPSYNC_FRAMES_HEIGHT,
    LIPSYNC_FRAMES_WIDTH,
    SYSTEM_Q_TIMEOUT,
    TTS_AUDIO_FORMAT,
    TTS_OUTPUT_SR,
    TURN_TOKEN,
    AudioType,
    VideoType,
)
from utils.paths import LIPSYNC_BASE_DIR, LIPSYNC_MODELS_DIR
from video_logger import VideoLogger



class LipSync(Service):
    def __init__(
        self,
        shutdown_signal: Event,
        device,
        base_dir: Path = Path("/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync"),
        models_dir: Path = Path("/home/administrator/disk2/alaa/RT_LaSync/checkpoints"),
        jpeg_quality: int = 55,
        encoder_workers: int = 2,
    ):
        super().__init__(shutdown_signal)
        self.base_dir = base_dir
        self.model_dir = models_dir
        self.device = device
        self.frames_width = LIPSYNC_FRAMES_WIDTH
        self.frames_height = LIPSYNC_FRAMES_HEIGHT
        self.frames_channels = LIPSYNC_FRAMES_CHANNELS
        self.fps = LIPSYNC_FPS
        self.session_done = None

        self.frame_duration = 1.0 / self.fps
        self.jpeg_quality = jpeg_quality
        self.cv2_jpeg_param = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        self.encoder_workers = encoder_workers

        self.cuda_primary_context = None

        # worker Logic
        # This queue will hold jobs (client sessions) for the persistent worker
        # maxsize=1 means it can only handle one client at a time.
        self.job_queue = Queue(maxsize=1)
        self.persistent_worker_thread = None

    def warmup(self) -> None:
        """Warmup is now handled by the persistent worker in load() now and here we no need"""
        self.logger.warning("LipSync.warmup() called, but warmup is now handled by the persistent worker.")

    def export_session_data(self, session_dir: Path) -> None:
        pass

    def load_video(self, video_path) -> list[tuple[np.ndarray, np.ndarray]]:
        assert video_path.exists(), f"Missing reference video: {video_path}"

        cap = cv2.VideoCapture(str(video_path))

        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (self.frames_width, self.frames_height))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        cap.release()
        return frames

    def load(self) -> None:
        self.logger.info("Loading lipsync model...")

        # # Establish primary CUDA context
        # if self.device.type == "cuda":
        #     # ... (your existing CUDA context setup) ...
        #     if self.device.index is None:
        #         device_idx = 0
        #     else:
        #         device_idx = self.device.index
        #     torch.cuda.set_device(device_idx)
        #     self.cuda_primary_context = torch.cuda.get_device_capability(device_idx)
        #     _ = torch.zeros(1, device=self.device)
        #     torch.cuda.synchronize()

        assert self.base_dir.exists() and self.model_dir.exists()
        project_manager = ProjectManager(self.base_dir, self.model_dir, self.device.type)
        self.stream_lipsync_app = StreamingLipsyncApp(project_manager)

        self.audio_sample_rate = TTS_OUTPUT_SR
        self.audio_channels = AUDIO_CHANNELS
        self.samples_per_frame = int(self.audio_sample_rate / self.fps)
        self.silent_audio = np.zeros((self.samples_per_frame, self.audio_channels), dtype=TTS_AUDIO_FORMAT).reshape(-1)

        ref_video_path = self.base_dir.joinpath("data", "ref_videos", "ref_video.mp4")
        self.idle_frames = self.load_video(ref_video_path)

        assert len(self.idle_frames), f"Failed to load any idle frames from: {ref_video_path}"

        self.logger.info(f"Loaded {len(self.idle_frames)} idle frames from {ref_video_path}")

        # : Start the worker on load() ===
        self.logger.info("Models loaded. Starting persistent hot worker...")
        self.persistent_worker_thread = Thread(target=self._persistent_worker_loop)
        self.persistent_worker_thread.start()

        self.logger.info("LipSync service is loaded and worker is warming up in background.")

    def _persistent_worker_loop(self):
        """
        This is the single, long-running thread.
        It warms up ONCE, then processes client sessions as they come in.
        """
        self.logger.info("Persistent worker thread started.")

        with self.cuda_context():
            # here warmup in the background

            self.logger.info("Worker: Warming up LipSync pipeline...")
            t_warmup_start = perf_counter()
            try:
                # This call warms up the CUDA context for THIS thread
                self.stream_lipsync_app.lipsync_block.warmup()
                t_warmup_end = perf_counter()
                self.logger.info(f"✅ Worker is Ready. Warmup took {(t_warmup_end - t_warmup_start):.2f}s ✅✅✅")
            except Exception as e:
                self.logger.exception(f"CRITICAL: Persistent worker warmup failed: {e}")
                return  # This worker is dead

            # --- job loop ---
            self.logger.info("Worker is ready and waiting for a session.")
            while not self.shutdown_signal.is_set():
                try:
                    # Wait for the main 'run' method to give us a client's queues
                    job = self.job_queue.get(timeout=1.0)

                    if job is None:  # Just looping
                        continue

                    # We got a job!
                    input_queue, output_queue, session_dir, session_event = job
                    self.logger.info(f"Worker picked up new session: {session_dir}")

                    # Run the actual inference loop for this client
                    # This call will block until the client session is finished
                    self._process_client_session(input_queue, output_queue, session_dir, session_event)

                    self.logger.info(f"Worker finished session. Returning to pool.")

                except Empty:
                    # Just looping, waiting for a job
                    continue
                except Exception as e:
                    self.logger.exception(f"Error in persistent worker job loop: {e}")
                    # Try to recover by waiting for the next job

        self.logger.info("Persistent worker thread shutting down.")

    def run(self, input_queue: Queue[AudioType], output_queue: Queue, session_dir: Path, session_event: Event):
        """
        This function is now called by the main thread when a client connects.
        It NO LONGER does the work. It just submits the job to the hot worker.
        """
        print(f"\n\n __________________Client connected: {session_dir} ___________________\n\n")

        if not self.persistent_worker_thread or not self.persistent_worker_thread.is_alive():
            self.logger.error("Persistent worker is not running. Cannot process request.")
            session_event.set()
            return

        try:
            # === NEW: Submit the job to the hot worker ===
            job = (input_queue, output_queue, session_dir, session_event)
            # This will block if the worker is already busy (maxsize=1)
            self.job_queue.put(job, timeout=5.0)
            self.logger.info("Session submitted to the hot worker pool.")

            # Now, this 'run' thread just waits until the session is done.
            # The _persistent_worker_loop is doing all the processing.
            session_event.wait()
            self.logger.info(f"Session {session_dir} is complete. 'run' method exiting.")

        except Exception as e:
            self.logger.exception(f"Failed to submit job to worker: {e}")
            session_event.set()

    def _process_client_session(
        self, input_queue: Queue[AudioType], output_queue: Queue, session_dir: Path, session_event: Event
    ):
        """
        This is the *actual* inference loop, formerly the main part of 'run'.
        It runs *inside* the persistent worker thread.
        """
        encode_queue: Queue = Queue()
        encoder_thread = Thread(
            target=self._encoder_worker, args=(encode_queue, output_queue, session_dir, session_event)
        )
        encoder_thread.start()

        mic_enabled = False
        ref_idx = 0

        for _ in range(self.fps * 10):
            ref_idx = self._insert_idle_frame(encode_queue, ref_idx, mic_enabled)

        # Note: No warmup here! It's already done.
        self.logger.info("Worker starting processing loop for client, ready for audio.")

        while not session_event.is_set() and not self.shutdown_signal.is_set():
            try:
                # === THIS 'GET' IS NOW INSTANTLY HOT ===
                item = input_queue.get(timeout=SYSTEM_Q_TIMEOUT)

                if item is TURN_TOKEN:
                    self.logger.warning("Received TURN_TOKEN")
                    mic_enabled = not mic_enabled
                    encode_queue.put(item)
                    ref_idx = self._insert_idle_frame(encode_queue, ref_idx, mic_enabled)
                    continue

                elif item is END_OF_INTERVIEW:
                    self.logger.warning("Received END_OF_INTERVIEW")
                    encode_queue.put(item)
                    break  # Break from this client's loop

                if item.dtype != TTS_AUDIO_FORMAT:
                    item = item.astype(TTS_AUDIO_FORMAT) / INT16_MAX
                    # here data of audio is np.float32

                t0 = perf_counter()
                audio_segment = self.stream_lipsync_app.numpy_to_audiosegment(item, sample_rate=self.audio_sample_rate)
                frames_generator = self.stream_lipsync_app.run(audio_segment)

                for frames_batch, audio_chunk in frames_generator:
                    # === FASTER CTRL+C / SHUTDOWN CHECK ===
                    if session_event.is_set() or self.shutdown_signal.is_set():
                        self.logger.warning("Shutdown detected mid-chunk, stopping generation.")
                        break  # Breaks from the inner 'for' loop

                    assert audio_chunk is not None
                    samples = np.array(audio_chunk.get_array_of_samples(), dtype=np.int16)
                    if self.audio_channels > 1:
                        samples = samples.reshape(-1, self.audio_channels)
                    assert samples.ndim == 1
                    audio_slices = np.array_split(samples, len(frames_batch), axis=0)
                    for frame_rgb, audio_slice in zip(frames_batch, audio_slices):
                        encode_queue.put((audio_slice, frame_rgb))

                elapsed_ms = (perf_counter() - t0) * 1_000
                self.logger.debug(f"Processed chunk of len {len(audio_segment):.2f}ms in {elapsed_ms:.2f}ms")

            except Empty:
                ref_idx = self._insert_idle_frame(encode_queue, ref_idx, mic_enabled)
            except Exception as e:
                self.logger.exception(f"Recoverable error in client session: {e}")
                break  # Stop processing for this client

        encoder_thread.join(timeout=1)
        self.logger.info(f"Client processing finished for {session_dir}.")

    def _insert_idle_frame(self, encode_queue: Queue, ref_idx: int, mic_enabled: bool = False):
        # (This is your existing helper function, unchanged)
        encode_queue.put((self.silent_audio, self.idle_frames[ref_idx]))
        return (ref_idx + 1) % len(self.idle_frames)

    def _encoder_worker(
        self, encode_queue: Queue[VideoType], output_queue: Queue, session_dir: Path, session_event: Event
    ):
        # (This is your existing helper function, unchanged)
        logger_queue = Queue()
        video_logger = VideoLogger(self.shutdown_signal, video_output_name="Lipsync.mp4", mode="av")
        Thread(target=video_logger.run, args=(logger_queue, None, session_dir, session_event)).start()

        opus_encoder = opuslib.Encoder(TTS_OUTPUT_SR, 1, opuslib.APPLICATION_AUDIO)
        while not session_event.is_set() and not self.shutdown_signal.is_set():
            try:
                item = encode_queue.get(timeout=SYSTEM_Q_TIMEOUT)

                if item is TURN_TOKEN:
                    self.logger.warning("Received TURN_TOKEN")
                    output_queue.put(item)
                    continue
                elif item is END_OF_INTERVIEW:
                    self.logger.warning("Received END_OF_INTERVIEW")
                    output_queue.put(item)
                    break

                audio_np, frame_rgb = item

                logger_queue.put(item)

                jpeg_frame = cv2.imencode(".jpg", cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR), self.cv2_jpeg_param)[1]
                encoded_audio = opus_encoder.encode(audio_np.astype(np.int16).tobytes(), len(audio_np))
                output_queue.put((encoded_audio, jpeg_frame.tobytes()))
            except Empty:
                continue
            except Exception as e:
                self.logger.exception(f"Recoverable error in LipSync encoder worker: {e}")
                break

    @contextmanager
    def cuda_context(self):
        """Context manager to ensure CUDA context is active"""
        if self.device.type == "cuda":
            device_idx = self.device.index if self.device.index is not None else 0
            torch.cuda.set_device(device_idx)
        yield


def test_lipsync_fps(tmp_path: Path, wav_path: Path, device):
    import threading
    import time
    import librosa
    import soundfile as sf

    shutdown_signal = threading.Event()
    session_event = threading.Event()
    input_q = Queue()
    output_q = Queue()
    session_dir = tmp_path

    data, sr = sf.read(str(wav_path), always_2d=True)
    if sr != TTS_OUTPUT_SR:
        data = librosa.resample(data.T, orig_sr=sr, target_sr=TTS_OUTPUT_SR).T
    wav_np = data.astype(TTS_AUDIO_FORMAT)

    print("--- Loading Service (This will trigger background warmup) ---")
    svc = LipSync(shutdown_signal, device)
    svc.load()
    print("--- Service Loaded. Worker is warming up. ---")

    # Give the worker a few seconds to warm up before we start the test
    # In a real app, you'd have a health check to see if the worker is hot
    print("Waiting 15s for worker to get hot...")
    time.sleep(15)
    print("--- Starting Test Thread (svc.run) ---")

    # svc.run will now block until the session is over
    thread = threading.Thread(target=svc.run, args=(input_q, output_q, session_dir, session_event))
    thread.start()

    start_time = time.perf_counter()
    first_frame_time = None
    frame_count = 0
    MAX_FRAMES = 1000  # Stop after 1000 frames for this test

    try:
        # --- Put your audio chunks ---
        input_q.put(wav_np)
        input_q.put(wav_np)
        input_q.put(wav_np)

        # --- Send the "clean stop" signal ---
        print("All audio sent. Sending END_OF_INTERVIEW signal...")
        input_q.put(END_OF_INTERVIEW)

        # --- Listen for results ---
        while True:
            try:
                item = output_q.get(timeout=1)

                if item is END_OF_INTERVIEW:
                    print("Worker acknowledged END_OF_INTERVIEW. Main thread stopping.")
                    break

                if item is TURN_TOKEN:
                    continue

                if first_frame_time is None:
                    first_frame_time = time.perf_counter()
                    ttfb_ms = (first_frame_time - start_time) * 1000
                    print(f"!!! Time to first batch: {ttfb_ms:.2f} ms !!!")

                frame_count += 1
                if frame_count >= MAX_FRAMES:
                    print(f"Reached max frames ({MAX_FRAMES}). Stopping test.")
                    break

            except Empty:
                if not thread.is_alive() or session_event.is_set():
                    print("Worker thread finished. Stopping.")
                    break
                continue

    except KeyboardInterrupt:
        print("\nCtrl+C detected! Telling worker thread to stop...")

    finally:
        # This 'finally' block runs for BOTH a clean stop AND a Ctrl+C stop
        print("Setting shutdown events and joining thread...")
        session_event.set()  # Tell the client session to end
        shutdown_signal.set()  # Tell the whole service (and worker) to end
        thread.join(timeout=5)  # Wait for the 'run' method to exit

        # Also wait for the persistent worker to die
        if svc.persistent_worker_thread:
            print("Joining persistent worker thread...")
            svc.persistent_worker_thread.join(timeout=5)

    elapsed = time.perf_counter() - start_time
    fps = frame_count / elapsed if elapsed > 0 else 0

    print("\n--- TEST RESULTS ---")
    print(f"Frames: {frame_count}")
    print(f"Elapsed: {elapsed:.2f}s")
    print(f"FPS: {fps:.2f}")
    if first_frame_time:
        ttfb_ms = (first_frame_time - start_time) * 1000
        print(f"Time to first batch: {ttfb_ms:.2f} ms")
    else:
        print("Time to first batch: N/A (no frames received)")
    print("Test finished.")


if __name__ == "__main__":
    import torch

    test_lipsync_fps(
        tmp_path=Path("./logs"),
        wav_path=Path("/home/administrator/disk2/alaa/RT_LaSync/issue_wave.wav"),
        device=torch.device("cuda"),
    )