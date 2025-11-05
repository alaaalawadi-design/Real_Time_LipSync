# ==============================================================
# Global ONNXRuntime configuration (must run before any imports)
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
        models_dir: Path = Path("/home/administrator/disk2/alaa/RT_LaSync/checkpoints"),jpeg_quality: int = 55,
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

    # def warmup(self) -> None:
    #     # self.stream_lipsync_app.lipsync_block.warmup()
    #     # import librosa

    #     # wav_path = Path("/home/ai7/Realtime_Lipsync/CyHireICT/resources/tts/dina_dash_denoised.wav")
    #     # wav_np, _ = librosa.load(wav_path, sr=self.audio_sample_rate, dtype=np.int16)
    #     # assert wav_np.dtype == np.int16

    #     # audio_segment = self.stream_lipsync_app.numpy_to_audiosegment(wav_np, sample_rate=self.audio_sample_rate)
    #     # frames_generator = self.stream_lipsync_app.run(audio_segment)
    #     # for f in
    #  frames_generator:

    #     pass

    def warmup(self) -> None:
        """Perform warmup during initialization to avoid first-chunk latency"""
        self.logger.warning("LipSync.warmup() called, but warmup should happen in run() thread.")        # self.stream_lipsync_app.lipsync_block.warmup()
        # self.logger.info("Lipsync warmup complete")


    def export_session_data(self, session_dir: Path) -> None:
        pass

    def load(self) -> None:
        self.logger.info("Loading lipsync model")
        
        # Establish primary CUDA context
        if self.device.type == "cuda":
            # Get device index - handle both "cuda" and "cuda:0" formats
            if self.device.index is None:
                device_idx = 0  # Default to first GPU
            else:
                device_idx = self.device.index
                
            # Set the device using the index
            torch.cuda.set_device(device_idx)
            
            # Get device capability using the index
            self.cuda_primary_context = torch.cuda.get_device_capability(device_idx)
            
            # Force initialization of CUDA runtime
            _ = torch.zeros(1, device=self.device)
            torch.cuda.synchronize()


        assert self.base_dir.exists() and self.model_dir.exists()
        project_manager = ProjectManager(self.base_dir, self.model_dir, self.device.type)
        self.stream_lipsync_app = StreamingLipsyncApp(project_manager)

        ref_video_path = self.base_dir.joinpath("data", "ref_videos", "ref_video.mp4")
        assert ref_video_path.exists(), f"Missing reference video: {ref_video_path}"
        cap = cv2.VideoCapture(str(ref_video_path))
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (self.frames_width, self.frames_height))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        cap.release()
        self.idle_frames = frames

        assert len(self.idle_frames), f"Failed to load any idle frames from: {ref_video_path}"

        self.audio_sample_rate = TTS_OUTPUT_SR
        self.audio_channels = AUDIO_CHANNELS
        self.samples_per_frame = int(self.audio_sample_rate / self.fps)
        silent = np.zeros((self.samples_per_frame, self.audio_channels), dtype=TTS_AUDIO_FORMAT)
        self.silent_audio = silent.reshape(-1)
        self.logger.info(f"Loaded {len(self.idle_frames)} idle frames from {ref_video_path}")
        # self.warmup()

        self.logger.info("Models loaded and warmed up")


    def _insert_idle_frame(self, encode_queue: Queue, ref_idx: int, mic_enabled: bool = False):
        # self.logger.debug("Inserting idle frame")
        # frame = self.idle_frames[ref_idx].copy()
        # color = (0, 255, 0) if mic_enabled else (0, 0, 255)
        # cv2.circle(frame, (20, 20), 10, color, -1)
        encode_queue.put((self.silent_audio, self.idle_frames[ref_idx]))
        return (ref_idx + 1) % len(self.idle_frames)

    def _encoder_worker(
        self, encode_queue: Queue[VideoType], output_queue: Queue, session_dir: Path, session_event: Event
    ):
        video_queue = Queue()
        video_logger = VideoLogger(self.shutdown_signal, video_output_name="Lipsync.mp4", mode="av")
        Thread(target=video_logger.run, args=(video_queue, None, session_dir, session_event)).start()

        opus_encoder = opuslib.Encoder(TTS_OUTPUT_SR, 1, opuslib.APPLICATION_AUDIO)
        while not session_event.is_set() and not self.shutdown_signal.is_set():
            try:
                item = encode_queue.get(timeout=SYSTEM_Q_TIMEOUT)
                # self.logger.debug("Encoder worker got item from encode_queue")

                if item is TURN_TOKEN:
                    self.logger.warning("Received TURN_TOKEN")
                    output_queue.put(item)
                    continue
                elif item is END_OF_INTERVIEW:
                    self.logger.warning("Received END_OF_INTERVIEW")
                    output_queue.put(item)
                    break

                # float32 chunk, sr24k, RGB np.ndarray
                audio_np, frame_rgb = item

                # h, w = frame_rgb.shape[:2]
                # frame_rgb = cv2.resize(frame_rgb, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                # frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

                # assert (
                #     frame_bgr.shape[0] == self.frames_height
                #     and frame_bgr.shape[1] == self.frames_width
                #     and frame_bgr.shape[2] == self.frames_channels
                # ), (
                #     f"Expected frame shape: {self.frames_width}x{self.frames_height}x{self.frames_channels} "
                #     f"Got {frame_bgr.shape}"
                # )
                # assert frame_bgr.dtype == LIPSYNC_FRAMES_FORMAT, (
                #     f"Expected frame dtype {LIPSYNC_FRAMES_FORMAT}, got {frame_bgr.dtype}"
                # )
                # convert audio from float32 to int16
                # video logger
                video_queue.put(item)
                # video bridge

                jpeg_frame = cv2.imencode(".jpg", cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR), self.cv2_jpeg_param)[1]
                encoded_audio = opus_encoder.encode(audio_np.astype(np.int16).tobytes(), len(audio_np))
                output_queue.put((encoded_audio, jpeg_frame.tobytes()))
            except Empty:
                continue
            except Exception as e:
                self.logger.exception(f"Recoverable error in LipSync encoder worker: {e}")
                break

    def run(self, input_queue: Queue[AudioType], output_queue: Queue, session_dir: Path, session_event: Event):
        
        print("\n\n __________________Hello Here in Running Mode ___________________\n\n")

        with self.cuda_context():


            #  warm up the pipeline *in this thread*
            #  before we start processing items from the queue.
            # ================================================================
            self.logger.info("Warming up LipSync pipeline in run-thread...")
            t_warmup_start = perf_counter()
            try:
                # This call warms up the CUDA context for THIS thread (Thread B)
                self.stream_lipsync_app.lipsync_block.warmup() 
                t_warmup_end = perf_counter()
                self.logger.info(f" LipSync pipeline is HOT. Warmup took {(t_warmup_end - t_warmup_start):.2f}s")
            except Exception as e:
                self.logger.exception(f"CRITICAL: LipSync warmup failed: {e}")
                # You might want to shut down if warmup fails
                session_event.set()
                return
            # ================================================================
            
            
            encode_queue: Queue = Queue()
            encoder_thread = Thread(
                target=self._encoder_worker, args=(encode_queue, output_queue, session_dir, session_event)
            )
            encoder_thread.start()
            #! temp to bypass encoding
            # encode_queue = output_queue

            mic_enabled = False
            ref_idx = 0

            for _ in range(self.fps * 10):
                ref_idx = self._insert_idle_frame(encode_queue, ref_idx, mic_enabled)
            self.logger.info("LipSync is warmed up and entering processing loop, ready for audio.")
            
            while not session_event.is_set() and not self.shutdown_signal.is_set():
                try:
                    item = input_queue.get(timeout=SYSTEM_Q_TIMEOUT)

                    if item is TURN_TOKEN:
                        self.logger.warning("Received TURN_TOKEN")
                        # assert input_queue.empty(), "Expected TURN_TOKEN to be alone in the queue"
                        mic_enabled = not mic_enabled
                        encode_queue.put(item)
                        ref_idx = self._insert_idle_frame(encode_queue, ref_idx, mic_enabled)
                        continue

                    elif item is END_OF_INTERVIEW:
                        self.logger.warning("Received END_OF_INTERVIEW")
                        encode_queue.put(item)
                        break

                    if item.dtype != TTS_AUDIO_FORMAT:
                        # self.logger.warning(f"Expected {TTS_AUDIO_FORMAT} audio format, got {item.dtype}, converting")
                        item = item.astype(TTS_AUDIO_FORMAT) / INT16_MAX

                    # fill the queue with a couple of frames while we generate this chunk
                    # for _ in range(self.fps):
                    # ref_idx = self._insert_idle_frame(encode_queue, ref_idx, mic_enabled)

                    t0 = perf_counter()
                    audio_segment = self.stream_lipsync_app.numpy_to_audiosegment(item, sample_rate=self.audio_sample_rate)
                    frames_generator = self.stream_lipsync_app.run(audio_segment)
                    for frames_batch, audio_chunk in frames_generator:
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
                    self.logger.exception(f"Recoverable error in LipSync: {e}")

            encoder_thread.join(timeout=1)
            self.logger.info("LipSync service shut down")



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

    svc = LipSync(shutdown_signal, device)
    svc.load()
    # svc.warmup()

    input_q.put(wav_np)
    input_q.put(wav_np)
    input_q.put(wav_np)
    # svc.run(input_q, output_q, session_dir, session_event)
    thread = threading.Thread(target=svc.run, args=(input_q, output_q, session_dir, session_event))
    thread.start()

    start_time = time.perf_counter()
    first_frame_time = None
    frame_count = 0

    push_interval = 3
    last_push = time.perf_counter()
    MAX_FRAMES = 1000

    while True:
        now = time.perf_counter()
        if now - last_push > push_interval and frame_count < MAX_FRAMES:
            input_q.put(wav_np)
            last_push = now

        try:
            item = output_q.get(timeout=1)
            if item is END_OF_INTERVIEW:
                break
            if first_frame_time is None:
                first_frame_time = time.perf_counter()
            frame_count += 1
            if frame_count >= MAX_FRAMES:
                break
        except Exception:
            if shutdown_signal.is_set() or session_event.is_set():
                break

    session_event.set()
    shutdown_signal.set()
    thread.join(timeout=2)

    elapsed = time.perf_counter() - start_time
    fps = frame_count / elapsed if elapsed > 0 else 0
    ttfb_ms = (first_frame_time - start_time) * 1000 if first_frame_time else None

    print(f"Frames: {frame_count}")
    print(f"Elapsed: {elapsed:.2f}s")
    print(f"FPS: {fps:.2f}")
    print(f"Time to first batch: {ttfb_ms:.2f} ms")


if __name__ == "__main__":
    import torch

    test_lipsync_fps(
        tmp_path=Path("./logs"),
        wav_path=Path("/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/resources/tts/dina_dash_denoised.wav"),
        device=torch.device("cuda"),
    )