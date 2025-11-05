import subprocess
from fractions import Fraction
from pathlib import Path
from queue import Empty, Queue
from threading import Event

import cv2
import numpy as np
from av import AudioFrame, VideoFrame, open

from base import Service
from utils.constants import (
    AUDIO_CHANNELS,
    LIPSYNC_FPS,
    LIPSYNC_FRAMES_CHANNELS,
    LIPSYNC_FRAMES_HEIGHT,
    LIPSYNC_FRAMES_WIDTH,
    SYSTEM_Q_TIMEOUT,  # np.int16
    TTS_OUTPUT_SR,  # 24k
    VideoType,
)


class VideoLogger(Service):
    def __init__(
        self,
        shutdown_signal: Event,
        fps: int = LIPSYNC_FPS,
        frames_width: int = LIPSYNC_FRAMES_WIDTH,
        frames_height: int = LIPSYNC_FRAMES_HEIGHT,
        frames_channels: int = LIPSYNC_FRAMES_CHANNELS,
        video_output_name: str = "Video.mp4",
        mode: str = "av",
    ):
        super().__init__(shutdown_signal)
        self.fps = fps
        self.frames_width = frames_width
        self.frames_height = frames_height
        self.frames_channels = frames_channels
        self.video_output_name = video_output_name
        self.audio_sample_rate = TTS_OUTPUT_SR
        self.audio_channels = AUDIO_CHANNELS
        self.samples_per_frame = int(self.audio_sample_rate / self.fps)
        self.mode = mode

    def load(self) -> None:
        pass

    def warmup(self) -> None:
        pass

    def export_session_data(self, session_dir: Path) -> None:
        pass

    def run(
        self,
        input_queue: Queue[VideoType],
        output_queue: Queue,
        session_dir: Path,
        session_event: Event,
    ):
        self.logger.info(f"Running in mode: {self.mode}")
        run_method = self.run_av if self.mode == "av" else self.run_cv2
        run_method(input_queue, output_queue, session_dir, session_event)

    def run_cv2(
        self,
        input_queue: Queue[VideoType],
        output_queue: Queue,
        session_dir: Path,
        session_event: Event,
    ):
        tmp_video_path = session_dir.joinpath("temp_video.mp4")
        tmp_audio_path = session_dir.joinpath("temp_audio.wav")
        output_path = session_dir.joinpath(self.video_output_name)

        writer = cv2.VideoWriter(
            str(tmp_video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),  # type: ignore
            self.fps,
            (self.frames_width, self.frames_height),
        )
        audio_buffer = []
        while not self.shutdown_signal.is_set() and not session_event.is_set():
            try:
                audio, frame = input_queue.get(timeout=SYSTEM_Q_TIMEOUT)
                # self.logger.debug(
                #     f"VideoLogger received frame of shape {frame.shape} and audio chunk of shape {audio.shape}"
                # )
                # input is RGB
                
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                audio_buffer.append(audio)
            except Empty:
                continue
            except Exception as e:
                self.logger.exception(f"Exception in video logger run loop: {e}")
                continue

        writer.release()

        if len(audio_buffer) == 0:
            self.logger.warning("No audio received, skipping final video creation")
            return

        import soundfile as sf
        all_audio = np.concatenate(audio_buffer, axis=0, dtype=np.float32)
        sf.write(
            str(tmp_audio_path),
            all_audio,
            samplerate=self.audio_sample_rate,
            subtype="PCM_16" if all_audio.dtype == np.int16 else "FLOAT",
        )
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(tmp_video_path),
            "-i",
            str(tmp_audio_path),
            "-ar",
            str(self.audio_sample_rate),
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(output_path),
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.logger.info(f"Saved lipsync video to {output_path}")

    def run_av(
        self,
        input_queue: Queue[VideoType],
        output_queue: Queue,
        session_dir: Path,
        session_event: Event,
    ):
        from pathlib import Path
        Path(session_dir).mkdir(parents=True, exist_ok=True)

        final_path = session_dir.joinpath(self.video_output_name)
        container = open(str(final_path), mode="w")
        video_stream = container.add_stream("libx264", rate=self.fps)
        video_stream.pix_fmt = "yuv420p"
        video_stream.width = self.frames_width
        video_stream.height = self.frames_height
        video_stream.time_base = Fraction(1, self.fps)

        audio_stream = container.add_stream("aac", rate=self.audio_sample_rate)
        layout = "mono" if self.audio_channels == 1 else "stereo"
        audio_stream.layout = layout

        audio_stream.format = "fltp" if layout == "mono" else "flt"
        audio_stream.time_base = Fraction(1, self.audio_sample_rate)

        frame_index = 0
        total_samples = 0

        while not self.shutdown_signal.is_set() and not session_event.is_set():
            try:
                audio_chunk, frame = input_queue.get(timeout=0.5)
                # self.logger.debug(
                #     f"VideoLogger received frame of shape {frame.shape} and audio chunk of shape {audio_chunk.shape}"
                # )
                video = VideoFrame.from_ndarray(frame, format="rgb24")  # type: ignore
                video.pts = frame_index
                for packet in video_stream.encode(video):
                    container.mux(packet)

                if audio_chunk.ndim == 1:
                    audio_chunk = np.expand_dims(audio_chunk, axis=0)

                audio = AudioFrame.from_ndarray(audio_chunk.astype(np.int16), format="s16", layout=layout)  # type: ignore
                audio.sample_rate = self.audio_sample_rate
                audio.pts = total_samples
                total_samples += audio_chunk.shape[1]
                frame_index += 1

                for packet in audio_stream.encode(audio):
                    container.mux(packet)

            except Empty:
                continue
            except Exception as e:
                self.logger.exception(f"Exception in video logger run loop: {e}")

        for packet in video_stream.encode():
            container.mux(packet)
        for packet in audio_stream.encode():
            container.mux(packet)
        container.close()
        self.logger.info(f"Saved lipsync video to: {final_path}")
