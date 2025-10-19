
from pathlib import Path
from blocks.lipsync_block import LibSyncBlock
from blocks.preprocessing_block import PreProcessingBlock
from projectmanager import ProjectManager
import time 
import torch 
import cv2 
from pydub import AudioSegment
import numpy as np
import subprocess

import os

class StreamingLipsyncApp:
    def __init__(self, project_manager):
        self.is_first_video = True
        self.fps = 25
        self.project_manager = project_manager
        self.preprocessing_block = PreProcessingBlock() 
        self.lipsync_block = LibSyncBlock(
            self.project_manager.base_dir,
            self.project_manager.unet_config_path,
            self.project_manager.inference_ckpt_path,
            self.project_manager.whisper_small_model_path,
            self.project_manager.whisper_tiny_model_path,
            self.project_manager.detector_path,
            self.project_manager.ref_video_path, 
            self.project_manager.saved_ref_video_data_path,
            self.project_manager.vae_cache_path,  
            self.project_manager.device, 
            self.project_manager.seed
        )

        
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True

    
    def run(self, audio_segment, streaming_mode=True):
        
        """
        Run inference on an audio segment.
        
        Returns:
            Generator yielding (frames, audio_slice) tuples
        """


        frames_generator = self.lipsync_block.execute(
            audio=audio_segment,
            video_out_path=self.project_manager.results_dir / "output.mp4",
            tmp_audio_path=self.project_manager.tmp_dir / "modified_audio.wav", 
            guidance_scale=self.project_manager.guidance_scale,
            streaming_mode=streaming_mode,  
        )
        return frames_generator


    def numpy_to_audiosegment(self, audio_np, sample_rate=16000):
        """Convert numpy array to AudioSegment."""
        if audio_np.dtype != np.int16:
            audio_np = (audio_np * 32767).astype(np.int16)
        return AudioSegment(
            audio_np.tobytes(), 
            frame_rate=sample_rate,
            sample_width=2,
            channels=1
        )


def save_video_with_audio(video_frames, audio_segment, output_path, fps=25):
    """Save video frames with corresponding audio using ffmpeg."""
    height, width = video_frames.shape[1:3]
    
    # Save video without audio first
    temp_video = str(output_path).replace('.mp4', '_temp.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(temp_video, fourcc, fps, (width, height))
    
    for frame in video_frames:
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        video_writer.write(frame_bgr)
    video_writer.release()
    
    # Save audio temporarily
    temp_audio = str(output_path).replace('.mp4', '_temp.wav')
    audio_segment.export(temp_audio, format="wav")
    
    # Combine using ffmpeg
    cmd = [
        'ffmpeg', '-y',
        '-i', temp_video,
        '-i', temp_audio,
        '-c:v', 'libx264',
        '-c:a', 'aac',
        '-strict', 'experimental',
        str(output_path)
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    # Cleanup temp files
    Path(temp_video).unlink(missing_ok=True)
    Path(temp_audio).unlink(missing_ok=True)



   