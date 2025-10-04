from pathlib import Path
from blocks.lipsync_block import LibSyncBlock
from blocks.preprocessing_block import PreProcessingBlock
from projectmanager import ProjectManager
import time 
import torch 
import cv2 
from pydub import AudioSegment
import numpy as np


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
        frames_generator = self.lipsync_block.execute(
            audio=audio_segment,
            video_out_path=self.project_manager.results_dir / "output.mp4",
            tmp_audio_path=self.project_manager.tmp_dir / "modified_audio.wav", 
            guidance_scale=self.project_manager.guidance_scale,
            streaming_mode=streaming_mode,  
        )
        return frames_generator


    def numpy_to_audiosegment(self, audio_np, sample_rate=16000):
        if audio_np.dtype != np.int16:
            audio_np = (audio_np * 32767).astype(np.int16)
        return AudioSegment(
            audio_np.tobytes(), 
            frame_rate=sample_rate,
            sample_width=2,
            channels=1
        )


def save_video(video_frames, output_path, fps=25):
    """Helper function to save video frames."""
    height, width = video_frames.shape[1:3]
    
    # Try codecs in order of preference
    codecs_to_try = [
        ('mp4v', '.mp4'),
        ('XVID', '.avi'),
        ('MJPG', '.avi'),
    ]
    
    for codec, ext in codecs_to_try:
        output_file = str(output_path).replace('.mp4', ext)
        fourcc = cv2.VideoWriter_fourcc(*codec)
        video_writer = cv2.VideoWriter(output_file, fourcc, fps, (width, height))
        
        if video_writer.isOpened():
            for frame in video_frames:
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                video_writer.write(frame_bgr)
            video_writer.release()
            return output_file
        else:
            video_writer.release()
    
    return None




if __name__ == "__main__":
    
    base_dir=Path('.')
    models_dir = Path('../checkpoints/')    
    project_manager = ProjectManager(base_dir, models_dir)
    # here initalize all models once 
    stream_lipsync_app= StreamingLipsyncApp(project_manager) 

    audio = np.load('/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/data/tts_output.npy')
    # print(audio.shape)
    audio_segment = stream_lipsync_app.numpy_to_audiosegment(audio, sample_rate=24000)
    # audio_segment.export('./data/tmp/audio.wav', format="wav")

    # project_manager.set_audio_path(audio_path)
    # the fun you call 
    frames_generator = stream_lipsync_app.run(audio_segment)
    # 


    # Collect all frames in ONE loop (generators can only be consumed once)
    all_frames = []
    for frame_batch in frames_generator:
        print(frame_batch.shape)
        all_frames.append(frame_batch)
    
    # Concatenate all batches
    video_frames = np.concatenate(all_frames, axis=0)
    print(f"Total frames concatenated: {video_frames.shape}")
    
    # Save as video
    output_path = "output_video.mp4"
    fps = 25
    height, width = video_frames.shape[1:3]
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Write all frames
    for frame in video_frames:
        # Convert RGB to BGR for OpenCV
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        video_writer.write(frame_bgr)
    
    video_writer.release()
    print(f"Video saved to: {output_path} with {len(video_frames)} frames")