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


def split_audio_into_segments(audio_np, sample_rate, segment_duration_ms):
    """Split audio numpy array into segments."""
    audio_int16 = (audio_np * 32767).astype(np.int16)
    full_audio = AudioSegment(
        audio_int16.tobytes(),
        frame_rate=sample_rate,
        sample_width=2,
        channels=1
    )
    
    segments = []
    total_duration = len(full_audio)
    
    for start_ms in range(0, total_duration, segment_duration_ms):
        end_ms = min(start_ms + segment_duration_ms, total_duration)
        segment = full_audio[start_ms:end_ms]
        segments.append(segment)
    
    return segments


def calculate_audio_slice(audio_segment, batch_index, num_frames_in_batch, fps, is_first_batch, skipped_frames=5):
    """
    Calculate the corresponding audio slice for a video batch.
    
    Args:
        audio_segment: Full audio for this segment
        batch_index: Current batch number (0-indexed)
        num_frames_in_batch: Number of frames in current batch
        fps: Video frame rate
        is_first_batch: Whether this is the first batch (with skipped frames)
        skipped_frames: Number of frames skipped in first batch
    
    Returns:
        AudioSegment slice corresponding to the video batch
    """
    ms_per_frame = 1000 / fps
    
    if is_first_batch:
        # First batch: audio starts at frame 5 (skipped frames)
        start_ms = int(skipped_frames * ms_per_frame)
        end_ms = int((skipped_frames + num_frames_in_batch) * ms_per_frame)
    else:
        # Subsequent batches: calculate cumulative offset
        # Account for skipped frames in the total frame count
        frames_before_this_batch = skipped_frames + (batch_index - 1) * 16 + 11  # 11 from first batch
        if batch_index == 1:
            frames_before_this_batch = 11  # First batch yielded 11 frames
        else:
            frames_before_this_batch = 11 + (batch_index - 1) * 16
        
        start_ms = int((skipped_frames + frames_before_this_batch) * ms_per_frame)
        end_ms = int((skipped_frames + frames_before_this_batch + num_frames_in_batch) * ms_per_frame)
    
    # Ensure we don't exceed audio length
    end_ms = min(end_ms, len(audio_segment))
    
    return audio_segment[start_ms:end_ms]


if __name__ == "__main__":
    base_dir = Path('.')
    models_dir = Path('../checkpoints/')    
    project_manager = ProjectManager(base_dir, models_dir)
    
    # Initialize pipeline once
    stream_lipsync_app = StreamingLipsyncApp(project_manager)
    
    # Load your audio
    audio = np.load('/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/data/tts_output.npy')
    
    # Test parameters
    SAMPLE_RATE = 24000
    SEGMENT_DURATION_MS = 2000  # 2-second segments
    FPS = 25
    SKIPPED_FRAMES = 5
    
    print(f"\n{'='*60}")
    print(f"REAL-TIME BATCH SAVING TEST")
    print(f"{'='*60}")
    
    # Split audio into segments
    audio_segments = split_audio_into_segments(audio, SAMPLE_RATE, SEGMENT_DURATION_MS)
    print(f"Total segments: {len(audio_segments)}")
    
    # Output directory
    output_dir = Path("./batch_outputs")
    output_dir.mkdir(exist_ok=True)
    
    # Process each segment
    for seg_idx, audio_segment in enumerate(audio_segments):
        print(f"\n{'-'*60}")
        print(f"Processing Segment {seg_idx + 1}/{len(audio_segments)}")
        print(f"Audio duration: {len(audio_segment) / 1000:.2f}s")
        
        # Create segment directory
        segment_dir = output_dir / f"segment_{seg_idx:03d}"
        segment_dir.mkdir(exist_ok=True)
        
        # Run inference
        frames_generator = stream_lipsync_app.run(audio_segment)
        
        # Process each batch as it arrives
        batch_index = 0
        total_frames_saved = 0
        
        for batch_frames in frames_generator:
            is_first_batch = (batch_index == 0)
            num_frames = batch_frames.shape[0]
            
            # Calculate corresponding audio slice
            audio_slice = calculate_audio_slice(
                audio_segment,
                batch_index,
                num_frames,
                FPS,
                is_first_batch,
                SKIPPED_FRAMES
            )
            
            # Save this batch with its audio
            batch_output_path = segment_dir / f"batch_{batch_index:03d}.mp4"
            save_video_with_audio(batch_frames, audio_slice, batch_output_path, FPS)
            
            print(f"  Batch {batch_index}: {num_frames} frames, "
                  f"audio: {len(audio_slice)}ms, saved to {batch_output_path.name}")
            
            total_frames_saved += num_frames
            batch_index += 1
        
        print(f"  Total: {total_frames_saved} frames in {batch_index} batches")
        
        # Also save the complete segment for reference
        all_batches = []
        for i in range(batch_index):
            batch_path = segment_dir / f"batch_{i:03d}.mp4"
            # Read back the batch (this is just for verification)
            cap = cv2.VideoCapture(str(batch_path))
            frames = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            cap.release()
            if frames:
                all_batches.append(np.array(frames))
        
        if all_batches:
            complete_segment = np.concatenate(all_batches, axis=0)
            
            # Calculate complete audio (skip first 5 frames worth)
            ms_per_frame = 1000 / FPS
            audio_start_ms = int(SKIPPED_FRAMES * ms_per_frame)
            audio_end_ms = int((SKIPPED_FRAMES + len(complete_segment)) * ms_per_frame)
            complete_audio = audio_segment[audio_start_ms:min(audio_end_ms, len(audio_segment))]
            
            complete_path = segment_dir / f"segment_{seg_idx:03d}_complete.mp4"
            save_video_with_audio(complete_segment, complete_audio, complete_path, FPS)
            print(f"  Complete segment saved: {complete_path.name}")
    
    print(f"\n{'='*60}")
    print(f"All batch outputs saved to: {output_dir}")
    print("Each batch is paired with its corresponding audio slice.")
    print("Play individual batches to verify synchronization!")
    print(f"{'='*60}\n")

