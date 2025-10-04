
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
    
    base_dir = Path('.')
    models_dir = Path('../checkpoints/')    
    project_manager = ProjectManager(base_dir, models_dir)
    
    # Initialize app (includes warmup)
    print("=" * 60)
    print("INITIALIZING APPLICATION")
    print("=" * 60)
    init_start = time.time()
    stream_lipsync_app = StreamingLipsyncApp(project_manager) 
    init_time = time.time() - init_start
    print(f"Initialization time: {init_time:.2f}s\n")

    # Get reference video info
    ref_frames = len(stream_lipsync_app.lipsync_block.pipeline.all_faces)
    print(f"Reference video has {ref_frames} frames (at 25 FPS = {ref_frames/25:.2f}s)")

    # Load base audio
    base_audio = np.load('/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/data/tts_output.npy')
    
    # Split audio into 5 equal chunks
    num_chunks = 5
    chunk_size = len(base_audio) // num_chunks
    
    audio_chunks = []
    for i in range(num_chunks):
        if i == num_chunks - 1:
            # Last chunk gets any remainder
            audio_chunks.append(base_audio[i * chunk_size:])
        else:
            audio_chunks.append(base_audio[i * chunk_size:(i + 1) * chunk_size])
    
    # Verify we didn't lose any samples
    total_samples = sum(len(chunk) for chunk in audio_chunks)
    print(f"\nOriginal audio: {len(base_audio)} samples = {len(base_audio)/24000:.2f}s")
    print(f"Split into {num_chunks} chunks: {total_samples} samples total")
    assert total_samples == len(base_audio), "Audio split lost samples!"
    
    print("\n" + "=" * 60)
    print(f"RUNNING {num_chunks} CONSECUTIVE CHUNKS (CONTINUOUS MODE)")
    print("=" * 60)
    
    for i, chunk in enumerate(audio_chunks):
        expected_frames = int(len(chunk) / 24000 * 25)
        print(f"Chunk {i+1}: {len(chunk)} samples = {len(chunk)/24000:.2f}s = ~{expected_frames} frames")
    print()
    
    results = []
    all_videos = []
    overlap_frames = 5  # Overlap frames to smooth transitions
    
    # Track frame pointer across chunks
    frame_pointer_log = []
    
    for run_idx, audio_chunk in enumerate(audio_chunks):
        print(f"\n{'='*60}")
        print(f"CHUNK {run_idx + 1}/{num_chunks}")
        print(f"{'='*60}")
        
        # Log frame pointer BEFORE this chunk
        current_pointer = stream_lipsync_app.lipsync_block.pipeline.frame_pointer
        frame_pointer_log.append(current_pointer)
        print(f"Starting at reference frame: {current_pointer} (cycle position: {current_pointer % ref_frames})")
        
        audio_segment = stream_lipsync_app.numpy_to_audiosegment(
            audio_chunk, 
            sample_rate=24000
        )
        
        start_time = time.time()
        frames_generator = stream_lipsync_app.run(audio_segment)
        
        all_frames = []
        batch_count = 0
        for frame_batch in frames_generator:
            all_frames.append(frame_batch)
            batch_count += 1
        
        inference_time = time.time() - start_time
        video_frames = np.concatenate(all_frames, axis=0)
        
        # Remove overlapping frames from the start (except first chunk)
        if run_idx > 0 and len(video_frames) > overlap_frames:
            video_frames = video_frames[overlap_frames:]
            print(f"Removed {overlap_frames} overlapping frames from start")
        
        # Log frame pointer AFTER this chunk
        end_pointer = stream_lipsync_app.lipsync_block.pipeline.frame_pointer
        print(f"Ended at reference frame: {end_pointer} (cycle position: {end_pointer % ref_frames})")
        
        total_frames = len(video_frames)
        fps_rate = total_frames / inference_time if inference_time > 0 else 0
        real_time_factor = (total_frames / 25) / inference_time if inference_time > 0 else 0
        
        result = {
            'run': run_idx + 1,
            'audio_duration': len(audio_chunk) / 24000,
            'total_frames': total_frames,
            'num_batches': batch_count,
            'inference_time': inference_time,
            'fps': fps_rate,
            'real_time_factor': real_time_factor,
            'start_pointer': current_pointer,
            'end_pointer': end_pointer
        }
        results.append(result)
        all_videos.append(video_frames)
        
        print(f"\nResults:")
        print(f"  Generated frames (after overlap removal): {total_frames}")
        print(f"  Inference time: {inference_time:.2f}s")
        print(f"  FPS: {fps_rate:.2f}")
        print(f"  Real-time factor: {real_time_factor:.2f}x")
        
        # Save individual video
        output_path = f"output_chunk_{run_idx + 1}.mp4"
        saved_file = save_video(video_frames, output_path, fps=25)
        if saved_file:
            print(f"  Saved: {saved_file}")
        
        # Clean up for next chunk but keep frame pointer
        stream_lipsync_app.lipsync_block.pipeline.reset_for_next_chunk()
    
    # Concatenate all videos
    print("\n" + "=" * 60)
    print("CONCATENATING ALL CHUNKS")
    print("=" * 60)
    
    concatenated_video = np.concatenate(all_videos, axis=0)
    total_frames_all = len(concatenated_video)
    
    print(f"Total frames: {total_frames_all}")
    print(f"Total video duration: {total_frames_all / 25:.2f}s")
    print(f"Original audio duration: {len(base_audio) / 24000:.2f}s")
    print(f"Reference video cycles: {total_frames_all / ref_frames:.2f}")
    
    # Save concatenated video (silent)
    saved_combined = save_video(concatenated_video, "output_all_chunks_combined_silent.mp4", fps=25)
    if saved_combined:
        print(f"Saved silent video: {saved_combined}")
    
    # Add audio back to the concatenated video using FFmpeg
    print("\nAdding original audio to concatenated video...")
    
    # First, save the original audio as wav
    original_audio_path = "original_audio.wav"
    original_audio_segment = stream_lipsync_app.numpy_to_audiosegment(base_audio, sample_rate=24000)
    original_audio_segment.export(original_audio_path, format="wav")
    
    # Use FFmpeg to combine video and audio
    import subprocess
    final_output = "output_final_with_audio.mp4"
    
    try:
        cmd = [
            'ffmpeg', '-y',  # Overwrite output
            '-i', saved_combined,  # Input video
            '-i', original_audio_path,  # Input audio
            '-c:v', 'copy',  # Copy video codec
            '-c:a', 'aac',  # Encode audio as AAC
            '-strict', 'experimental',
            '-shortest',  # End when shortest stream ends
            final_output
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        print(f"Saved final video with audio: {final_output}")
    except subprocess.CalledProcessError as e:
        print(f"FFmpeg failed: {e}")
        print("You can manually combine the video and audio using:")
        print(f"  ffmpeg -i {saved_combined} -i {original_audio_path} -c:v copy -c:a aac {final_output}")
    
    # Summary
    print("\n" + "=" * 60)
    print("FRAME POINTER TRACKING")
    print("=" * 60)
    print(f"Reference video length: {ref_frames} frames")
    for i, result in enumerate(results):
        cycle_pos = result['start_pointer'] % ref_frames
        print(f"Chunk {i+1}: Started at frame {result['start_pointer']} "
              f"(cycle: {cycle_pos}), generated {result['total_frames']} frames")
    
    # Summary statistics
    print("\n" + "=" * 60)
    print("PERFORMANCE SUMMARY")
    print("=" * 60)
    print(f"Initialization: {init_time:.2f}s\n")
    
    for result in results:
        print(f"Chunk {result['run']}: {result['inference_time']:.2f}s "
              f"({result['total_frames']} frames, {result['fps']:.1f} FPS, "
              f"{result['real_time_factor']:.2f}x real-time)")
    
    avg_inference_time = np.mean([r['inference_time'] for r in results])
    avg_fps = np.mean([r['fps'] for r in results])
    avg_rtf = np.mean([r['real_time_factor'] for r in results])
    
    print(f"\nAverages (excluding initialization):")
    print(f"  Inference time: {avg_inference_time:.2f}s")
    print(f"  FPS: {avg_fps:.2f}")
    print(f"  Real-time factor: {avg_rtf:.2f}x")
    
    # Check for alignment
    print("\n" + "=" * 60)
    print("ALIGNMENT CHECK")
    print("=" * 60)
    
    for idx, video_frames in enumerate(all_videos):
        shapes = set([frame.shape for frame in video_frames])
        if len(shapes) > 1:
            print(f"WARNING: Chunk {idx + 1} has inconsistent shapes: {shapes}")
        else:
            print(f"Chunk {idx + 1}: Consistent {list(shapes)[0]}")
    
    # Visual check - save first and last frames of each chunk
    print("\n" + "=" * 60)
    print("SAVING FRAMES FOR VISUAL INSPECTION")
    print("=" * 60)
    
    for idx, video_frames in enumerate(all_videos):
        # First frame
        first_frame = video_frames[0]
        first_frame_bgr = cv2.cvtColor(first_frame, cv2.COLOR_RGB2BGR)
        cv2.imwrite(f"chunk_{idx + 1}_first_frame.png", first_frame_bgr)
        
        # Last frame
        last_frame = video_frames[-1]
        last_frame_bgr = cv2.cvtColor(last_frame, cv2.COLOR_RGB2BGR)
        cv2.imwrite(f"chunk_{idx + 1}_last_frame.png", last_frame_bgr)
        
        print(f"Saved chunk_{idx + 1}_first_frame.png and chunk_{idx + 1}_last_frame.png")
    
    print("\n" + "=" * 60)
    print("OUTPUT FILES")
    print("=" * 60)
    print("Individual chunks:")
    for i in range(num_chunks):
        print(f"  - output_chunk_{i+1}.mp4")
    print(f"\nFinal outputs:")
    print(f"  - {saved_combined} (video without audio)")
    print(f"  - {final_output} (video with original audio)")
    print(f"\nFrame inspection images:")
    for i in range(num_chunks):
        print(f"  - chunk_{i+1}_first_frame.png")
        print(f"  - chunk_{i+1}_last_frame.png")
    
    print("\nTest complete!")

# if __name__ == "__main__":
    
#     base_dir = Path('.')
#     models_dir = Path('../checkpoints/')    
#     project_manager = ProjectManager(base_dir, models_dir)
    
#     # Initialize app (includes warmup)
#     print("=" * 60)
#     print("INITIALIZING APPLICATION")
#     print("=" * 60)
#     init_start = time.time()
#     stream_lipsync_app = StreamingLipsyncApp(project_manager) 
#     init_time = time.time() - init_start
#     print(f"Initialization time: {init_time:.2f}s\n")

#     # Get reference video info
#     ref_frames = len(stream_lipsync_app.lipsync_block.pipeline.all_faces)
#     print(f"Reference video has {ref_frames} frames (at 25 FPS = {ref_frames/25:.2f}s)")



#     # # Load base audio and create 6 chunks
#     base_audio = np.load('/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/data/tts_output.npy')
    
#     # Create 6 audio chunks - split into 6 parts
#     chunk_size = len(base_audio) // 30
#     audio_chunks = [
#         base_audio[i * chunk_size:(i + 1) * chunk_size] 
#         for i in range(30)
#     ]
    
#     print("=" * 60)
#     print(f"RUNNING 6 CONSECUTIVE INFERENCES")
#     print("=" * 60)
#     print(f"Audio chunks: {[len(chunk) for chunk in audio_chunks]}")
#     print(f"Expected frames per chunk: {[len(chunk) / 24000 * 25 for chunk in audio_chunks]}\n")
    

    
#     print("\n" + "=" * 60)
#     print(f"RUNNING 6 CONSECUTIVE CHUNKS (CONTINUOUS MODE)")
#     print("=" * 60)
    
#     for i, chunk in enumerate(audio_chunks):
#         expected_frames = int(len(chunk) / 24000 * 25)
#         print(f"Chunk {i+1}: {len(chunk)} samples = {len(chunk)/24000:.2f}s = ~{expected_frames} frames")
#     print()
    
#     results = []
#     all_videos = []
#     overlap_frames = 0  # Match the overlap in pipeline

#     # Track frame pointer across chunks
#     frame_pointer_log = []
    
#     for run_idx, audio_chunk in enumerate(audio_chunks):

#         print(f"\n{'='*60}")
#         print(f"CHUNK {run_idx + 1}/6")
#         print(f"{'='*60}")
        
#         # Log frame pointer BEFORE this chunk
#         current_pointer = stream_lipsync_app.lipsync_block.pipeline.frame_pointer
#         frame_pointer_log.append(current_pointer)
#         print(f"Starting at reference frame: {current_pointer} (cycle position: {current_pointer % ref_frames})")
        
#         audio_segment = stream_lipsync_app.numpy_to_audiosegment(
#             audio_chunk, 
#             sample_rate=24000
#         )
        
#         start_time = time.time()
#         frames_generator = stream_lipsync_app.run(audio_segment)
        
#         all_frames = []
#         batch_count = 0
#         for frame_batch in frames_generator:
#             all_frames.append(frame_batch)
#             batch_count += 1
        
#         inference_time = time.time() - start_time
#         video_frames = np.concatenate(all_frames, axis=0)
        
#                 # NEW: If not the first chunk, remove overlapping frames from the start
#         if run_idx > 0 and len(video_frames) > overlap_frames:
#             video_frames = video_frames[overlap_frames:]
#             print(f"Removed {overlap_frames} overlapping frames from start")
        
#         # Log frame pointer AFTER this chunk
#         end_pointer = stream_lipsync_app.lipsync_block.pipeline.frame_pointer
#         print(f"Ended at reference frame: {end_pointer} (cycle position: {end_pointer % ref_frames})")
#         print(f"Used {end_pointer - current_pointer + overlap_frames} reference frames (with overlap)")
        
#         total_frames = len(video_frames)
#         fps_rate = total_frames / inference_time if inference_time > 0 else 0
#         real_time_factor = (total_frames / 25) / inference_time if inference_time > 0 else 0
        
#         result = {
#             'run': run_idx + 1,
#             'audio_duration': len(audio_chunk) / 24000,
#             'total_frames': total_frames,
#             'num_batches': batch_count,
#             'inference_time': inference_time,
#             'fps': fps_rate,
#             'real_time_factor': real_time_factor,
#             'start_pointer': current_pointer,
#             'end_pointer': end_pointer
#         }
#         results.append(result)
#         all_videos.append(video_frames)
        
#         print(f"\nResults:")
#         print(f"  Generated frames: {total_frames}")
#         print(f"  Inference time: {inference_time:.2f}s")
#         print(f"  FPS: {fps_rate:.2f}")
#         print(f"  Real-time factor: {real_time_factor:.2f}x")
        
#         # Save individual video
#         output_path = f"output_chunk_{run_idx + 1}.mp4"
#         saved_file = save_video(video_frames, output_path, fps=25)
#         if saved_file:
#             print(f"  Saved: {saved_file}")
        
#         # IMPORTANT: Clean up for next chunk but keep frame pointer
#         stream_lipsync_app.lipsync_block.pipeline.reset_for_next_chunk()
    
#     # Concatenate all videos
#     print("\n" + "=" * 60)
#     print("CONCATENATING ALL CHUNKS")
#     print("=" * 60)
    
#     concatenated_video = np.concatenate(all_videos, axis=0)
#     total_frames_all = len(concatenated_video)
    
#     print(f"Total frames: {total_frames_all}")
#     print(f"Total duration: {total_frames_all / 25:.2f}s")
#     print(f"Reference video cycles: {total_frames_all / ref_frames:.2f}")
    
#     saved_combined = save_video(concatenated_video, "output_all_chunks_combined.mp4", fps=25)
#     if saved_combined:
#         print(f"Saved: {saved_combined}")
    
#     # Summary
#     print("\n" + "=" * 60)
#     print("FRAME POINTER TRACKING")
#     print("=" * 60)
#     print(f"Reference video length: {ref_frames} frames")
#     for i, result in enumerate(results):
#         cycle_pos = result['start_pointer'] % ref_frames
#         print(f"Chunk {i+1}: Started at frame {result['start_pointer']} "
#               f"(cycle: {cycle_pos}), generated {result['total_frames']} frames")
    
#     # Summary statistics
#     print("\n" + "=" * 60)
#     print("PERFORMANCE SUMMARY")
#     print("=" * 60)
#     print(f"Initialization: {init_time:.2f}s\n")
    
#     for result in results:
#         print(f"Chunk {result['run']}: {result['inference_time']:.2f}s "
#               f"({result['total_frames']} frames, {result['fps']:.1f} FPS, "
#               f"{result['real_time_factor']:.2f}x real-time)")
    
#     avg_inference_time = np.mean([r['inference_time'] for r in results])
#     avg_fps = np.mean([r['fps'] for r in results])
#     avg_rtf = np.mean([r['real_time_factor'] for r in results])
    
#     print(f"\nAverages (excluding initialization):")
#     print(f"  Inference time: {avg_inference_time:.2f}s")
#     print(f"  FPS: {avg_fps:.2f}")
#     print(f"  Real-time factor: {avg_rtf:.2f}x")
    
#     # Check for alignment
#     print("\n" + "=" * 60)
#     print("ALIGNMENT CHECK")
#     print("=" * 60)
    
#     for idx, video_frames in enumerate(all_videos):
#         shapes = set([frame.shape for frame in video_frames])
#         if len(shapes) > 1:
#             print(f"WARNING: Chunk {idx + 1} has inconsistent shapes: {shapes}")
#         else:
#             print(f"Chunk {idx + 1}: Consistent {list(shapes)[0]}")
    
#     # Visual check - save first frame of each chunk for inspection
#     print("\n" + "=" * 60)
#     print("SAVING FIRST FRAMES FOR VISUAL INSPECTION")
#     print("=" * 60)
    

#     for idx, video_frames in enumerate(all_videos):
#         first_frame = video_frames[0]
#         first_frame_bgr = cv2.cvtColor(first_frame, cv2.COLOR_RGB2BGR)
#         cv2.imwrite(f"first_frame_chunk_{idx + 1}.png", first_frame_bgr)
#         print(f"Saved first_frame_chunk_{idx + 1}.png")
    
#     print("\n" + "=" * 60)
#     print("OUTPUT FILES")
#     print("=" * 60)
#     print("Individual chunks:")
#     for i in range(6):
#         print(f"  - output_chunk_{i+1}.mp4 (or .avi)")
#     print(f"\nCombined video:")
#     print(f"  - {saved_combined}")
#     print(f"\nFirst frames for inspection:")
#     for i in range(6):
#         print(f"  - first_frame_chunk_{i+1}.png")
    
#     print("\nTest complete!")
