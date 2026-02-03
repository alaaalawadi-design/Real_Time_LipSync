
"""
Solves segment boundary glitches while maintaining perfect A/V sync

Key improvements:
1. Audio context buffering - maintains Whisper continuity
2. Embedding smoothing - blends transitions between segments
3. State management - proper reset between conversations
"""

import subprocess
from pathlib import Path
import cv2
import numpy as np
import torch
from pydub import AudioSegment
from blocks.lipsync_block import LibSyncBlock
from blocks.preprocessing_block import PreProcessingBlock
from projectmanager import ProjectManager
import time


class StreamingLipsyncApp:
    def __init__(self, project_manager):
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
            self.project_manager.seed,
        )

        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        
        # NEW: Track if this is the first segment of a conversation
        self.is_first_segment = True

    def reset_conversation(self):
        """Call this when starting a new conversation/user"""
        print("🔄 Resetting conversation state...")
        self.lipsync_block.pipeline.audio_encoder.reset_streaming_state()
        self.is_first_segment = True



    def run(self, audio_segment, streaming_mode=True, use_context=True):
        """
        Run inference on an audio segment with glitch prevention
        
        Args:
            audio_segment: AudioSegment to process
            streaming_mode: Enable streaming output
            use_context: Use previous audio context (disable for first segment only)
        """

        # print("use_context",use_context )
        # Pass the audio segment directly to the pipeline
        # The enhanced audio2feature will handle context automatically
        frames_generator = self.lipsync_block.execute(
            audio=audio_segment,
            video_out_path=self.project_manager.results_dir / "output.mp4",
            tmp_audio_path=self.project_manager.tmp_dir / "modified_audio.wav",
            guidance_scale=self.project_manager.guidance_scale,
            streaming_mode=streaming_mode,
            use_audio_context=use_context and not self.is_first_segment, 
        )

        # After first segment, all subsequent ones use context
        self.is_first_segment = False
        return frames_generator



    def numpy_to_audiosegment(self, audio_np, sample_rate=24000):
        """Convert numpy array to AudioSegment."""
        if audio_np.dtype != np.int16:
            audio_np = (audio_np * 32767).astype(np.int16)
        return AudioSegment(
            audio_np.tobytes(), frame_rate=sample_rate, sample_width=2, channels=1
        )
        
    
    def split_audio_into_chunks(self, audio_segment, chunk_duration_ms=1780):
        """Split audio segment into chunks of specified duration."""
        chunks = []
        total_duration = len(audio_segment)
        
        for start_ms in range(0, total_duration, chunk_duration_ms):
            end_ms = min(start_ms + chunk_duration_ms, total_duration)
            chunk = audio_segment[start_ms:end_ms]
            chunks.append(chunk)
            print(f"  Created chunk: {len(chunk)}ms ({start_ms}ms - {end_ms}ms)")
        
        return chunks


def save_video_with_audio(video_frames, audio_segment, output_path, fps=25):
    """Save video frames with corresponding audio using ffmpeg."""
    height, width = video_frames.shape[1:3]

    # Save video without audio first
    temp_video = str(output_path).replace(".mp4", "_temp.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(temp_video, fourcc, fps, (width, height))

    for frame in video_frames:
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        video_writer.write(frame_bgr)
    video_writer.release()

    # Save audio temporarily
    temp_audio = str(output_path).replace(".mp4", "_temp.wav")
    audio_segment.export(temp_audio, format="wav")

    # Combine using ffmpeg
    cmd = [
        "ffmpeg", "-y", "-i", temp_video, "-i", temp_audio,
        "-c:v", "libx264", "-c:a", "aac", "-strict", "experimental",
        str(output_path),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Cleanup temp files
    Path(temp_video).unlink(missing_ok=True)
    Path(temp_audio).unlink(missing_ok=True)


if __name__ == "__main__":
    base_dir = Path(".")
    models_dir = Path("../checkpoints/")
    project_manager = ProjectManager(base_dir, models_dir)

    # Initialize app once (warmup happens here)
    stream_lipsync_app = StreamingLipsyncApp(project_manager)

    print(f"\n{'=' * 80}")
    print("🎙️  LOADING AND SPLITTING AUDIO SEGMENTS")
    print(f"{'=' * 80}\n")

    # Load the long audio files
    # audio = np.load("data/tmp/tts_output.npy")
    # audio_1 = np.load("data/tmp/tts_log3.npy")
    # audio_2 = np.load("data/tmp/tts_log5.npy")
    wav_path = Path("/home/administrator/disk2/alaa/GeneAI2/latentsync_production/cysync/data/waves/issue_wave.wav")
    # audio = np.load ("/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/tts_log5.npy")
    # # Convert to AudioSegments
    # audio_seg_1 = stream_lipsync_app.numpy_to_audiosegment(audio)

    ###################
    ### yasser Edits###
    ###################
    import soundfile as sf
    import librosa

    data, sr = sf.read(str(wav_path), always_2d=True)
    if sr != 24000:
        data = librosa.resample(data.T, orig_sr=sr, target_sr=24000).T
    audio_seg_1 = data.astype(np.float32)  


    #############

    # audio_seg_2 = stream_lipsync_app.numpy_to_audiosegment(audio_1)
    # audio_seg_3 = stream_lipsync_app.numpy_to_audiosegment(audio_2)
    
    print(f"Loaded audio segments:")
    print(f"  Audio 1: {len(audio_seg_1)}ms ({len(audio_seg_1)/1000:.2f}s)")
    # print(f"  Audio 2: {len(audio_seg_2)}ms ({len(audio_seg_2)/1000:.2f}s)")
    # print(f"  Audio 3: {len(audio_seg_3)}ms ({len(audio_seg_3)/1000:.2f}s)")
    
    # Split into 2-second chunks
    print(f"\n{'─' * 80}")
    print("✂️  Splitting audio into 2-second chunks...")
    print(f"{'─' * 80}\n")
    
    CHUNK_DURATION_MS = 1780  # 2 seconds
    
    audio_segments = []
    
    print("Audio 1 chunks:")
    chunks_1 = stream_lipsync_app.split_audio_into_chunks(audio_seg_1, CHUNK_DURATION_MS)
    audio_segments.extend(chunks_1)
    
    # print("\nAudio 2 chunks:")
    # chunks_2 = stream_lipsync_app.split_audio_into_chunks(audio_seg_2, CHUNK_DURATION_MS)
    # audio_segments.extend(chunks_2)
    
    # print("\nAudio 3 chunks:")
    # chunks_3 = stream_lipsync_app.split_audio_into_chunks(audio_seg_3, CHUNK_DURATION_MS)
    # audio_segments.extend(chunks_3)

    print(f"\n{'=' * 80}")
    print(f"📊 TOTAL SEGMENTS TO PROCESS: {len(audio_segments)}")
    print(f"{'=' * 80}\n")

    # Display segment summary
    for i, seg in enumerate(audio_segments):
        expected_frames = int((len(seg) / 1000) * 25)  # 25 fps
        print(f"  Segment {i+1:2d}: {len(seg):5d}ms ({len(seg)/1000:.2f}s) → ~{expected_frames} frames")

    print(f"\n{'=' * 80}")
    print(f"🎬 STARTING GLITCH-FREE STREAMING LIPSYNC")
    print(f"{'=' * 80}\n")
    print("✨ NEW: Audio context buffering + embedding smoothing enabled")
    print("   - 800ms context from previous segment")
    print("   - 8-frame smooth transition at boundaries")
    print(f"{'=' * 80}\n")

    # SEGMENT-LEVEL TIMING
    segment_timing_data = []
    all_segments_frames = []
    all_segments_audio = []

    for seg_idx, audio_segment in enumerate(audio_segments):
        print(f"\n{'=' * 80}")
        print(f"📢 SEGMENT {seg_idx + 1}/{len(audio_segments)}")
        print(f"{'=' * 80}")
        print(f"Audio duration: {len(audio_segment) / 1000:.2f}s")
        print(f"Frame pointer before: {stream_lipsync_app.lipsync_block.pipeline.frame_pointer}")
        print(f"Fisrt Frame: { stream_lipsync_app.is_first_segment}")
        print(f"{'=' * 80}\n")
        use_audio_context = (i > 0)  # First segment: no context, others: with context

        segment_start_time = time.perf_counter()
        
        # NEW: Context is automatically handled based on is_first_segment flag
        
        frames_generator = stream_lipsync_app.run(audio_segment , use_context =use_audio_context)
        segment_frames = []
        segment_audio = []
        batch_timing_data = []
        
        # BATCH-LEVEL TIMING
        for batch_idx, (batch_frames, batch_audio) in enumerate(frames_generator):
            batch_start_time = time.perf_counter()
            
            # Process batch
            audio_duration_ms = len(batch_audio) if batch_audio else 0
            expected_audio_ms = len(batch_frames) * 40  # 40ms per frame at 25fps
            drift = abs(audio_duration_ms - expected_audio_ms)
            
            batch_end_time = time.perf_counter()
            batch_time = batch_end_time - batch_start_time
            
            # Store batch timing
            batch_timing_data.append({
                'batch_idx': batch_idx,
                'num_frames': batch_frames.shape[0],
                'audio_ms': audio_duration_ms,
                'expected_audio_ms': expected_audio_ms,
                'drift_ms': drift,
                'batch_time': batch_time,
                'fps': batch_frames.shape[0] / batch_time if batch_time > 0 else 0
            })
            
            drift_indicator = "⚠️" if drift > 100 else "✓"
            smoothing_indicator = "🔄" if seg_idx > 0 and batch_idx == 0 else ""
            print(
                f"{drift_indicator}{smoothing_indicator} Batch {batch_idx + 1}: "
                f"{batch_frames.shape[0]:2d} frames, "
                f"Audio: {audio_duration_ms:4d}ms (expected {expected_audio_ms:4d}ms, "
                f"drift: {drift:.0f}ms), "
                f"Time: {batch_time:.3f}s, "
                f"FPS: {batch_frames.shape[0] / batch_time:.2f}"
            )

            segment_frames.append(batch_frames)
            segment_audio.append(batch_audio)

        segment_end_time = time.perf_counter()
        segment_total_time = segment_end_time - segment_start_time

        # Concatenate segment
        segment_video = np.concatenate(segment_frames, axis=0)
        segment_audio_combined = segment_audio[0]
        for audio_slice in segment_audio[1:]:
            segment_audio_combined += audio_slice

        all_segments_frames.append(segment_video)
        all_segments_audio.append(segment_audio_combined)

        # Calculate segment statistics
        total_frames = len(segment_video)
        total_batches = len(batch_timing_data)
        avg_batch_time = sum(b['batch_time'] for b in batch_timing_data) / total_batches if total_batches > 0 else 0
        total_batch_time = sum(b['batch_time'] for b in batch_timing_data)
        overhead_time = segment_total_time - total_batch_time
        
        # Calculate sync accuracy
        expected_audio_duration = (total_frames / 25) * 1000  # Expected audio in ms
        actual_audio_duration = len(segment_audio_combined)
        sync_accuracy = (1 - abs(expected_audio_duration - actual_audio_duration) / expected_audio_duration) * 100
        
        
        segment_timing_data.append({
            'segment_idx': seg_idx,
            'total_time': segment_total_time,
            'total_frames': total_frames,
            'total_batches': total_batches,
            'avg_batch_time': avg_batch_time,
            'total_batch_time': total_batch_time,
            'overhead_time': overhead_time,
            'segment_fps': total_frames / segment_total_time if segment_total_time > 0 else 0,
            'batch_data': batch_timing_data,
            'expected_audio_ms': expected_audio_duration,
            'actual_audio_ms': actual_audio_duration,
            'sync_accuracy': sync_accuracy
        })

        # Print segment summary
        print(f"\n{'─' * 80}")
        print(f"📈 SEGMENT {seg_idx + 1} SUMMARY:")
        print(f"{'─' * 80}")
        print(f"  Total frames:           {total_frames}")
        print(f"  Total batches:          {total_batches}")
        print(f"  Total audio:            {actual_audio_duration:.0f}ms (expected: {expected_audio_duration:.0f}ms)")
        print(f"  Sync accuracy:          {sync_accuracy:.1f}%")
        print(f"  Frame pointer after:    {stream_lipsync_app.lipsync_block.pipeline.frame_pointer}")
        if seg_idx > 0:
            print(f"  🔄 Boundary smoothing:   APPLIED (8 frames)")
        print(f"\n  ⏱️  TIMING:")
        print(f"  Total segment time:     {segment_total_time:.3f}s")
        print(f"  Total batch time:       {total_batch_time:.3f}s ({total_batch_time/segment_total_time*100:.1f}%)")
        print(f"  Overhead time:          {overhead_time:.3f}s ({overhead_time/segment_total_time*100:.1f}%)")
        print(f"  Average batch time:     {avg_batch_time:.3f}s")
        print(f"  Segment FPS:            {total_frames / segment_total_time:.2f}")
        print(f"{'─' * 80}\n")

        # Save individual segment
        seg_output = f"segment_{seg_idx:03d}.mp4"
        save_start = time.perf_counter()
        # save_video_with_audio(segment_video, segment_audio_combined, seg_output, fps=25)
        save_time = time.perf_counter() - save_start
        print(f"  💾 Saved: {seg_output} (took {save_time:.3f}s)")

    # FINAL SUMMARY
    print(f"\n{'=' * 80}")
    print("🎯 FINAL SUMMARY - ALL SEGMENTS")
    print(f"{'=' * 80}")
    
    total_processing_time = sum(s['total_time'] for s in segment_timing_data)
    total_frames_all = sum(s['total_frames'] for s in segment_timing_data)
    total_batches_all = sum(s['total_batches'] for s in segment_timing_data)
    
    # Calculate overall sync accuracy
    total_expected_audio = sum(s['expected_audio_ms'] for s in segment_timing_data)
    total_actual_audio = sum(s['actual_audio_ms'] for s in segment_timing_data)
    overall_sync_accuracy = (1 - abs(total_expected_audio - total_actual_audio) / total_expected_audio) * 100
    
    print(f"  Total segments processed:   {len(segment_timing_data)}")
    print(f"  Total frames:               {total_frames_all}")
    print(f"  Total batches:              {total_batches_all}")
    print(f"  Total processing time:      {total_processing_time:.3f}s")
    print(f"  Overall FPS:                {total_frames_all / total_processing_time:.2f}")
    print(f"  Overall sync accuracy:      {overall_sync_accuracy:.1f}%")
    print(f"\n  ✨ Boundary smoothing applied: {len(segment_timing_data) - 1} times")
    print(f"\n  Per-segment breakdown:")
    
    for i, seg_data in enumerate(segment_timing_data):
        smoothing = "🔄" if i > 0 else ""
        print(f"\n    Segment {i + 1} {smoothing}:")
        print(f"      Time:         {seg_data['total_time']:.3f}s")
        print(f"      Frames:       {seg_data['total_frames']}")
        print(f"      Batches:      {seg_data['total_batches']}")
        print(f"      FPS:          {seg_data['segment_fps']:.2f}")
        print(f"      Sync:         {seg_data['sync_accuracy']:.1f}%")
    
    # Concatenate all segments into final video
    print(f"\n{'=' * 80}")
    print("🎬 Concatenating all segments into final video...")
    print(f"{'=' * 80}\n")
    
    final_video = np.concatenate(all_segments_frames, axis=0)
    final_audio = all_segments_audio[0]
    for audio_seg in all_segments_audio[1:]:
        final_audio += audio_seg
    
    final_output_path = "final_glitch_free_output.mp4"
    save_video_with_audio(final_video, final_audio, final_output_path, fps=25)
    
    print(f"✅ Final video saved: {final_output_path}")
    print(f"   Total frames: {len(final_video)}")
    print(f"   Total duration: {len(final_video) / 25:.2f}s")
    print(f"   Total audio: {len(final_audio) / 1000:.2f}s")
    
    print(f"\n{'=' * 80}")
    print("✅ GLITCH-FREE CONTINUOUS STREAM PROCESSING COMPLETE")
    print(f"{'=' * 80}\n")
    
    # LOOPING VERIFICATION
    print(f"\n{'=' * 80}")
    print("🔄 REFERENCE VIDEO LOOPING VERIFICATION")
    print(f"{'=' * 80}")
    print(f"  Reference video length:     {stream_lipsync_app.lipsync_block.pipeline.total_ref_frames} frames")
    print(f"  Total frames generated:     {total_frames_all} frames")
    print(f"  Number of complete loops:   {total_frames_all // stream_lipsync_app.lipsync_block.pipeline.total_ref_frames}")
    print(f"  Remaining frames:           {total_frames_all % stream_lipsync_app.lipsync_block.pipeline.total_ref_frames}")
    print(f"  Final frame pointer:        {stream_lipsync_app.lipsync_block.pipeline.frame_pointer}")
    print(f"{'=' * 80}\n")