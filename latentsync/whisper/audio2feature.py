# Enhanced Audio2Feature with Streaming Continuity
# FINAL FIX: Handles 3D embeddings from Whisper (layers dimension)

from .whisper import load_model
import numpy as np
import torch
import os
from pydub import AudioSegment

class Audio2Feature:
    def __init__(
        self,
        model_path="checkpoints/whisper/tiny.pt",
        device=None,
        audio_embeds_cache_dir=None,
        num_frames=16,
    ):
        self.model = load_model(model_path, device)
        self.audio_embeds_cache_dir = audio_embeds_cache_dir
        self.num_frames = num_frames
        self.embedding_dim = self.model.dims.n_audio_state
        
        # NEW: Streaming continuity components
        self.prev_audio_buffer = None  # Store previous audio context
        self.prev_embeddings_tail = None  # Store last embeddings for smoothing
        self.context_duration_ms = 160  # 800ms context from previous segment
        self.blend_frames = 4  # Smooth transition over 8 frames (~320ms at 25fps)
        self.sample_rate = 16000  # Whisper's expected sample rate
        
    def reset_streaming_state(self):
        """Reset streaming buffers (call between conversations)"""
        self.prev_audio_buffer = None
        self.prev_embeddings_tail = None
        print(" Streaming state reset")
        
    def get_sliced_feature(self, feature_array, vid_idx, audio_feat_length=[2, 2], fps=25):
        """
        Get sliced features based on a given index
        """
        length = len(feature_array)
        selected_feature = []
        selected_idx = []

        center_idx = int(vid_idx * 50 / fps)
        left_idx = center_idx - audio_feat_length[0] * 2
        right_idx = center_idx + (audio_feat_length[1] + 1) * 2

        for idx in range(left_idx, right_idx):
            idx = max(0, idx)
            idx = min(length - 1, idx)
            x = feature_array[idx]
            selected_feature.append(x)
            selected_idx.append(idx)

        selected_feature = torch.cat(selected_feature, dim=0)
        selected_feature = selected_feature.reshape(-1, self.embedding_dim)
        return selected_feature, selected_idx

    def get_sliced_feature_sparse(self, feature_array, vid_idx, audio_feat_length=[2, 2], fps=25):
        """
        Get sliced features based on a given index
        """
        length = len(feature_array)
        selected_feature = []
        selected_idx = []

        for dt in range(-audio_feat_length[0], audio_feat_length[1] + 1):
            left_idx = int((vid_idx + dt) * 50 / fps)
            if left_idx < 1 or left_idx > length - 1:
                left_idx = max(0, left_idx)
                left_idx = min(length - 1, left_idx)

                x = feature_array[left_idx]
                x = x[np.newaxis, :, :]
                x = np.repeat(x, 2, axis=0)
                selected_feature.append(x)
                selected_idx.append(left_idx)
                selected_idx.append(left_idx)
            else:
                x = feature_array[left_idx - 1 : left_idx + 1]
                selected_feature.append(x)
                selected_idx.append(left_idx - 1)
                selected_idx.append(left_idx)
        selected_feature = np.concatenate(selected_feature, axis=0)
        selected_feature = selected_feature.reshape(-1, self.embedding_dim)
        selected_feature = torch.from_numpy(selected_feature)
        return selected_feature, selected_idx

    def feature2chunks(self, feature_array, fps, audio_feat_length=[2, 2]):
        whisper_chunks = []
        whisper_idx_multiplier = 50.0 / fps
        i = 0
        print(f"video in {fps} FPS, audio idx in 50FPS")

        while True:
            start_idx = int(i * whisper_idx_multiplier)
            selected_feature, selected_idx = self.get_sliced_feature(
                feature_array=feature_array, vid_idx=i, audio_feat_length=audio_feat_length, fps=fps
            )
            whisper_chunks.append(selected_feature)
            i += 1
            if start_idx > len(feature_array):
                break

        return whisper_chunks

    def _audio2feat(self, audio_path: str, use_context: bool = False):
        """
        Extract features with optional context from previous segment
        
        Args:
            audio_path: Path to current audio segment (must be a file path)
            use_context: Whether to prepend previous audio context
        """
        
        # Load current audio from file
        current_audio = AudioSegment.from_file(audio_path)
        
        # If streaming mode and we have previous context, prepend it
        if use_context and self.prev_audio_buffer is not None:
            print(f"  📎 Using {len(self.prev_audio_buffer)}ms context from previous segment")
            
            # Combine previous context with current audio
            combined_audio = self.prev_audio_buffer + current_audio
            
            # Export to temporary file for Whisper processing
            temp_path = audio_path.replace('.wav', '_with_context.wav')
            combined_audio.export(temp_path, format="wav")
            
            # Process combined audio
            result = self.model.transcribe(temp_path)
            
            # Calculate how many embedding frames belong to context vs new audio
            context_duration_sec = len(self.prev_audio_buffer) / 1000.0
            context_frames = int(context_duration_sec * 50)  # 50 fps for embeddings
            
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)
        else:
            # Standard processing without context
            result = self.model.transcribe(audio_path)
            context_frames = 0
        
        # Extract embeddings
        embed_list = []
        for emb in result["segments"]:
            encoder_embeddings = emb["encoder_embeddings"]
            encoder_embeddings = encoder_embeddings.transpose(0, 2, 1, 3)
            encoder_embeddings = encoder_embeddings.squeeze(0)
            start_idx = int(emb["start"])
            end_idx = int(emb["end"])
            emb_end_idx = int((end_idx - start_idx) / 2)
            embed_list.append(encoder_embeddings[:emb_end_idx])
        
        concatenated_array = torch.from_numpy(np.concatenate(embed_list, axis=0))
        
        # If we used context, remove the context embeddings
        if use_context and context_frames > 0:
            concatenated_array = concatenated_array[context_frames:]
            print(f"    Trimmed {context_frames} context frames, kept {len(concatenated_array)} frames")
        
        return concatenated_array

    def audio2feat(self, audio_input, use_context=None, use_audio_context=None):
        """
        Main entry point for feature extraction with streaming support
        
        Args:
            audio_input: Can be:
                - String path to audio file
                - AudioSegment object
                - Torch tensor (will be treated as raw audio samples)
            use_context: Whether to use previous audio context for continuity
            use_audio_context: Alternative parameter name (same as use_context)
        """
        
        # Handle parameter naming - accept both use_context and use_audio_context
        if use_audio_context is not None:
            use_context = use_audio_context
        elif use_context is None:
            use_context = True  # Default to True
        
        # Handle different input types
        if isinstance(audio_input, str):
            # String path - use directly or check cache
            audio_path_str = audio_input
            audio_segment = None
            is_streaming = False
            
        elif isinstance(audio_input, AudioSegment):
            # AudioSegment - export to temp file
            temp_path = "/tmp/temp_audio_segment.wav"
            audio_input.export(temp_path, format="wav")
            audio_path_str = temp_path
            audio_segment = audio_input
            is_streaming = True
            
        elif isinstance(audio_input, torch.Tensor):
            # Tensor input - convert to AudioSegment first
            temp_path = "/tmp/temp_audio_tensor.wav"
            
            # Convert tensor to numpy
            if audio_input.is_cuda:
                audio_np = audio_input.cpu().numpy()
            else:
                audio_np = audio_input.numpy()
            
            # Flatten if needed
            if audio_np.ndim > 1:
                audio_np = audio_np.flatten()
            
            # Ensure correct dtype for AudioSegment
            if audio_np.dtype != np.int16:
                # Assuming normalized float audio [-1, 1]
                audio_np = (audio_np * 32767).astype(np.int16)
            
            # Create AudioSegment
            audio_segment = AudioSegment(
                audio_np.tobytes(),
                frame_rate=16000,  # Whisper expects 16kHz
                sample_width=2,
                channels=1
            )
            
            # Export to file
            audio_segment.export(temp_path, format="wav")
            audio_path_str = temp_path
            is_streaming = True
            
        else:
            raise ValueError(f"Unsupported audio input type: {type(audio_input)}. "
                           f"Expected str, AudioSegment, or torch.Tensor")
        
        # Check cache if not streaming and cache is enabled
        if not is_streaming and self.audio_embeds_cache_dir not in ["", None]:
            audio_embeds_cache_path = os.path.join(
                self.audio_embeds_cache_dir, 
                os.path.basename(audio_path_str) + ".pt"
            )
            
            if os.path.isfile(audio_embeds_cache_path):
                try:
                    audio_feat = torch.load(audio_embeds_cache_path)
                    return audio_feat
                except Exception as e:
                    print(f"{type(e).__name__} - {e} - {audio_embeds_cache_path}")
                    os.remove(audio_embeds_cache_path)
        
        # Extract features with or without context
        audio_feat = self._audio2feat(audio_path_str, use_context=use_context)
        
        # Apply embedding smoothing at boundary if we have previous embeddings
        if use_context and self.prev_embeddings_tail is not None:
            audio_feat = self._smooth_embedding_boundary(audio_feat)
        
        # Update buffers for next segment if streaming
        if is_streaming:
            self._update_streaming_buffers(audio_segment, audio_feat)
        
        # Save to cache if not streaming and cache enabled
        if not is_streaming and self.audio_embeds_cache_dir not in ["", None]:
            torch.save(audio_feat, audio_embeds_cache_path)
        
        return audio_feat

    def _smooth_embedding_boundary(self, current_embeddings):
        """
        Smooth the transition between previous and current embeddings
        Uses cosine interpolation for natural blending
        
        Handles both 2D [time, features] and 3D [time, layers, features] tensors
        """
        if self.prev_embeddings_tail is None or len(current_embeddings) < self.blend_frames:
            return current_embeddings
        
        # Take first N frames from current embeddings
        blend_start = current_embeddings[:self.blend_frames].clone()
        
        # Take last N frames from previous embeddings
        blend_end = self.prev_embeddings_tail[-self.blend_frames:].clone()
        
        print(f"    Dimension : blend_start={len(blend_start)}, blend_end={len(blend_end)}")
        
        # Handle dimension mismatches
        blend_frames_actual = min(len(blend_start), len(blend_end))
        
        if len(blend_start) != len(blend_end):
            print(f"    Frame count mismatch: {len(blend_start)} vs {len(blend_end)}")
            blend_start = blend_start[:blend_frames_actual]
            blend_end = blend_end[:blend_frames_actual]
        
        # Check if shapes match (could be 2D or 3D)
        if blend_start.shape != blend_end.shape:
            print(f"    Shape mismatch: {blend_start.shape} vs {blend_end.shape}")
            
            # Flatten to 2D if needed
            if blend_start.ndim == 3 and blend_end.ndim == 3:
                # Both are 3D [time, layers, features]
                # Flatten layers dimension
                blend_start = blend_start.reshape(blend_start.shape[0], -1)
                blend_end = blend_end.reshape(blend_end.shape[0], -1)
                print(f"   Flattened 3D to 2D: {blend_start.shape}")
            elif blend_start.ndim != blend_end.ndim:
                # Different dimensionality - flatten both
                blend_start = blend_start.reshape(blend_frames_actual, -1)
                blend_end = blend_end.reshape(blend_frames_actual, -1)
                print(f"   Flattened to common 2D: {blend_start.shape}")
            
            # Take minimum features if still mismatched
            if blend_start.shape[1] != blend_end.shape[1]:
                min_features = min(blend_start.shape[1], blend_end.shape[1])
                blend_start = blend_start[:, :min_features]
                blend_end = blend_end[:, :min_features]
                print(f"    Trimmed features to: {min_features}")
        
        print(f"    Shape  after trimming: {blend_start.shape} vs {blend_end.shape}")
        
        # Now shapes should match - create interpolation weights
        alpha = torch.linspace(0, 1, blend_frames_actual)
        
        # Reshape alpha to match tensor dimensions
        if blend_start.ndim == 2:
            alpha = alpha.view(-1, 1)  # [time, 1]
        elif blend_start.ndim == 3:
            alpha = alpha.view(-1, 1, 1)  # [time, 1, 1]
        
        # Cosine interpolation for smooth S-curve
        alpha = (1 - torch.cos(alpha * np.pi)) / 2
        alpha = alpha.to(blend_start.device)
        
        # Blend embeddings
        blended = blend_end * (1 - alpha) + blend_start * alpha
        
        # Replace first N frames with blended version
        smoothed_embeddings = current_embeddings.clone()
        
        # Handle dimension differences when replacing
        if smoothed_embeddings[:blend_frames_actual].shape == blended.shape:
            smoothed_embeddings[:blend_frames_actual] = blended
        else:
            # Need to reshape blended to match original dimensions
            if smoothed_embeddings.ndim == 3 and blended.ndim == 2:
                # Unflatten back to 3D
                original_shape = smoothed_embeddings[:blend_frames_actual].shape
                blended = blended.reshape(blend_frames_actual, original_shape[1], -1)
                # Pad or trim features dimension if needed
                if blended.shape[2] < original_shape[2]:
                    pad_size = original_shape[2] - blended.shape[2]
                    blended = torch.nn.functional.pad(blended, (0, pad_size))
                elif blended.shape[2] > original_shape[2]:
                    blended = blended[:, :, :original_shape[2]]
            smoothed_embeddings[:blend_frames_actual] = blended
        
        print(f"  🔄 Applied boundary smoothing over {blend_frames_actual} frames")
        
        return smoothed_embeddings

    def _update_streaming_buffers(self, audio_segment, embeddings):
        """
        Update buffers with current segment data for next iteration
        
        Args:
            audio_segment: Current AudioSegment
            embeddings: Current embeddings tensor (2D or 3D)
        """
        # Store last part of audio as context for next segment
        if len(audio_segment) >= self.context_duration_ms:
            self.prev_audio_buffer = audio_segment[-self.context_duration_ms:]
        else:
            self.prev_audio_buffer = audio_segment
        
        # Store last embeddings for smoothing
        tail_length = min(self.blend_frames * 2, len(embeddings))  # Store 2x blend frames
        self.prev_embeddings_tail = embeddings[-tail_length:].clone()
        
        print(f"  💾 Buffered {len(self.prev_audio_buffer)}ms audio + {tail_length} embedding frames for next segment")

    def crop_overlap_audio_window(self, audio_feat, start_index):
        selected_feature_list = []
        for i in range(start_index, start_index + self.num_frames):
            selected_feature, selected_idx = self.get_sliced_feature(
                feature_array=audio_feat, vid_idx=i, audio_feat_length=[2, 2], fps=25
            )
            selected_feature_list.append(selected_feature)
        mel_overlap = torch.stack(selected_feature_list)
        return mel_overlap


if __name__ == "__main__":
    audio_encoder = Audio2Feature(model_path="checkpoints/whisper/tiny.pt")
    audio_path = "assets/demo1_audio.wav"
    array = audio_encoder.audio2feat(audio_path)
    print(array.shape)
    fps = 25
    whisper_idx_multiplier = 50.0 / fps

    i = 0
    print(f"video in {fps} FPS, audio idx in 50FPS")
    while True:
        start_idx = int(i * whisper_idx_multiplier)
        selected_feature, selected_idx = audio_encoder.get_sliced_feature(
            feature_array=array, vid_idx=i, audio_feat_length=[2, 2], fps=fps
        )
        print(f"video idx {i},\t audio idx {selected_idx},\t shape {selected_feature.shape}")
        i += 1
        if start_idx > len(array):
            break



