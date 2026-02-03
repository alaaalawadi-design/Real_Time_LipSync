import inspect

import cv2
import os

from typing import Callable, List, Optional, Union

import subprocess

import pickle

from pydub import AudioSegment

from torchvision import transforms

import numpy as np

import torch

import torchvision

import math

from diffusers.utils import is_accelerate_available

from packaging import version

from diffusers.configuration_utils import FrozenDict

from diffusers.models import AutoencoderKL

from diffusers.pipeline_utils import DiffusionPipeline

import numpy as np

import torch

from einops import rearrange

from torch.cuda.amp import autocast

from diffusers.schedulers import DPMSolverMultistepScheduler


from diffusers.utils import deprecate, logging

from einops import rearrange

from ..models.unet import UNet3DConditionModel

from ..utils.util import read_video, read_audio, write_video, check_ffmpeg_installed

from ..whisper.audio2feature import Audio2Feature

import tqdm

import time

from pydub import AudioSegment


logger = logging.get_logger(__name__)


class LipsyncPipeline(DiffusionPipeline):
    _optional_components = []

    def __init__(
        self,
        vae: AutoencoderKL,
        audio_encoder: Audio2Feature,
        unet: UNet3DConditionModel,
        scheduler: DPMSolverMultistepScheduler,
        image_processor,  # Pre-computed reference video data cache
        vae_cache_path: str = None,  #  Path for VAE cache
    ):
        self.is_first_chunk_of_audio = True
        self.current_audio_segment = None  # Store current audio segment
        self.fps = 25  # Store fps for audio calculations

        super().__init__()

        self.restoration_batch_size = 16
        self.use_parallel_restoration = True
        self.enable_memory_optimization = True

        # Enable GPU optimizations
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        if (
            hasattr(scheduler.config, "steps_offset")
            and scheduler.config.steps_offset != 1
        ):
            deprecation_message = (
                f"The configuration file of this scheduler: {scheduler} is outdated. `steps_offset`"
                f" should be set to 1 instead of {scheduler.config.steps_offset}. Please make sure "
                "to update the config accordingly as leaving `steps_offset` might led to incorrect results"
                " in future versions. If you have downloaded this checkpoint from the Hugging Face Hub,"
                " it would be very nice if you could open a Pull request for the `scheduler/scheduler_config.json`"
                " file"
            )

            deprecate(
                "steps_offset!=1", "1.0.0", deprecation_message, standard_warn=False
            )

            new_config = dict(scheduler.config)

            new_config["steps_offset"] = 1

            scheduler._internal_dict = FrozenDict(new_config)

        if (
            hasattr(scheduler.config, "clip_sample")
            and scheduler.config.clip_sample is True
        ):
            deprecation_message = (
                f"The configuration file of this scheduler: {scheduler} has not set the configuration `clip_sample`."
                " `clip_sample` should be set to False in the configuration file. Please make sure to update the"
                " config accordingly as not setting `clip_sample` in the config might lead to incorrect results in"
                " future versions. If you have downloaded this checkpoint from the Hugging Face Hub, it would be very"
                " nice if you could open a Pull request for the `scheduler/scheduler_config.json` file"
            )

            deprecate(
                "clip_sample not set", "1.0.0", deprecation_message, standard_warn=False
            )

            new_config = dict(scheduler.config)

            new_config["clip_sample"] = False

            scheduler._internal_dict = FrozenDict(new_config)

        is_unet_version_less_0_9_0 = hasattr(
            unet.config, "_diffusers_version"
        ) and version.parse(
            version.parse(unet.config._diffusers_version).base_version
        ) < version.parse("0.9.0.dev0")

        is_unet_sample_size_less_64 = (
            hasattr(unet.config, "sample_size") and unet.config.sample_size < 64
        )

        if is_unet_version_less_0_9_0 and is_unet_sample_size_less_64:
            deprecation_message = (
                "The configuration file of the unet has set the default `sample_size` to smaller than"
                " 64 which seems highly unlikely. If your checkpoint is a fine-tuned version of any of the"
                " following: \n- CompVis/stable-diffusion-v1-4 \n- CompVis/stable-diffusion-v1-3 \n-"
                " CompVis/stable-diffusion-v1-2 \n- CompVis/stable-diffusion-v1-1 \n- runwayml/stable-diffusion-v1-5"
                " \n- runwayml/stable-diffusion-inpainting \n you should change 'sample_size' to 64 in the"
                " configuration file. Please make sure to update the config accordingly as leaving `sample_size=32`"
                " in the config might lead to incorrect results in future versions. If you have downloaded this"
                " checkpoint from the Hugging Face Hub, it would be very nice if you could open a Pull request for"
                " the `unet/config.json` file"
            )

            deprecate(
                "sample_size<64", "1.0.0", deprecation_message, standard_warn=False
            )

            new_config = dict(unet.config)

            new_config["sample_size"] = 64

            unet._internal_dict = FrozenDict(new_config)

        self.register_modules(
            vae=vae,
            audio_encoder=audio_encoder,
            unet=unet,
            scheduler=scheduler,
        )

        self.image_processor = image_processor

        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)

        self.set_progress_bar_config(desc="Steps")
        self.frame_pointer = 0
        self.total_ref_frames = 0  # Will be set when reference video is loaded
        # VAE cache path
        self.vae_cache_path = vae_cache_path
        self.vae_cache_data = None  # Will store cached VAE results


    def enable_vae_slicing(self):
        self.vae.enable_slicing()

    def enable_sequential_cpu_offload(self, gpu_id=0):
        if is_accelerate_available():
            from accelerate import cpu_offload

        else:
            raise ImportError("Please install accelerate via `pip install accelerate`")

        device = torch.device(f"cuda:{gpu_id}")

        for cpu_offloaded_model in [self.unet, self.text_encoder, self.vae]:
            if cpu_offloaded_model is not None:
                cpu_offload(cpu_offloaded_model, device)


    @property
    def _execution_device(self):
        if self.device != torch.device("meta") or not hasattr(self.unet, "_hf_hook"):
            return self.device

        for module in self.unet.modules():
            if (
                hasattr(module, "_hf_hook")
                and hasattr(module._hf_hook, "execution_device")
                and module._hf_hook.execution_device is not None
            ):
                return torch.device(module._hf_hook.execution_device)

        return self.device


    def decode_latents(self, latents):
        latents = (
            latents / self.vae.config.scaling_factor + self.vae.config.shift_factor
        )

        latents = rearrange(latents, "b c f h w -> (b f) c h w")

        decoded_latents = self.vae.decode(latents).sample

        return decoded_latents



    def prepare_extra_step_kwargs(self, generator, eta):
        # prepare extra kwargs for the scheduler step, since not all schedulers have the same signature

        # eta (Î·) is only used with the DDIMScheduler, it will be ignored for other schedulers.

        # eta corresponds to Î· in DDIM paper: https://arxiv.org/abs/2010.02502

        # and should be between [0, 1]

        accepts_eta = "eta" in set(
            inspect.signature(self.scheduler.step).parameters.keys()
        )

        extra_step_kwargs = {}

        if accepts_eta:
            extra_step_kwargs["eta"] = eta

        # check if the scheduler accepts generator

        accepts_generator = "generator" in set(
            inspect.signature(self.scheduler.step).parameters.keys()
        )

        if accepts_generator:
            extra_step_kwargs["generator"] = generator

        return extra_step_kwargs




    def check_inputs(self, height, width, callback_steps):
        assert height == width, "Height and width must be equal"

        if height % 8 != 0 or width % 8 != 0:
            raise ValueError(
                f"`height` and `width` have to be divisible by 8 but are {height} and {width}."
            )

        if (callback_steps is None) or (
            callback_steps is not None
            and (not isinstance(callback_steps, int) or callback_steps <= 0)
        ):
            raise ValueError(
                f"`callback_steps` has to be a positive integer but is {callback_steps} of type"
                f" {type(callback_steps)}."
            )



    def prepare_latents(
        self,
        batch_size,
        num_frames,
        num_channels_latents,
        height,
        width,
        dtype,
        device,
        generator,
    ):
        shape = (
            batch_size,
            num_channels_latents,
            1,
            height // self.vae_scale_factor,
            width // self.vae_scale_factor,
        )

        rand_device = "cpu" if device.type == "mps" else device

        latents = torch.randn(
            shape, generator=generator, device=rand_device, dtype=dtype
        ).to(device)

        latents = latents.repeat(1, 1, num_frames, 1, 1)

        # scale the initial noise by the standard deviation required by the scheduler

        latents = latents * self.scheduler.init_noise_sigma

        return latents
    



    def prepare_mask_latents(
        self,
        mask,
        masked_image,
        height,
        width,
        dtype,
        device,
        generator,
        do_classifier_free_guidance,
    ):
        # resize the mask to latents shape as we concatenate the mask to the latents

        # we do that before converting to dtype to avoid breaking in case we're using cpu_offload

        # and half precision

        mask = torch.nn.functional.interpolate(
            mask, size=(height // self.vae_scale_factor, width // self.vae_scale_factor)
        )

        masked_image = masked_image.to(device=device, dtype=dtype)

        # encode the mask image into latents space so we can concatenate it to the latents

        masked_image_latents = self.vae.encode(masked_image).latent_dist.sample(
            generator=generator
        )

        masked_image_latents = (
            masked_image_latents - self.vae.config.shift_factor
        ) * self.vae.config.scaling_factor

        # aligning device to prevent device errors when concating it with the latent model input

        masked_image_latents = masked_image_latents.to(device=device, dtype=dtype)

        mask = mask.to(device=device, dtype=dtype)

        # assume batch size = 1

        mask = rearrange(mask, "f c h w -> 1 c f h w")

        masked_image_latents = rearrange(masked_image_latents, "f c h w -> 1 c f h w")

        mask = torch.cat([mask] * 2) if do_classifier_free_guidance else mask

        masked_image_latents = (
            torch.cat([masked_image_latents] * 2)
            if do_classifier_free_guidance
            else masked_image_latents
        )

        return mask, masked_image_latents





    def prepare_image_latents(
        self, images, device, dtype, generator, do_classifier_free_guidance
    ):
        images = images.to(device=device, dtype=dtype)

        image_latents = self.vae.encode(images).latent_dist.sample(generator=generator)

        image_latents = (
            image_latents - self.vae.config.shift_factor
        ) * self.vae.config.scaling_factor

        image_latents = rearrange(image_latents, "f c h w -> 1 c f h w")

        image_latents = (
            torch.cat([image_latents] * 2)
            if do_classifier_free_guidance
            else image_latents
        )

        return image_latents
    


    def set_progress_bar_config(self, **kwargs):
        if not hasattr(self, "_progress_bar_config"):
            self._progress_bar_config = {}

        self._progress_bar_config.update(kwargs)


    @staticmethod
    def paste_surrounding_pixels_back(
        decoded_latents, pixel_values, masks, device, weight_dtype
    ):
        # Paste the surrounding pixels back, because we only want to change the mouth region

        pixel_values = pixel_values.to(device=device, dtype=weight_dtype)

        masks = masks.to(device=device, dtype=weight_dtype)

        combined_pixel_values = decoded_latents * masks + pixel_values * (1 - masks)

        return combined_pixel_values



    @staticmethod
    def pixel_values_to_images(pixel_values: torch.Tensor):
        pixel_values = rearrange(pixel_values, "f c h w -> f h w c")

        pixel_values = (pixel_values / 2 + 0.5).clamp(0, 1)

        images = (pixel_values * 255).to(torch.uint8)

        images = images.cpu().numpy()

        return images
    


    def affine_transform_video(self, video_path):
        video_frames = read_video(video_path, use_decord=False)

        faces = []

        boxes = []

        affine_matrices = []

        for frame in tqdm.tqdm(video_frames):
            face, box, affine_matrix = self.image_processor.affine_transform(frame)

            faces.append(face)

            boxes.append(box)

            affine_matrices.append(affine_matrix)

        faces = torch.stack(faces)

        return faces, video_frames, boxes, affine_matrices

    def restore_video(
        self,
        faces: torch.Tensor,
        video_frames: np.ndarray,
        boxes: list,
        affine_matrices: list,
    ):
        video_frames = video_frames[: len(faces)]

        out_frames = []

        # for index, face in enumerate(tqdm.tqdm(faces)):
        for index, face in enumerate(faces):
            x1, y1, x2, y2 = boxes[index]
            height = int(y2 - y1)
            width = int(x2 - x1)

            # Resize generated face to match region
            face = torchvision.transforms.functional.resize(
                face,
                size=(height, width),
                interpolation=transforms.InterpolationMode.BICUBIC,
                antialias=True,
            )
            face = face.to(
                dtype=self.image_processor.restorer.dtype,
                device=self.image_processor.restorer.device,
            )
            # Fix affine matrix shape - ensure it's 2x3
            affine_matrix = affine_matrices[index]
            if isinstance(affine_matrix, torch.Tensor):
                affine_matrix = affine_matrix.detach().cpu().numpy()

            #  different possible shapes

            if affine_matrix.ndim == 4:  # [1, 1, 2, 3] -> [2, 3]
                affine_matrix = affine_matrix.squeeze()
            elif affine_matrix.ndim == 3:  # [1, 2, 3] -> [2, 3]
                affine_matrix = affine_matrix.squeeze(0)
            elif affine_matrix.ndim == 2 and affine_matrix.shape == (2, 3):
                # already correct shape
                pass
            else:
                # Create identity transform as fallback
                affine_matrix = np.array(
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32
                )
            # Convert back to tensor with correct shape [1, 2, 3] for Kornia
            affine_matrix = (
                torch.from_numpy(affine_matrix)
                .unsqueeze(0)
                .to(
                    dtype=self.image_processor.restorer.dtype,
                    device=self.image_processor.restorer.device,
                )
            )
            # Blend generated face back into original frame
            out_frame = self.image_processor.restorer.restore_img(
                video_frames[index], face, affine_matrix
            )
            # Convert to numpy uint8 for drawing
            if isinstance(out_frame, torch.Tensor):
                out_frame = out_frame.detach().cpu().numpy()
                if out_frame.ndim == 3 and out_frame.shape[0] in [1, 3]:
                    out_frame = np.transpose(out_frame, (1, 2, 0))
                out_frame = (out_frame * 255).clip(0, 255).astype(np.uint8)
            out_frames.append(out_frame)

        return np.stack(out_frames, axis=0)
    



    # VAE preprocessing and caching functions

    def compute_and_cache_vae_data(
        self,
        height,
        width,
        weight_dtype,
        device,
        generator,
        do_classifier_free_guidance,
    ):
        """Compute VAE preprocessing for all reference frames and cache the results."""

        print(" Computing VAE preprocessing for all reference frames (first run)...")

        all_pixel_values = []

        all_mask_latents = []

        all_masked_image_latents = []

        all_image_latents = []

        all_masks = []

        total_frames = len(self.all_faces)

        # Process all frames at once

        for i in tqdm.tqdm(
            range(0, total_frames, 16), desc="Computing VAE data for all frames..."
        ):
            end_idx = min(i + 16, total_frames)

            batch_faces = self.all_faces[i:end_idx]

            # Face parsing and mask generation

            pixel_values, masked_pixel_values, masks = (
                self.image_processor.prepare_masks_and_masked_images(
                    batch_faces, affine_transform=False
                )
            )

            # VAE encode

            mask_latents, masked_image_latents = self.prepare_mask_latents(
                masks,
                masked_pixel_values,
                height,
                width,
                weight_dtype,
                device,
                generator,
                do_classifier_free_guidance,
            )

            image_latents = self.prepare_image_latents(
                pixel_values,
                device,
                weight_dtype,
                generator,
                do_classifier_free_guidance,
            )

            # Store results

            all_pixel_values.append(pixel_values)

            all_mask_latents.append(mask_latents)

            all_masked_image_latents.append(masked_image_latents)

            all_image_latents.append(image_latents)

            all_masks.append(masks)

        # Combine all batches

        # vae_cache_data = {
        #     "pixel_values": torch.cat(all_pixel_values, dim=0),
        #     "mask_latents": torch.cat(
        #         all_mask_latents, dim=2
        #     ),  # Concatenate along frame dimension
        #     "masked_image_latents": torch.cat(all_masked_image_latents, dim=2),
        #     "image_latents": torch.cat(all_image_latents, dim=2),
        #     "masks": torch.cat(all_masks, dim=0),
        #     # ENHANCEMENT: Store geometry data in cache too
        #     # 'boxes': self.all_boxes,
        #     "boxes": self.all_boxes.copy(),
        #     # 'affine_matrices': self.all_affine_matrices,
        #     "affine_matrices": [
        #         m.copy() if isinstance(m, np.ndarray) else m
        #         for m in self.all_affine_matrices
        #     ],
        #     "num_ref_frames": total_frames,  # Store this for validatio
        # }

        # ✅ FIX: Normalize geometry data BEFORE caching
        print("🔧 Normalizing geometry data for cache...")
        normalized_boxes = []
        normalized_affines = []

        for idx, (box, affine) in enumerate(zip(self.all_boxes, self.all_affine_matrices)):
            # Normalize box to numpy array
            if isinstance(box, torch.Tensor):
                box = box.detach().cpu().numpy()
            box = np.array(box, dtype=np.float32)
            normalized_boxes.append(box)
            
            # Normalize affine to EXACTLY (2, 3) shape
            if isinstance(affine, torch.Tensor):
                affine = affine.detach().cpu().numpy()
            
            affine = np.array(affine, dtype=np.float32)
            
            # Squeeze any extra dimensions
            while affine.ndim > 2:
                affine = affine.squeeze()
            
            # Validate shape - THIS IS CRITICAL
            if affine.shape != (2, 3):
                print(f"⚠️  Frame {idx}: Invalid affine shape {affine.shape}, using identity")
                affine = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
            
            normalized_affines.append(affine)

        # Verify normalization
        print(f"✅ Geometry normalization complete:")
        print(f"   Boxes: {len(normalized_boxes)} items")
        print(f"   Affines: {len(normalized_affines)} items")
        print(f"   Sample affine shape: {normalized_affines[0].shape}")
        print(f"   All affines (2,3)? {all(a.shape == (2,3) for a in normalized_affines)}")

        vae_cache_data = {
            "pixel_values": torch.cat(all_pixel_values, dim=0),
            "mask_latents": torch.cat(all_mask_latents, dim=2),
            "masked_image_latents": torch.cat(all_masked_image_latents, dim=2),
            "image_latents": torch.cat(all_image_latents, dim=2),
            "masks": torch.cat(all_masks, dim=0),
            "boxes": normalized_boxes,  # ✅ Normalized
            "affine_matrices": normalized_affines,  # ✅ All (2,3)
            "num_ref_frames": total_frames,
            "cache_version": "v2.0_fixed",  # Add version marker
        }

        # Save to cache file

        with open(self.vae_cache_path, "wb") as f:
            pickle.dump(vae_cache_data, f)

        return vae_cache_data



    # def load_vae_cache(self):
    #     """Load cached VAE preprocessing results."""

    #     if os.path.exists(self.vae_cache_path):
    #         with open(self.vae_cache_path, "rb") as f:
    #             cache_data = pickle.load(f)
    #         # If geometry data is in cache, use it
    #         if "boxes" in cache_data:
    #             self.all_boxes = cache_data["boxes"]
    #             self.all_affine_matrices = cache_data["affine_matrices"]
    #         return cache_data
    #     return None
        
        
    def load_vae_cache(self):
        """Load cached VAE preprocessing results with validation."""
        if not os.path.exists(self.vae_cache_path):
            print("VAE not Computet")
            return None
        
        print(f" Loading VAE cache from {self.vae_cache_path}...")
        
        try:
            with open(self.vae_cache_path, "rb") as f:
                cache_data = pickle.load(f)
        except Exception as e:
            # print(f"⚠️  Cache load failed: {e}")
            print("🔄 Will recompute cache...")
            return None
        
        # ✅ FIX: Validate cache integrity
        num_vae_frames = cache_data["pixel_values"].shape[0]
        
        # print(f"🔍 Validating cache integrity...")
        # print(f"   VAE frames: {num_vae_frames}")
        
        if "boxes" in cache_data:
            num_boxes = len(cache_data["boxes"])
            num_affines = len(cache_data["affine_matrices"])
            
            # Check counts match
            if num_boxes != num_vae_frames or num_affines != num_vae_frames:
                print(f"❌ Cache geometry mismatch!")
                print(f"   VAE frames: {num_vae_frames}")
                print(f"   Boxes: {num_boxes}")
                print(f"   Affines: {num_affines}")
                print(f"🔄 Recomputing cache...")
                return None
            
            # Check for old cache version
            if "cache_version" not in cache_data:
                print(f"⚠️  Old cache version detected (pre-fix)")
                print(f"🔄 Recomputing with fixed format...")
                return None
            
            # Check affine shapes (sample first 5)
            invalid_affines = []
            for i in range(min(5, len(cache_data["affine_matrices"]))):
                affine = cache_data["affine_matrices"][i]
                if np.array(affine).shape != (2, 3):
                    invalid_affines.append((i, np.array(affine).shape))
            
            if invalid_affines:
                print(f"❌ Invalid affine shapes detected:")
                for idx, shape in invalid_affines:
                    print(f"   Index {idx}: {shape}")
                print(f"🔄 Cache corrupted, recomputing...")
                return None
            
            print(f"✅ Cache validation passed!")
            print(f"   Cache version: {cache_data.get('cache_version', 'unknown')}")
            print(f"   Boxes: {num_boxes}")
            print(f"   Affines: {num_affines}")
            
            # Load geometry data
            self.all_boxes = cache_data["boxes"]
            self.all_affine_matrices = cache_data["affine_matrices"]
            
            return cache_data
        else:
            print(f"⚠️  Cache missing geometry data")
            return cache_data
        
        

    def get_vae_data_for_frames(self, start_idx, end_idx, num_frames, device):
        """
        Extract VAE + geometry data with proper wraparound for continuous looping.
        """
        total_cached_frames = self.vae_cache_data["pixel_values"].shape[0]
        
        # Ensure indices are within bounds using modulo
        start_idx = start_idx % total_cached_frames
        
        # Calculate how many frames we need
        required_frames = end_idx - start_idx
        
        # Calculate actual frame indices with proper wraparound
        frame_indices = []
        current_idx = start_idx
        for i in range(required_frames):
            frame_indices.append(current_idx % total_cached_frames)
            current_idx += 1
        
        # Pad to num_frames if needed
        while len(frame_indices) < num_frames:
            frame_indices.append(frame_indices[-1])
        
        # Trim to exact num_frames
        frame_indices = frame_indices[:num_frames]
        
        # Extract VAE tensors using calculated indices
        pixel_values_list = []
        masks_list = []
        
        for idx in frame_indices:
            pixel_values_list.append(self.vae_cache_data["pixel_values"][idx:idx + 1])
            masks_list.append(self.vae_cache_data["masks"][idx:idx + 1])
        
        pixel_values = torch.cat(pixel_values_list, dim=0)
        masks = torch.cat(masks_list, dim=0)
        
        # Handle latent tensors
        mask_latents_list = []
        masked_image_latents_list = []
        image_latents_list = []
        
        for idx in frame_indices:
            mask_latents_list.append(
                self.vae_cache_data["mask_latents"][:, :, idx:idx + 1]
            )
            masked_image_latents_list.append(
                self.vae_cache_data["masked_image_latents"][:, :, idx:idx + 1]
            )
            image_latents_list.append(
                self.vae_cache_data["image_latents"][:, :, idx:idx + 1]
            )
        
        mask_latents = torch.cat(mask_latents_list, dim=2)
        masked_image_latents = torch.cat(masked_image_latents_list, dim=2)
        image_latents = torch.cat(image_latents_list, dim=2)
        
        # # Extract geometry data using the same indices
        # boxes_list = []
        # affine_list = []
        
        # for idx in frame_indices:
        #     if "boxes" in self.vae_cache_data:
        #         boxes_list.append(self.vae_cache_data["boxes"][idx])
        #         affine_list.append(self.vae_cache_data["affine_matrices"][idx])
        
        # # Convert to numpy arrays safely
        # boxes = np.array(
        #     [
        #         b.detach().cpu().numpy() if isinstance(b, torch.Tensor) else b
        #         for b in boxes_list
        #     ]
        # )
        # affine_matrices = np.array(
        #     [
        #         m.detach().cpu().numpy() if isinstance(m, torch.Tensor) else m
        #         for m in affine_list
        #     ]
        # )

        #  Extract geometry data WITHOUT np.array() wrapping
        boxes = []
        affine_matrices = []

        if "boxes" in self.vae_cache_data:
            for idx in frame_indices:
                box = self.vae_cache_data["boxes"][idx]
                affine = self.vae_cache_data["affine_matrices"][idx]
                
                # Boxes should already be normalized in cache, just copy
                if isinstance(box, torch.Tensor):
                    box = box.detach().cpu().numpy()
                boxes.append(box)
                
                # Affines should already be (2, 3) in cache
                if isinstance(affine, torch.Tensor):
                    affine = affine.detach().cpu().numpy()
                
                # Safety check - this should never trigger with fixed cache
                if affine.shape != (2, 3):
                    print(f"⚠️  WARNING: Affine shape mismatch at idx {idx}: {affine.shape}")
                    print(f"   This shouldn't happen with fixed cache! Using identity transform.")
                    affine = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
                
                affine_matrices.append(affine)

        # ✅ CRITICAL: Keep as lists, DON'T wrap in np.array()!
        # This prevents shape changes that trigger identity transform fallbacks
                
        
        # Move tensors to device
        pixel_values = pixel_values.to(device)
        mask_latents = mask_latents.to(device)
        masked_image_latents = masked_image_latents.to(device)
        image_latents = image_latents.to(device)
        masks = masks.to(device)
        
        return (
            pixel_values,
            mask_latents,
            masked_image_latents,
            image_latents,
            masks,
            boxes,
            affine_matrices,
        )
    


    def reset_for_warmup(self):
        # """Reset state after warmup - full reset including frame pointer."""
        # for attr in ["faces", "original_video_frames", "boxes", "affine_matrices"]:
        #     if hasattr(self, attr):
        #         delattr(self, attr)
        self.frame_pointer = 0


    def process_first_segment_clean(self  , audio_segment, audio_encoder, noisy_frames=3):
        """
        Process first segment with noisy frames replaced by neutral transition
        Audio stays unchanged = zero drift guaranteed!
        """

        print("  🎬 First segment - applying clean start...")
        
        # Step 1: Add silent padding (for context)
        silence = AudioSegment.silent(duration=800, frame_rate=audio_segment.frame_rate)
        padded_audio = silence + audio_segment
        
        # Step 2: Process with Whisper
        embeddings = audio_encoder.audio2feat(padded_audio, use_context=False)
        
        # Step 3: Trim silence frames (800ms = 40 frames @ 50fps)
        embeddings = embeddings[40:]
        
        # Step 4: Replace noisy frames with smooth neutral transition
        print(f"  🔄 Replacing first {noisy_frames} noisy frames with neutral...")
        
        # Use frame 3 (first clean frame) as neutral reference
        neutral_embedding = embeddings[noisy_frames].clone()
        
        # Create smooth transition from neutral to noisy frames
        for i in range(noisy_frames):
            # Cosine interpolation: smooth S-curve
            alpha = i / noisy_frames
            alpha = (1 - np.cos(alpha * np.pi)) / 2
            
            # Blend: 100% neutral → 0% neutral over 3 frames
            embeddings[i] = (1 - alpha) * neutral_embedding + alpha * embeddings[i]
        
        # Step 5: Verify sync
        EMBEDDING_FPS = 50
        expected_audio_ms = int((len(embeddings) / EMBEDDING_FPS) * 1000)
        actual_audio_ms = len(audio_segment)
        drift = abs(expected_audio_ms - actual_audio_ms)
        
        print(f"  📊 Sync verification:")
        print(f"     Embeddings: {len(embeddings)} frames @ 50fps")
        print(f"     Expected audio: {expected_audio_ms}ms")
        print(f"     Actual audio: {actual_audio_ms}ms")
        print(f"     Drift: {drift}ms {'✅' if drift < 30 else '⚠️'}")
        
        return embeddings, audio_segment  # Audio unchanged!
    @torch.no_grad()
    def __call__(
        self,
        audio,
        tmp_audio_path: str,
        video_out_path: str,
        num_frames: int = 16,
        video_fps: int = 25,
        audio_sample_rate: int = 16000,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 15,
        guidance_scale: float = 2,
        weight_dtype: Optional[torch.dtype] = torch.float16,
        eta: float = 0.0,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        callback: Optional[Callable[[int, int, torch.FloatTensor], None]] = None,
        callback_steps: Optional[int] = 1,
        streaming_mode: bool = True,

        use_audio_context=True
    ):
        self.unet.eval()
        self.unet.enable_gradient_checkpointing()
        if hasattr(self.unet, "to"):
            self.unet = self.unet.to(memory_format=torch.channels_last)
        self.unet.half()

        # Setup
        batch_size = 1
        device = self._execution_device
        height = height or self.unet.config.sample_size * self.vae_scale_factor
        width = width or self.unet.config.sample_size * self.vae_scale_factor
        self.fps = video_fps

        #  add 1: Store audio WITHOUT adding silence
        # Save audio directly for whisper processing
        audio.export(tmp_audio_path, format="wav")
        audio_samples = read_audio(str(tmp_audio_path), audio_sample_rate)
        original_audio_segment = audio  # Store for slicing later

        # Checks
        self.check_inputs(height, width, callback_steps)
        do_cfg = guidance_scale > 1.0

        # Scheduler
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps
        extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)
        self.video_fps = video_fps

        # Audio features
        # if self.unet.add_audio_layer:
        #     whisper_feature = self.audio_encoder.audio2feat(audio_samples)
        #     whisper_chunks = self.audio_encoder.feature2chunks(
        #         feature_array=whisper_feature, fps=video_fps
        #     )
        #     total_frames = len(whisper_chunks)
        # else:
        #     whisper_chunks = None
        #     total_frames = num_frames


        # Audio features


        if self.unet.add_audio_layer:

            # if use_audio_context == False : 
            #             print("heere one timeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee")
            #             whisper_feature, audio_segment = self.process_first_segment_clean(
            #             original_audio_segment, 
            #             self.audio_encoder,
            #             noisy_frames=3
            #                               )
                        


            whisper_feature = self.audio_encoder.audio2feat(audio_samples  , use_context =use_audio_context )
            whisper_chunks = self.audio_encoder.feature2chunks(
                feature_array=whisper_feature, fps=video_fps
            )
            
            #  FIX: Calculate expected frames based on ACTUAL audio duration
            audio_duration_seconds = len(original_audio_segment) / 1000.0  # Convert ms to seconds
            expected_frames = int(audio_duration_seconds * video_fps)
            
            #  Trim whisper chunks to match actual audio duration
            # here i found that wisper genertae 18 frame so i remove them 
            print("Before :  whisper_chunks" , len(whisper_chunks) , "expected_frames" ,( expected_frames ) )

            if len(whisper_chunks) > expected_frames:
                print(f"  [WHISPER DEBUG] Trimming {len(whisper_chunks)} chunks to {expected_frames} (audio: {audio_duration_seconds:.2f}s)")
                whisper_chunks = whisper_chunks[:expected_frames]
            
            total_frames = len(whisper_chunks)
            
            print(f"  [AUDIO-VIDEO SYNC] Audio: {len(original_audio_segment)}ms, Frames: {total_frames}, Expected: {expected_frames}")
        else:
            whisper_chunks = None
            total_frames = num_frames

 
        # Prepare latents


        # Prepare latents
        num_channels_latents = self.vae.config.latent_channels
        all_latents = self.prepare_latents(
            batch_size,
            total_frames,
            num_channels_latents,
            height,
            width,
            weight_dtype,
            device,
            generator,
        )
        

        #  Store initial frame pointer for this segment
        initial_frame_pointer = self.frame_pointer
        print(f"video in {video_fps} FPS, audio idx in {video_fps*2}FPS")
        print(f"Segment starting at frame_pointer: {self.frame_pointer}")
        print(f"Total frames to generate: {total_frames}")
        
        # Set ref video data with wraparound
        self.set_ref_video_data(
            start=self.frame_pointer, 
            end=self.frame_pointer + total_frames
        )



        # Load VAE cache if needed
        if self.vae_cache_data is None:
            self.vae_cache_data = self.load_vae_cache()
            if self.vae_cache_data is None:
                self.vae_cache_data = self.compute_and_cache_vae_data(
                    height, width, weight_dtype, device, generator, do_cfg
                )

        # # === VAE CACHE LOADING ===
        # if self.vae_cache_data is None:
        #     print("⚠️  VAE cache is None, attempting to load...")
        #     t0 = time.perf_counter()
        #     self.vae_cache_data = self.load_vae_cache()
        #     duration = (time.perf_counter() - t0) * 1000
        #     # pipeline_debugger.vae_cache_loads += 1
        #     print(f"  ⏱️  VAE cache load: {duration:.2f}ms")
            
        #     if self.vae_cache_data is None:
        #         print("⚠️  VAE cache not found, computing from scratch...")
        #         t0 = time.perf_counter()
        #         # Call your existing compute_and_cache_vae_data
        #         # pipeline_debugger.vae_computations += 1
        #         duration = (time.perf_counter() - t0) * 1000
        #         print(f"  ⏱️  VAE computation: {duration:.2f}ms")
        # else:
        #     print("✅ VAE cache already loaded (skipping load)")


        # Preprocess audio embeddings
        print(" Preprocessing audio embeddings...")
        num_inferences = math.ceil(total_frames / num_frames)
        all_audio_embeds = []

        for i in range(num_inferences):
            start_idx = i * num_frames
            end_idx = min(start_idx + num_frames, total_frames)
            cur_len = end_idx - start_idx

            if self.unet.add_audio_layer and whisper_chunks:
                chunk_feats = whisper_chunks[start_idx:end_idx]

                if cur_len < num_frames:
                    last_feat = chunk_feats[-1]
                    chunk_feats.extend([last_feat] * (num_frames - cur_len))
                
                audio_embeds = torch.stack(chunk_feats[:num_frames]).to(
                    device, dtype=weight_dtype
                )

                if do_cfg:
                    null_audio_embeds = torch.zeros_like(audio_embeds)
                    audio_embeds = torch.cat([null_audio_embeds, audio_embeds], dim=0)
            else:
                audio_embeds = None
            all_audio_embeds.append(audio_embeds)

        # Start streaming inference
        print("✨ Starting streaming inference (rolling buffer mode)...")
        batch_index = 0
        num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order

        for i in range(num_inferences):
            start_idx = i * num_frames
            end_idx = min(start_idx + num_frames, total_frames)
            cur_len = end_idx - start_idx

            # Get VAE data with proper frame pointer offset
            (
                pixel_values,
                mask_latents,
                masked_image_latents,
                image_latents,
                masks,
                boxes,
                affine_matrices,
            ) = self.get_vae_data_for_frames(
                initial_frame_pointer + start_idx,
                initial_frame_pointer + end_idx,
                num_frames,
                device,
            )


            

            # Per-chunk latents
            latents = all_latents[:, :, start_idx:end_idx]

            # Pad if needed
            if cur_len < num_frames:
                padding_needed = num_frames - cur_len
                last_latent = latents[:, :, -1:, :, :]
                padding_latents = last_latent.repeat(1, 1, padding_needed, 1, 1)
                latents = torch.cat([latents, padding_latents], dim=2)

            audio_embeds = all_audio_embeds[i]

            # Denoising loop
            for j, t in enumerate(timesteps):
                latent_in = torch.cat([latents] * 2, dim=0) if do_cfg else latents
                latent_in = self.scheduler.scale_model_input(latent_in, t)
                latent_in = torch.cat(
                    [latent_in, mask_latents, masked_image_latents, image_latents],
                    dim=1,
                )

                noise_pred = self.unet(
                    latent_in, t, encoder_hidden_states=audio_embeds
                ).sample

                if do_cfg:
                    half = noise_pred.shape[0] // 2
                    noise_uncond, noise_text = noise_pred[:half], noise_pred[half:]
                    noise_pred = noise_uncond + guidance_scale * (
                        noise_text - noise_uncond
                    )

                latents = self.scheduler.step(
                    noise_pred, t, latents, **extra_step_kwargs
                ).prev_sample

                if j == len(timesteps) - 1 or (
                    (j + 1) > num_warmup_steps and (j + 1) % self.scheduler.order == 0
                ):
                    if callback is not None and j % callback_steps == 0:
                        callback(j, t, latents)

            # Decode
            decoded = self.decode_latents(latents)
            decoded = self.paste_surrounding_pixels_back(
                decoded, pixel_values, 1 - masks, device, weight_dtype
            )

            # Trim padding
            if cur_len < num_frames:
                decoded = decoded[:cur_len]

            # # Restore
            # chunk_original_frames = self.original_video_frames[start_idx:end_idx]
            # restored_frames = self.restore_video(
            #     decoded,
            #     chunk_original_frames,
            #     boxes[:cur_len],
            #     affine_matrices[:cur_len],
            # )
            #  Adjust frame extraction and remove redundant truncation
            chunk_original_frames = self.original_video_frames[start_idx:start_idx+cur_len]
            restored_frames = self.restore_video(
                decoded,  # Already trimmed above if needed
                chunk_original_frames,
                boxes,  #  Already correct length from get_vae_data_for_frames()
                affine_matrices,  #  Already correct length
            )


            # add  2: Calculate audio slice WITHOUT any offset or padding assumptions
            audio_slice = self.calculate_audio_for_batch_no_padding(
                batch_index, len(restored_frames), original_audio_segment
            )
           # Quick info print
            print(f"\\n[Batch {batch_index}] Frames: {restored_frames.shape} | Audio: {len(audio_slice) if audio_slice else 0}ms @ {audio_slice.frame_rate if audio_slice else 0}Hz")


            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            yield (restored_frames, audio_slice)
            batch_index += 1

        # add UPDATE FRAME POINTER for next segment with wraparound
        self.frame_pointer = (self.frame_pointer + total_frames) % self.total_ref_frames
        print(f"  [FRAME POINTER] Segment complete. Updated to: {self.frame_pointer}")






    def replace_noisy_with_neutral(embeddings, skip_frames=3):
        """
        Replace noisy first frames with neutral embeddings
        Maintains frame count and provides smooth start
        
        Args:
            embeddings: [N, 384] tensor
            skip_frames: Number of noisy frames to replace
        
        Returns:
            embeddings with smooth start
        """
        import torch
        
        if len(embeddings) <= skip_frames:
            return embeddings
        
        # Option A: Use frame 'skip_frames' as the neutral reference
        # (First clean frame becomes the baseline)
        neutral_embedding = embeddings[skip_frames].clone()
        
        # Option B: Average of frames skip_frames to skip_frames+5
        # (More stable baseline)
        # neutral_embedding = embeddings[skip_frames:skip_frames+5].mean(dim=0)
        
        # Create smooth transition from neutral to actual embeddings
        print(f"  🔄 Replacing first {skip_frames} noisy frames with neutral")
        
        for i in range(skip_frames):
            # Cosine interpolation from neutral to actual
            alpha = i / skip_frames
            alpha = (1 - np.cos(alpha * np.pi)) / 2  # Smooth curve
            
            # Blend: start with neutral, gradually transition to noisy frame
            embeddings[i] = (1 - alpha) * neutral_embedding + alpha * embeddings[i]
        
        print(f"   Smooth transition from neutral to speech")
        
        return embeddings



    def calculate_audio_for_batch_no_padding(self, batch_index, num_frames, original_audio):
        """
        add FIX 3: Calculate audio slice with NO padding/skipping assumptions.
        Direct frame-to-audio mapping.
        """
        if original_audio is None:
            return None

        ms_per_frame = 1000 / self.fps  # 40ms per frame at 25fps

        # Calculate absolute frame position
        absolute_start_frame = batch_index * 16  # Each batch processes 16 frames
        absolute_end_frame = absolute_start_frame + num_frames

        # Convert directly to audio time
        audio_start_ms = int(absolute_start_frame * ms_per_frame)
        audio_end_ms = int(absolute_end_frame * ms_per_frame)

        total_audio_ms = len(original_audio)

        # Handle audio exhaustion
        if audio_start_ms >= total_audio_ms:
            expected_duration_ms = num_frames * int(ms_per_frame)
            print(f"  [INFO] Batch {batch_index}: Audio exhausted, returning {expected_duration_ms}ms silence")
            return AudioSegment.silent(duration=expected_duration_ms, frame_rate=24000)
        
        # Clamp end to available audio
        audio_end_ms = min(audio_end_ms, total_audio_ms)

        # Extract audio slice
        audio_slice = original_audio[audio_start_ms:audio_end_ms]

        # Pad with silence if we ran out of audio
        if len(audio_slice) < num_frames * ms_per_frame:
            remaining_ms = int(num_frames * ms_per_frame - len(audio_slice))
            silence = AudioSegment.silent(duration=remaining_ms, frame_rate=24000)
            audio_slice = audio_slice + silence
            print(f"  [INFO] Batch {batch_index}: Audio exhausted, returning {len(audio_slice)}ms silence")

        return audio_slice



    def prepare_ref_video(self, video_path, saved_video_data_path):
        if not os.path.exists(saved_video_data_path):
            print("ref video not exist we create ")
            (
                self.all_faces,
                self.all_original_video_frames,
                self.all_boxes,
                self.all_affine_matrices,
            ) = self.affine_transform_video(video_path)

            with open(saved_video_data_path, "wb") as f:
                pickle.dump(
                    [
                        self.all_faces,
                        self.all_original_video_frames,
                        self.all_boxes,
                        self.all_affine_matrices,
                    ],
                    f,
                )

        else:
            with open(saved_video_data_path, "rb") as f:
                out_video_with_scielnt = pickle.load(f)
                print("load the refvideo")

            (
                self.all_faces,
                self.all_original_video_frames,
                self.all_boxes,
                self.all_affine_matrices,
            ) = out_video_with_scielnt

        self.total_ref_frames = len(self.all_faces)

        print(f"📹 Reference video has {len(self.all_faces)} frames")
        print(
            f"   At 25fps, this is {len(self.all_faces) / 25:.2f} seconds of reference material"
        )




    def set_pointer(self, start_number):
        total_frames = len(self.all_faces)

        self.frame_pointer = start_number % total_frames


    def set_ref_video_data(self, start=0, end=None):
        total_frames = len(self.all_faces)

        if end is None:
            end = total_frames

        required_frames = end - start

        if required_frames <= total_frames:
            # Simple case or wraparound
            actual_end = end % total_frames if end > total_frames else end

            if start < actual_end:
                self.faces = self.all_faces[start:actual_end]
                self.original_video_frames = self.all_original_video_frames[
                    start:actual_end
                ]
                self.boxes = self.all_boxes[start:actual_end]
                self.affine_matrices = self.all_affine_matrices[start:actual_end]
            else:
                # Wraparound case
                self.faces = torch.cat(
                    (self.all_faces[start:], self.all_faces[:actual_end]), dim=0
                )
                self.original_video_frames = np.concatenate(
                    (
                        self.all_original_video_frames[start:],
                        self.all_original_video_frames[:actual_end],
                    ),
                    axis=0,
                )
                self.boxes = self.all_boxes[start:] + self.all_boxes[:actual_end]
                self.affine_matrices = (
                    self.all_affine_matrices[start:]
                    + self.all_affine_matrices[:actual_end]
                )
        # else:
        #     # Need more frames than available - proper looping
        #     full_cycles = required_frames // total_frames
        #     remaining_frames = required_frames % total_frames

        #     # Properly cycle all data
        #     self.faces = torch.cat(
        #         [self.all_faces] * full_cycles + [self.all_faces[:remaining_frames]],
        #         dim=0,
        #     )
        #     self.original_video_frames = np.concatenate(
        #         [self.all_original_video_frames] * full_cycles
        #         + [self.all_original_video_frames[:remaining_frames]],
        #         axis=0,
        #     )

        #     # Properly cycle geometry data
        #     self.boxes = []
        #     self.affine_matrices = []
        #     for _ in range(full_cycles):
        #         self.boxes.extend(self.all_boxes)
        #         self.affine_matrices.extend(self.all_affine_matrices)
        #     self.boxes.extend(self.all_boxes[:remaining_frames])
        #     self.affine_matrices.extend(self.all_affine_matrices[:remaining_frames])


        else:
            # Need more frames than available - proper looping
            # ✅ FIX: Start from 'start' position and wrap around correctly
            
            actual_start = start % total_frames
            

            print(f"🎬 [SET_REF_VIDEO_DATA]")
            print(f"   start={start}, end={end}, required={required_frames}")
            print(f"   actual_start={actual_start}, total_frames={total_frames}")
            

            
            # Split into: [start:end_of_ref] + [0:start] repeated + [0:remaining]
            first_part_len = total_frames - actual_start  # From start to end of reference
            
            if required_frames <= first_part_len:
                # Simple case: all frames from one segment
                end_pos = actual_start + required_frames
                self.faces = self.all_faces[actual_start:end_pos]
                self.original_video_frames = self.all_original_video_frames[actual_start:end_pos]
                self.boxes = self.all_boxes[actual_start:end_pos]
                self.affine_matrices = self.all_affine_matrices[actual_start:end_pos]
            else:
                # Complex case: wrap around
                # Part 1: from actual_start to end
                faces_parts = [self.all_faces[actual_start:]]
                frames_parts = [self.all_original_video_frames[actual_start:]]
                boxes_parts = [self.all_boxes[actual_start:]]
                affines_parts = [self.all_affine_matrices[actual_start:]]
                
                remaining = required_frames - first_part_len
                
                # Part 2: complete cycles from 0
                full_cycles = remaining // total_frames
                for _ in range(full_cycles):
                    faces_parts.append(self.all_faces)
                    frames_parts.append(self.all_original_video_frames)
                    boxes_parts.extend(self.all_boxes)
                    affines_parts.extend(self.all_affine_matrices)
                
                # Part 3: partial cycle
                final_remaining = remaining % total_frames
                if final_remaining > 0:
                    faces_parts.append(self.all_faces[:final_remaining])
                    frames_parts.append(self.all_original_video_frames[:final_remaining])
                    boxes_parts.extend(self.all_boxes[:final_remaining])
                    affines_parts.extend(self.all_affine_matrices[:final_remaining])
                
                # Concatenate
                self.faces = torch.cat(faces_parts, dim=0)
                self.original_video_frames = np.concatenate(frames_parts, axis=0)
                self.boxes = boxes_parts
                self.affine_matrices = affines_parts

                            # At the end, verify alignment
            print(f"   Extracted {len(self.faces)} faces starting from frame {actual_start}")
            print(f"   Geometry: {len(self.boxes)} boxes, {len(self.affine_matrices)} affines")
            print(f"   First box from reference frame: {actual_start}")