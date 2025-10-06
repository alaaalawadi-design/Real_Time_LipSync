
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

from diffusers.schedulers import (

    DPMSolverMultistepScheduler 

)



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

        scheduler: DPMSolverMultistepScheduler , 

        image_processor ,   # Pre-computed reference video data cache

        vae_cache_path: str = None,  #  Path for VAE cache

    
    

    ):
        
        self.is_first_chunk_of_audio = True
        self.current_audio_segment = None  # NEW: Store current audio segment
        self.fps = 25  # NEW: Store fps for audio calculations



        super().__init__()


        self.restoration_batch_size = 16
        self.use_parallel_restoration = True
        self.enable_memory_optimization = True
        
        # Enable GPU optimizations
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    



        if hasattr(scheduler.config, "steps_offset") and scheduler.config.steps_offset != 1:

            deprecation_message = (

                f"The configuration file of this scheduler: {scheduler} is outdated. `steps_offset`"

                f" should be set to 1 instead of {scheduler.config.steps_offset}. Please make sure "

                "to update the config accordingly as leaving `steps_offset` might led to incorrect results"

                " in future versions. If you have downloaded this checkpoint from the Hugging Face Hub,"

                " it would be very nice if you could open a Pull request for the `scheduler/scheduler_config.json`"

                " file"

            )



            deprecate("steps_offset!=1", "1.0.0", deprecation_message, standard_warn=False)

            new_config = dict(scheduler.config)

            new_config["steps_offset"] = 1

            scheduler._internal_dict = FrozenDict(new_config)



        if hasattr(scheduler.config, "clip_sample") and scheduler.config.clip_sample is True:

            deprecation_message = (

                f"The configuration file of this scheduler: {scheduler} has not set the configuration `clip_sample`."

                " `clip_sample` should be set to False in the configuration file. Please make sure to update the"

                " config accordingly as not setting `clip_sample` in the config might lead to incorrect results in"

                " future versions. If you have downloaded this checkpoint from the Hugging Face Hub, it would be very"

                " nice if you could open a Pull request for the `scheduler/scheduler_config.json` file"

            )



            deprecate("clip_sample not set", "1.0.0", deprecation_message, standard_warn=False)

            new_config = dict(scheduler.config)

            new_config["clip_sample"] = False

            scheduler._internal_dict = FrozenDict(new_config)



        is_unet_version_less_0_9_0 = hasattr(unet.config, "_diffusers_version") and version.parse(

            version.parse(unet.config._diffusers_version).base_version

        ) < version.parse("0.9.0.dev0")

        is_unet_sample_size_less_64 = hasattr(unet.config, "sample_size") and unet.config.sample_size < 64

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

            deprecate("sample_size<64", "1.0.0", deprecation_message, standard_warn=False)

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



        # NEW: VAE cache path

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

        latents = latents / self.vae.config.scaling_factor + self.vae.config.shift_factor

        latents = rearrange(latents, "b c f h w -> (b f) c h w")

        decoded_latents = self.vae.decode(latents).sample

        return decoded_latents





    def prepare_extra_step_kwargs(self, generator, eta):

        # prepare extra kwargs for the scheduler step, since not all schedulers have the same signature

        # eta (Î·) is only used with the DDIMScheduler, it will be ignored for other schedulers.

        # eta corresponds to Î· in DDIM paper: https://arxiv.org/abs/2010.02502

        # and should be between [0, 1]



        accepts_eta = "eta" in set(inspect.signature(self.scheduler.step).parameters.keys())

        extra_step_kwargs = {}

        if accepts_eta:

            extra_step_kwargs["eta"] = eta



        # check if the scheduler accepts generator



        accepts_generator = "generator" in set(inspect.signature(self.scheduler.step).parameters.keys())

     

        if accepts_generator:

            extra_step_kwargs["generator"] = generator

        return extra_step_kwargs


        


    def check_inputs(self, height, width, callback_steps):

        assert height == width, "Height and width must be equal"



        if height % 8 != 0 or width % 8 != 0:

            raise ValueError(f"`height` and `width` have to be divisible by 8 but are {height} and {width}.")



        if (callback_steps is None) or (

            callback_steps is not None and (not isinstance(callback_steps, int) or callback_steps <= 0)

        ):

            raise ValueError(

                f"`callback_steps` has to be a positive integer but is {callback_steps} of type"

                f" {type(callback_steps)}."

            )







    def prepare_latents(self, batch_size, num_frames, num_channels_latents, height, width, dtype, device, generator):

        shape = (

            batch_size,

            num_channels_latents,

            1,

            height // self.vae_scale_factor,

            width // self.vae_scale_factor,

        )

        rand_device = "cpu" if device.type == "mps" else device

        latents = torch.randn(shape, generator=generator, device=rand_device, dtype=dtype).to(device)

        latents = latents.repeat(1, 1, num_frames, 1, 1)



        # scale the initial noise by the standard deviation required by the scheduler

        latents = latents * self.scheduler.init_noise_sigma

        return latents



    

    

    def prepare_mask_latents(

        self, mask, masked_image, height, width, dtype, device, generator, do_classifier_free_guidance

    ):

        # resize the mask to latents shape as we concatenate the mask to the latents

        # we do that before converting to dtype to avoid breaking in case we're using cpu_offload

        # and half precision

        mask = torch.nn.functional.interpolate(

            mask, size=(height // self.vae_scale_factor, width // self.vae_scale_factor)

        )

        masked_image = masked_image.to(device=device, dtype=dtype)



        # encode the mask image into latents space so we can concatenate it to the latents

        masked_image_latents = self.vae.encode(masked_image).latent_dist.sample(generator=generator)

        masked_image_latents = (masked_image_latents - self.vae.config.shift_factor) * self.vae.config.scaling_factor



        # aligning device to prevent device errors when concating it with the latent model input

        masked_image_latents = masked_image_latents.to(device=device, dtype=dtype)

        mask = mask.to(device=device, dtype=dtype)



        # assume batch size = 1

        mask = rearrange(mask, "f c h w -> 1 c f h w")

        masked_image_latents = rearrange(masked_image_latents, "f c h w -> 1 c f h w")



        mask = torch.cat([mask] * 2) if do_classifier_free_guidance else mask

        masked_image_latents = (

            torch.cat([masked_image_latents] * 2) if do_classifier_free_guidance else masked_image_latents

        )

        return mask, masked_image_latents

    





    def prepare_image_latents(self, images, device, dtype, generator, do_classifier_free_guidance):

        images = images.to(device=device, dtype=dtype)

        image_latents = self.vae.encode(images).latent_dist.sample(generator=generator)

        image_latents = (image_latents - self.vae.config.shift_factor) * self.vae.config.scaling_factor

        image_latents = rearrange(image_latents, "f c h w -> 1 c f h w")

        image_latents = torch.cat([image_latents] * 2) if do_classifier_free_guidance else image_latents



        return image_latents

    



    def set_progress_bar_config(self, **kwargs):

        if not hasattr(self, "_progress_bar_config"):

            self._progress_bar_config = {}

        self._progress_bar_config.update(kwargs)





    @staticmethod

    def paste_surrounding_pixels_back(decoded_latents, pixel_values, masks, device, weight_dtype):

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

            

    def restore_video(self, faces: torch.Tensor, video_frames: np.ndarray, boxes: list, affine_matrices: list):
        video_frames = video_frames[: len(faces)]

        out_frames = []

        # for index, face in enumerate(tqdm.tqdm(faces)):
        for index, face in enumerate(faces):
            x1, y1, x2, y2 = boxes[index]
            height = int(y2 - y1)
            width = int(x2 - x1)

            # Resize generated face to match region
            face = torchvision.transforms.functional.resize(
                face, size=(height, width),
                interpolation=transforms.InterpolationMode.BICUBIC, antialias=True
            )
            face = face.to(dtype=self.image_processor.restorer.dtype, device=self.image_processor.restorer.device)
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
                affine_matrix = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
            # Convert back to tensor with correct shape [1, 2, 3] for Kornia
            affine_matrix = torch.from_numpy(affine_matrix).unsqueeze(0).to(
                dtype=self.image_processor.restorer.dtype, 
                device=self.image_processor.restorer.device
            )
            # Blend generated face back into original frame
            out_frame = self.image_processor.restorer.restore_img(video_frames[index], face, affine_matrix)
            # Convert to numpy uint8 for drawing
            if isinstance(out_frame, torch.Tensor):
                out_frame = out_frame.detach().cpu().numpy()
                if out_frame.ndim == 3 and out_frame.shape[0] in [1, 3]:
                    out_frame = np.transpose(out_frame, (1, 2, 0))
                out_frame = (out_frame * 255).clip(0, 255).astype(np.uint8)
            out_frames.append(out_frame)

        return np.stack(out_frames, axis=0)


    # VAE preprocessing and caching functions

    def compute_and_cache_vae_data(self, height, width, weight_dtype, device, generator, do_classifier_free_guidance):

        """Compute VAE preprocessing for all reference frames and cache the results."""

        print(" Computing VAE preprocessing for all reference frames (first run)...")

        

        all_pixel_values = []

        all_mask_latents = []

        all_masked_image_latents = []

        all_image_latents = []

        all_masks = []

        

        total_frames = len(self.all_faces)

        

        # Process all frames at once

        for i in tqdm.tqdm(range(0, total_frames, 16), desc="Computing VAE data for all frames..."):

            end_idx = min(i + 16, total_frames)

            batch_faces = self.all_faces[i:end_idx]


        
            # Face parsing and mask generation

            pixel_values, masked_pixel_values, masks = self.image_processor.prepare_masks_and_masked_images(

                batch_faces, affine_transform=False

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

        vae_cache_data = {

            'pixel_values': torch.cat(all_pixel_values, dim=0),

            'mask_latents': torch.cat(all_mask_latents, dim=2),  # Concatenate along frame dimension

            'masked_image_latents': torch.cat(all_masked_image_latents, dim=2),

            'image_latents': torch.cat(all_image_latents, dim=2),

            'masks': torch.cat(all_masks, dim=0),
                    # ENHANCEMENT: Store geometry data in cache too
            # 'boxes': self.all_boxes,
            'boxes': self.all_boxes.copy(),  

            # 'affine_matrices': self.all_affine_matrices,
            'affine_matrices': [m.copy() if isinstance(m, np.ndarray) else m for m in self.all_affine_matrices],

            'num_ref_frames': total_frames  # Store this for validatio

        }


        # Save to cache file

        with open(self.vae_cache_path, 'wb') as f:

            pickle.dump(vae_cache_data, f)

        return vae_cache_data

    

    def load_vae_cache(self):

        """Load cached VAE preprocessing results."""

        if os.path.exists(self.vae_cache_path):


            with open(self.vae_cache_path, 'rb') as f:

                cache_data= pickle.load(f)
            # If geometry data is in cache, use it
            if 'boxes' in cache_data:
                self.all_boxes = cache_data['boxes']
                self.all_affine_matrices = cache_data['affine_matrices']
            return cache_data
        return None
    



    def get_vae_data_for_frames(self, start_idx, end_idx, num_frames, device):
        """Extract VAE + geometry data for specific frame range from cache."""
        
        total_cached_frames = self.vae_cache_data['pixel_values'].shape[0]
        
        # Calculate actual frame indices with proper wraparound
        frame_indices = [(start_idx + i) % total_cached_frames for i in range(end_idx - start_idx)]
        
        # Extract VAE tensors using calculated indices
        pixel_values_list = []
        masks_list = []
        
        for idx in frame_indices:
            pixel_values_list.append(self.vae_cache_data['pixel_values'][idx:idx+1])
            masks_list.append(self.vae_cache_data['masks'][idx:idx+1])
        
        pixel_values = torch.cat(pixel_values_list, dim=0)
        masks = torch.cat(masks_list, dim=0)
        
        # Handle latent tensors similarly
        mask_latents_list = []
        masked_image_latents_list = []
        image_latents_list = []
        
        for idx in frame_indices:
            mask_latents_list.append(self.vae_cache_data['mask_latents'][:, :, idx:idx+1])
            masked_image_latents_list.append(self.vae_cache_data['masked_image_latents'][:, :, idx:idx+1])
            image_latents_list.append(self.vae_cache_data['image_latents'][:, :, idx:idx+1])
        
        mask_latents = torch.cat(mask_latents_list, dim=2)
        masked_image_latents = torch.cat(masked_image_latents_list, dim=2)
        image_latents = torch.cat(image_latents_list, dim=2)
        
        # Extract geometry data using the same indices
        boxes_list = []
        affine_list = []
        
        for idx in frame_indices:
            # Use the cached geometry data directly
            if 'boxes' in self.vae_cache_data:
                boxes_list.append(self.vae_cache_data['boxes'][idx])
                affine_list.append(self.vae_cache_data['affine_matrices'][idx])
        
        # Convert to numpy arrays
        # boxes = np.array(boxes_list)
        # affine_matrices = np.array(affine_list)
        # Convert to numpy arrays safely (handles CUDA tensors)
        boxes = np.array([
            b.detach().cpu().numpy() if isinstance(b, torch.Tensor) else b
            for b in boxes_list
        ])
        affine_matrices = np.array([
            m.detach().cpu().numpy() if isinstance(m, torch.Tensor) else m
            for m in affine_list
        ])
        # Padding logic remains the same
        current_num_frames = pixel_values.shape[0]
        if current_num_frames < num_frames:
            # ... padding  ...
            padding_needed = num_frames - current_num_frames
            # Pad tensors
            last_pixel_values = pixel_values[-1:]
            last_mask = masks[-1:]
            pixel_values = torch.cat([pixel_values, last_pixel_values.repeat(padding_needed, 1, 1, 1)], dim=0)
            masks = torch.cat([masks, last_mask.repeat(padding_needed, 1, 1, 1)], dim=0)
            
            last_mask_latents = mask_latents[:, :, -1:, :, :]
            last_masked_image_latents = masked_image_latents[:, :, -1:, :, :]
            last_image_latents = image_latents[:, :, -1:, :, :]
            
            mask_latents = torch.cat([mask_latents, last_mask_latents.repeat(1, 1, padding_needed, 1, 1)], dim=2)
            masked_image_latents = torch.cat([masked_image_latents, last_masked_image_latents.repeat(1, 1, padding_needed, 1, 1)], dim=2)
            image_latents = torch.cat([image_latents, last_image_latents.repeat(1, 1, padding_needed, 1, 1)], dim=2)
            
            # Pad numpy arrays
            if boxes.size > 0:
                last_box = boxes[-1:] 
                boxes = np.concatenate([boxes, np.repeat(last_box, padding_needed, axis=0)], axis=0)
            else:
                boxes = np.zeros((num_frames, 4))  # Assume boxes are 4-element arrays
                
            if affine_matrices.size > 0:
                last_affine = affine_matrices[-1:]
                affine_matrices = np.concatenate([affine_matrices, np.repeat(last_affine, padding_needed, axis=0)], axis=0)
            else:
                affine_matrices = np.zeros((num_frames, 6))  # Assume affine matrices are 6-element arrays
        
        
        # Move tensors to device
        pixel_values = pixel_values.to(device)
        mask_latents = mask_latents.to(device)
        masked_image_latents = masked_image_latents.to(device)
        image_latents = image_latents.to(device)
        masks = masks.to(device)
        
        return pixel_values, mask_latents, masked_image_latents, image_latents, masks, boxes, affine_matrices




    def reset_for_warmup(self):
        """Reset state after warmup - full reset including frame pointer."""
        for attr in ['faces', 'original_video_frames', 'boxes', 'affine_matrices']:
            if hasattr(self, attr):
                delattr(self, attr)
        self.frame_pointer = 0





    # MODIFICATION 3: Update reset method
    # ==============================================================================
    def reset_for_new_audio(self, audio_segment=None):
        """Reset state for a new audio inference."""
        self.is_first_chunk_of_audio = True
        self.original_audio_segment = audio_segment  # ✅ Store ORIGINAL (no padding)
        self.current_audio_segment = None  # Will store padded version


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

    ):

        self.unet.eval()
        check_ffmpeg_installed()

        self.unet.enable_gradient_checkpointing()  # save VRAM
        if hasattr(self.unet, "to"):
            self.unet = self.unet.to(memory_format=torch.channels_last)
        self.unet.half()

        # 0) Params & prep
        batch_size = 1
        device = self._execution_device
        height = height or self.unet.config.sample_size * self.vae_scale_factor
        width = width or self.unet.config.sample_size * self.vae_scale_factor

        self.set_progress_bar_config(desc=f"Sample frames: {num_frames}")

        # 1) Audio

    #  Store fps and ORIGINAL audio
        self.fps = video_fps
        self.reset_for_new_audio(audio)  # Stores original audio without padding


        self.add_silent_to_audio(audio, audio_sample_rate, tmp_audio_path)
        
        audio_samples = read_audio(str(tmp_audio_path), audio_sample_rate)
    # FIX 2: Store the audio WITH silence for proper slicing
    # ✅ Store PADDED audio for reference (we'll use original for slicing)
        self.current_audio_segment = AudioSegment.from_wav(tmp_audio_path)

        # 2) Checks
        self.check_inputs(height, width, callback_steps)
        do_cfg = guidance_scale > 1.0

        # 3) Scheduler
        
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps
        extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)
        self.video_fps = video_fps

        # 4) Audio features → chunks
        # Whisper processes PADDED audio

        if self.unet.add_audio_layer:
            whisper_feature = self.audio_encoder.audio2feat(audio_samples)
            whisper_chunks = self.audio_encoder.feature2chunks(feature_array=whisper_feature, fps=video_fps)
            total_frames = len(whisper_chunks)
        else:
            whisper_chunks = None
            total_frames = num_frames

        # 5) Latents for the whole stream (we’ll slice per chunk)
        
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
        initial_frame_pointer = self.frame_pointer

        # Ref video bounds (used by cache)
        
        self.set_ref_video_data(start=self.frame_pointer, end=total_frames + self.frame_pointer)
        
        self.set_pointer(self.frame_pointer + total_frames - 5)

        # 6) VAE cache (global, but we’ll request per-chunk views)
       
        if self.vae_cache_data is None:
            self.vae_cache_data = self.load_vae_cache()
            if self.vae_cache_data is None:
                self.vae_cache_data = self.compute_and_cache_vae_data(
                    height, width, weight_dtype, device, generator, do_cfg
                )

        # Preprocessing audio phase 
        
        print(" Preprocessing audio embeddings...")

        num_inferences = math.ceil(total_frames / num_frames)
        all_audio_embeds = []
        #  audio pre-compute 



        for i in range(num_inferences):
            start_idx = i * num_frames
            end_idx = min(start_idx + num_frames, total_frames)
            cur_len = end_idx - start_idx

            if self.unet.add_audio_layer and whisper_chunks:
                chunk_feats = whisper_chunks[start_idx:end_idx]
                
                if cur_len < num_frames:
                    # pad last frame to maintain fixed window T=num_frames
                    last_feat = chunk_feats[-1]
                    chunk_feats.extend([last_feat] * (num_frames - cur_len))
                audio_embeds = torch.stack(chunk_feats[:num_frames]).to(device, dtype=weight_dtype)
               
                if do_cfg:
                    
                    null_audio_embeds = torch.zeros_like(audio_embeds)
                    audio_embeds = torch.cat([null_audio_embeds, audio_embeds], dim=0)
            else:
                audio_embeds = None
            all_audio_embeds.append(audio_embeds)
            

        # NEW: Setup streaming output directory
      
        self.is_first_chunk_of_audio = True
        print("✨ Starting streaming inference (rolling buffer mode)...")
        batch_index = 0  # Track batch number

        # NEW: Storage for streaming output
        # streaming_frame_batches = []  # List to accumulate frame batches
        current_frame_batch = None

        all_boxes = []
        all_affine_matrices = []
        
        # batch_counter = 0
        
        num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
        
        # === MODIFIED: Process and stream each chunk immediately ===
        # for i in tqdm.tqdm(range(num_inferences), desc="Streaming diffusion + restoration..."):
        
        # ref_start_frame = self.frame_pointer  # Store the starting frame
        
        for i in range(num_inferences):

            start_idx = i * num_frames
            end_idx = min(start_idx + num_frames, total_frames)
            cur_len = end_idx - start_idx
            
            # Get VAE data for this chunk
            pixel_values, mask_latents, masked_image_latents, image_latents, masks, boxes, affine_matrices = \
                self.get_vae_data_for_frames(
                    # start_idx, end_idx, 
                
            initial_frame_pointer + start_idx,
            initial_frame_pointer + end_idx,
                num_frames, device)
            
            # Store geometry data
            all_boxes.append(boxes[:cur_len])
            all_affine_matrices.append(affine_matrices[:cur_len])
            
            # Per-chunk latents
            latents = all_latents[:, :, start_idx:end_idx]
            
            # Pad if needed
            if cur_len < num_frames:
                padding_needed = num_frames - cur_len
                last_latent = latents[:, :, -1:, :, :]
                padding_latents = last_latent.repeat(1, 1, padding_needed, 1, 1)
                latents = torch.cat([latents, padding_latents], dim=2)
            
            audio_embeds = all_audio_embeds[i]
            
            # === Denoising loop for this chunk ===
            # with self.progress_bar(total=num_inference_steps) as progress_bar, \
            #     torch.autocast("cuda", dtype=torch.float16):
          
            for j, t in enumerate(timesteps):
                latent_in = torch.cat([latents] * 2, dim=0) if do_cfg else latents
                latent_in = self.scheduler.scale_model_input(latent_in, t)
                latent_in = torch.cat([latent_in, mask_latents, masked_image_latents, image_latents], dim=1)
                
                noise_pred = self.unet(latent_in, t, encoder_hidden_states=audio_embeds).sample
                
                if do_cfg:
                    half = noise_pred.shape[0] // 2
                    noise_uncond, noise_text = noise_pred[:half], noise_pred[half:]
                    noise_pred = noise_uncond + guidance_scale * (noise_text - noise_uncond)
                
                latents = self.scheduler.step(noise_pred, t, latents, **extra_step_kwargs).prev_sample
                
                if j == len(timesteps) - 1 or ((j + 1) > num_warmup_steps and (j + 1) % self.scheduler.order == 0):
                    # progress_bar.update()
                    if callback is not None and j % callback_steps == 0:
                        callback(j, t, latents)
        
            # === NEW: Immediate decode & restore for this batch ===
            decoded = self.decode_latents(latents)
            decoded = self.paste_surrounding_pixels_back(decoded, pixel_values, 1 - masks, device, weight_dtype)
            
            # Trim padding

            if cur_len < num_frames:
                decoded = decoded[:cur_len]
            
            # === NEW: Restore this batch immediately ===
            chunk_original_frames = self.original_video_frames[start_idx:end_idx]
            restored_frames = self.restore_video(
                decoded,
                chunk_original_frames,
                boxes[:cur_len],
                affine_matrices[:cur_len]
            )


            # NEW: Skip first 5 frames only for the first chunk
            
            if self.is_first_chunk_of_audio:
                skip_count = 5
                if len(restored_frames) > skip_count:
                    restored_frames = restored_frames[skip_count:]
                else:
                    # If chunk has 5 or fewer frames, skip entire chunk (edge case)
                    self.is_first_chunk_of_audio = False
                    batch_index += 1
                    continue
                self.is_first_chunk_of_audio = False  # Only skip once per audio
            #  Calculate corresponding audio slice
            audio_slice = self.calculate_audio_for_batch(batch_index, len(restored_frames))
                        
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            yield ( restored_frames , audio_slice ) 
            
            batch_index += 1


        # At the end of __call__, BEFORE updating frame_pointer:
        print(f"  [FRAME POINTER DEBUG] total_frames processed: {total_frames}")
        print(f"  [FRAME POINTER DEBUG] Reference video length: {len(self.all_faces)}")
        print(f"  [FRAME POINTER DEBUG] After update: {self.frame_pointer}")

        # self.frame_pointer = (self.frame_pointer + total_frames) % len(self.all_faces)



                    
        # current_frame_batch = restored_frames
        # print(f"✅ Batch {i}: Generated frames {start_idx}-{end_idx-1} (rolling buffer updated)")
        #     Optional: Clear CUDA cache after each batch to prevent OOM
        # return current_frame_batch
        # Return only the last batch and frame info
        # return current_frame_batch[5] if len(current_frame_batch) > 5 else current_frame_batch[0], \
        #     current_frame_batch[-1], \
        #     current_frame_batch  # 







    def calculate_audio_for_batch(self, batch_index, num_frames, skipped_frames=5):
        """
        Calculate audio slice accounting for continuous frame position.
        """
        if self.original_audio_segment is None:
            return None
        
        ms_per_frame = 1000 / self.fps
        SILENT_PADDING_MS = 186.67
        
        # ✅ FIX: Use ABSOLUTE frame position, not batch-relative
        # First segment skips 5 frames, subsequent segments don't
        if batch_index == 0:
            absolute_start_frame = skipped_frames
            absolute_end_frame = skipped_frames + num_frames
        else:
            # Calculate total frames processed BEFORE this batch
            frames_before = 11 + (batch_index - 1) * 16  # 11 from first batch, then 16 per batch
            absolute_start_frame = skipped_frames + frames_before
            absolute_end_frame = skipped_frames + frames_before + num_frames
        
        # Convert to generation time (with padding)
        generation_start_ms = absolute_start_frame * ms_per_frame
        generation_end_ms = absolute_end_frame * ms_per_frame
        
        # Convert to original audio time (remove padding offset)
        start_ms = max(0, int(generation_start_ms - SILENT_PADDING_MS))
        end_ms = max(0, int(generation_end_ms - SILENT_PADDING_MS))
        
        # Clamp to original audio length
        total_audio_ms = len(self.original_audio_segment)
        end_ms = min(end_ms, total_audio_ms)
        
        if start_ms >= end_ms:
            expected_duration_ms = num_frames * int(ms_per_frame)
            print(f"  [WARNING] Batch {batch_index}: Audio exhausted, returning {expected_duration_ms}ms silence")
            return AudioSegment.silent(duration=expected_duration_ms, frame_rate=24000)
        
        return self.original_audio_segment[start_ms:end_ms]
    # Add method to get total frames processed

    def get_last_frame_pointer(self):
        """Get the frame pointer after processing."""
        return self.frame_pointer



    def prepare_ref_video(self, video_path, saved_video_data_path):

        if not os.path.exists(saved_video_data_path):

            self.all_faces, self.all_original_video_frames, self.all_boxes, self.all_affine_matrices = self.affine_transform_video(video_path)

            with open(saved_video_data_path, "wb") as f:

                pickle.dump([self.all_faces, self.all_original_video_frames, self.all_boxes, self.all_affine_matrices], f)    

        else:

            with open(saved_video_data_path, "rb") as f:

                out_video_with_scielnt = pickle.load(f)

            self.all_faces, self.all_original_video_frames, self.all_boxes, self.all_affine_matrices = out_video_with_scielnt
        print(f"📹 Reference video has {len(self.all_faces)} frames")
        print(f"   At 25fps, this is {len(self.all_faces) / 25:.2f} seconds of reference material")



    def add_silent_to_audio(self, audio, audio_sample_rate, tmp_audio_path):

        # audio = AudioSegment.from_file(audio_path, format="wav")



        number_of_samples = 4480


        duration_of_silence = (1000 * number_of_samples) / audio_sample_rate  

        silent_segment = AudioSegment.silent(duration=duration_of_silence, frame_rate=audio_sample_rate)

        new_audio = silent_segment + audio

        new_audio.export(tmp_audio_path, format="wav")

        

    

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
                self.original_video_frames = self.all_original_video_frames[start:actual_end]
                self.boxes = self.all_boxes[start:actual_end]
                self.affine_matrices = self.all_affine_matrices[start:actual_end]
            else:
                # Wraparound case
                self.faces = torch.cat((self.all_faces[start:], self.all_faces[:actual_end]), dim=0)
                self.original_video_frames = np.concatenate((self.all_original_video_frames[start:], self.all_original_video_frames[:actual_end]), axis=0)
                self.boxes = self.all_boxes[start:] + self.all_boxes[:actual_end]
                self.affine_matrices = self.all_affine_matrices[start:] + self.all_affine_matrices[:actual_end]
        else:
            # Need more frames than available - proper looping
            full_cycles = required_frames // total_frames
            remaining_frames = required_frames % total_frames
            
            # Properly cycle all data
            self.faces = torch.cat([self.all_faces] * full_cycles + [self.all_faces[:remaining_frames]], dim=0)
            self.original_video_frames = np.concatenate([self.all_original_video_frames] * full_cycles + [self.all_original_video_frames[:remaining_frames]], axis=0)
            
            # Properly cycle geometry data
            self.boxes = []
            self.affine_matrices = []
            for _ in range(full_cycles):
                self.boxes.extend(self.all_boxes)
                self.affine_matrices.extend(self.all_affine_matrices)
            self.boxes.extend(self.all_boxes[:remaining_frames])
            self.affine_matrices.extend(self.all_affine_matrices[:remaining_frames])
        
