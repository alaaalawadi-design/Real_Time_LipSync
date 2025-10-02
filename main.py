from pathlib import Path
from blocks.lipsync_block import LibSyncBlock
from blocks.preprocessing_block import PreProcessingBlock
from projectmanager import ProjectManager
import time 
import torch 
from pathlib import Path

class StreamingLipsyncApp:
    def __init__(self, 
                project_manager,
                ):
        self.is_first_video = True
        self.fps = 25
        self.project_manager = project_manager

        self.preprocessing_block = PreProcessingBlock() 

        self.lipsync_block = LibSyncBlock(self.project_manager.base_dir,
                                          self.project_manager.unet_config_path,
                                          self.project_manager.inference_ckpt_path,
                                          self.project_manager.whisper_small_model_path,
                                          self.project_manager.whisper_tiny_model_path,
                                          self.project_manager.detector_path,
                                          self.project_manager.ref_video_path, 
                                          self.project_manager.saved_ref_video_data_path,
                                          self.project_manager.vae_cache_path,  
                                          self.project_manager.device, 
                                          self.project_manager.seed)

        
        torch.backends.cudnn.benchmark = True  # Optimize for fixed input sizes
        torch.backends.cuda.matmul.allow_tf32 = True  # Use TensorFloat-32
        

    def run(self, streaming_mode=True):

        # Execute with streaming enabled
        latest_frames = self.lipsync_block.execute(
            audio_path=self.project_manager.audio_path,
            video_out_path=self.project_manager.results_dir / "output.mp4",
            tmp_audio_path=self.project_manager.tmp_dir / "modified_audio.wav", 
            guidance_scale=self.project_manager.guidance_scale,
            streaming_mode=streaming_mode,  # NEW
        )

        print(f"Latest batch contains {len(latest_frames)} frames")
    
        return latest_frames  # NEW: Return batches if needed


if __name__ == "__main__":
    
    base_dir=Path('.')
    models_dir = Path('../checkpoints/')    
    project_manager = ProjectManager(base_dir, models_dir)
    # here initalize all models once 
    
    stream_lipsync_app= StreamingLipsyncApp(project_manager) 
    audio_path = "/home/administrator/disk2/alaa/RT_LaSync/test_data/audios/021.wav"
    project_manager.set_audio_path(audio_path)
    # the fun you call 
    streaming_batch = stream_lipsync_app.run() 
    # print(streaming_batch)









