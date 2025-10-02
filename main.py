from pathlib import Path
from blocks.lipsync_block import LibSyncBlock
from blocks.preprocessing_block import PreProcessingBlock
from blocks.postprocessing_block import PostProcessingBlock
from blocks.frame_interpolation_block import FrameIntrpolationBlock
from projectmanager import ProjectManager
import time 
import torch 
from pathlib import Path

class App:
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
                                          self.project_manager.vae_cache_path,  # NEW: Pass VAE cache path
                                          self.project_manager.device, 
                                          self.project_manager.seed
                                          )
        self.postprocessing_block = PostProcessingBlock()
        self.first_silent_frame, self.last_silent_frame = self.preprocessing_block.get_first_last_frames(self.project_manager.silent_video_path)
        
        # Add to main.py or App.__init__:
        
        torch.backends.cudnn.benchmark = True  # Optimize for fixed input sizes
        torch.backends.cuda.matmul.allow_tf32 = True  # Use TensorFloat-32
        
    def cleanup(self):
        for dir in [self.project_manager.results_dir, self.project_manager.intermediate_videos_dir, self.project_manager.tmp_dir]:
            self.project_manager.clean_dir(dir)
        
    def run(self, 
            ):

        s_time = time.time()

        self.lipsync_block.execute(
            audio_path=self.project_manager.audio_path,
            video_out_path=self.project_manager.results_dir / "output.mp4",
            tmp_audio_path=self.project_manager.tmp_dir / "modified_audio.wav", 
            guidance_scale=self.project_manager.guidance_scale

        )
        e_time = time.time()
        print("lipsyncblock",e_time-s_time)

if __name__ == "__main__":
    
    base_dir=Path('.')
    models_dir = Path('../checkpoints/')    
    project_manager = ProjectManager(base_dir, models_dir)
    lipsync_app = App(project_manager)
    audio_path = "/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/first_700ms.wav"
    save_path = "./data/results/"
    backgrounds = ['night']
    project_manager.set_audio_path(audio_path)
    project_manager.set_save_path(save_path)
    project_manager.set_background_paths(backgrounds)
    # time_rec = []
    # for i in range(5):
    s_time = time.time()
    lipsync_app.run()    
    e_time = time.time()
    t = e_time-s_time
    print(t)
        # time_rec.append(t)

    # print (time_rec)
        








