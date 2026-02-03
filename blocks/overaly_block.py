from pathlib import Path
from postprocessing_block import PostProcessingBlock  # <-- rename to your file name if different

# Instantiate the class
pp = PostProcessingBlock()
i = 5
# Define paths
ref_video = "/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/data/ref_videos/ref_v2.mp4"
background = f"/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/data/backgrounds/video_bkg{i}.mp4"


# Output configuration
save_dir = "/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/data/results"
output_file = str(Path(save_dir) / f"ref_video_bkg{i}.mp4")

# Run pipeline
pp.execute(
    videos=[ref_video],           # video(s) to process
    speed_up_videos=[],           # leave empty if no speed-up
    output_file=output_file,      # intermediate merged output (for single video, same file)
    background_paths=[background],
    save_dir=save_dir
)

# for i in range(1, 5):
#     # Define paths
#     ref_video = "/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/data/ref_videos/ref_v2.mp4"
#     background = f"/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/data/backgrounds/video_bkg{i}.mp4"
    

#     # Output configuration
#     save_dir = "/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/data/results"
#     output_file = str(Path(save_dir) / f"ref_video_bkg{i}.mp4")

#     # Run pipeline
#     pp.execute(
#         videos=[ref_video],           # video(s) to process
#         speed_up_videos=[],           # leave empty if no speed-up
#         output_file=output_file,      # intermediate merged output (for single video, same file)
#         background_paths=[background],
#         save_dir=save_dir
#     )
