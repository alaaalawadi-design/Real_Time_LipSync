# overlay_only.py
from postprocessing_block import PostProcessingBlock
from pathlib import Path

# Initialize the post-processing class
pp = PostProcessingBlock()

# Paths
green_video = "/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/data/ref_videos/ref_v2.mp4"
background_paths = [
    "/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/data/backgrounds/video_bkg5.mp4"
]
save_dir = "/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/data"

# Run only the background overlay step
pp.overlay_background(green_video, background_paths, save_dir)

print(" Overlay complete! Check your results folder for the output video.")
