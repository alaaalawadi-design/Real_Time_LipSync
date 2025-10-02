import os
import subprocess
from pathlib import Path

# Import the PostProcessingBlock class
# Assuming the file is in blocks/postprocessing_block.py
import sys
sys.path.append('blocks')
from postprocessing_block import PostProcessingBlock

# Configuration
green_video_path = "/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/data/ref_videos/cy_hire_ref_video.mp4"
background_paths = [
    "/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/data/backgrounds/morning.mp4",
]
save_dir = os.getcwd()  # Current directory

# Resized video path
resized_video_path = os.path.join(os.path.dirname(green_video_path), "cy_hire_ref_video_1920x1080.mp4")

# Validate inputs
if not os.path.isfile(green_video_path):
    raise FileNotFoundError(f"Video not found: {green_video_path}")

for bg_path in background_paths:
    if not os.path.exists(bg_path):
        raise FileNotFoundError(f"Background not found: {bg_path}")

# Create instance and run overlay
processor = PostProcessingBlock()
print(f"Processing video: {green_video_path}")
print(f"Backgrounds: {background_paths}")
print(f"Output directory: {save_dir}")

processor.overlay_background(green_video_path, background_paths, save_dir)

print("\n✅ Processing complete!")

print(f"Output videos saved in: {save_dir}") 