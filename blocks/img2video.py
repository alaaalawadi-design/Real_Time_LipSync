#!/usr/bin/env python3
"""
Image to Video Converter
Creates a video from a single image with specified duration and FPS
"""

import cv2
import numpy as np
import os


def image_to_video(image_path: str, output_video_path: str, fps: int = 25, duration_sec: int = 24):


    """
    Convert a single image to a video
    
    Args:
        image_path: Path to input image
        output_video_path: Path to save output video
        fps: Frames per second (default: 25)
        duration_sec: Video duration in seconds (default: 24)
    
    Returns:
        bool: True if successful, False otherwise
    """
    
    # Validate input
    if not os.path.exists(image_path):
        print(f"Error: Image not found: {image_path}")
        return False
    
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image: {image_path}")
        return False
    
    height, width = img.shape[:2]
    
    # Calculate total frames
    total_frames = fps * duration_sec
    
    # Create output directory if needed
    os.makedirs(os.path.dirname(output_video_path) or '.', exist_ok=True)
    
    # Define codec and create VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # MP4 codec
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        print(f"Error: Could not create video writer")
        return False
    
    print(f"Creating video...")
    print(f"  Input:    {image_path}")
    print(f"  Output:   {output_video_path}")
    print(f"  Size:     {width}x{height}")
    print(f"  FPS:      {fps}")
    print(f"  Duration: {duration_sec} seconds")
    print(f"  Frames:   {total_frames}")
    print()
    
    # Write frames
    for i in range(total_frames):
        out.write(img)
        
        # Progress
        if (i + 1) % fps == 0 or i == total_frames - 1:
            progress = (i + 1) / total_frames * 100

if __name__ == "__main__":
    img_path = f"/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/data/bkg_imgs/bkg5.png"
    output_path = f"/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/data/backgrounds/video_bkg5.mp4"

    image_to_video(img_path, output_path)
    # for i in range(1, 5):
    #     img_path = f"/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/data/bkg_imgs/bkg{i}.png"
    #     output_path = f"/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/data/backgrounds/video_bkg{i}.mp4"

        # image_to_video(img_path, output_path)
    