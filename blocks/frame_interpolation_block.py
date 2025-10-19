# import cv2
# import torch
# from torch.nn import functional as F
# from interpolation.train_log.RIFE_HDv3 import Model
# import warnings
# warnings.filterwarnings("ignore")

# class FrameIntrpolationBlock:
#     def __init__(self, chk_path='./train_log'):
#         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#         torch.set_grad_enabled(False)
#         if torch.cuda.is_available():
#             torch.backends.cudnn.enabled = True
#             torch.backends.cudnn.benchmark = True

#         self.model = Model()
#         self.model.load_model(chk_path, -1)
#         self.model.eval()
#         self.model.device()

#     def execute(self, first_frame, last_frame, fps, save_path):
#         img0 = (torch.tensor(first_frame.transpose(2, 0, 1)).to(self.device) / 255.).unsqueeze(0)
#         img1 = (torch.tensor(last_frame.transpose(2, 0, 1)).to(self.device) / 255.).unsqueeze(0)
#         n, c, h, w = img0.shape
#         ph = ((h - 1) // 32 + 1) * 32
#         pw = ((w - 1) // 32 + 1) * 32
#         padding = (0, pw - w, 0, ph - h)
#         img0 = F.pad(img0, padding)
#         img1 = F.pad(img1, padding)
#         img_list = [img0, img1]
#         for i in range(4):
#             tmp = []
#             for j in range(len(img_list) - 1):
#                 mid = self.model.inference(img_list[j], img_list[j + 1])
#                 tmp.append(img_list[j])
#                 tmp.append(mid)
#             tmp.append(img1)
            
#             img_list = tmp
#         codec = cv2.VideoWriter_fourcc(*"mp4v")
#         video = cv2.VideoWriter(save_path, codec, fps, (w, h))       
#         for i in range(1, len(img_list[:-1])):   
#             frame = (img_list[i][0] * 255).byte().cpu().numpy().transpose(1, 2, 0)[:h, :w]
#             video.write(frame) 
#         video.release() 



import cv2
import torch
from torch.nn import functional as F
import sys
import os

# Add parent directory to path to import interpolation module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from interpolation.train_log.RIFE_HDv3 import Model
import warnings
warnings.filterwarnings("ignore")

class FrameIntrpolationBlock:
    def __init__(self, chk_path='./train_log'):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_grad_enabled(False)
        if torch.cuda.is_available():
            torch.backends.cudnn.enabled = True
            torch.backends.cudnn.benchmark = True

        self.model = Model()
        self.model.load_model(chk_path, -1)
        self.model.eval()
        self.model.device()

    def execute(self, first_frame, last_frame, fps, save_path):
        img0 = (torch.tensor(first_frame.transpose(2, 0, 1)).to(self.device) / 255.).unsqueeze(0)
        img1 = (torch.tensor(last_frame.transpose(2, 0, 1)).to(self.device) / 255.).unsqueeze(0)
        n, c, h, w = img0.shape
        ph = ((h - 1) // 32 + 1) * 32
        pw = ((w - 1) // 32 + 1) * 32
        padding = (0, pw - w, 0, ph - h)
        img0 = F.pad(img0, padding)
        img1 = F.pad(img1, padding)
        img_list = [img0, img1]
        for i in range(4):
            tmp = []
            for j in range(len(img_list) - 1):
                mid = self.model.inference(img_list[j], img_list[j + 1])
                tmp.append(img_list[j])
                tmp.append(mid)
            tmp.append(img1)
            img_list = tmp
        codec = cv2.VideoWriter_fourcc(*"mp4v")
        video = cv2.VideoWriter(save_path, codec, fps, (w, h))       
        for i in range(1, len(img_list[:-1])):   
            frame = (img_list[i][0] * 255).byte().cpu().numpy().transpose(1, 2, 0)[:h, :w]
            video.write(frame) 
        video.release()


def extract_first_and_last_frames(video_path):
    """
    Extract the first and last frames from a video.
    
    Args:
        video_path: Path to the video file
        
    Returns:
        tuple: (first_frame, last_frame, fps) as numpy arrays and fps value
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    
    # Get FPS
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Get total frame count
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Read first frame
    ret, first_frame = cap.read()
    if not ret:
        raise ValueError("Could not read first frame")
    
    # Go to last frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 1)
    ret, last_frame = cap.read()
    if not ret:
        raise ValueError("Could not read last frame")
    
    cap.release()
    
    return first_frame, last_frame, fps


def concatenate_videos(video1_path, video2_path, output_path):
    """
    Concatenate two videos together.
    
    Args:
        video1_path: Path to the first video (reference video)
        video2_path: Path to the second video (interpolated transition)
        output_path: Path where the concatenated video will be saved
    """
    # Open both videos
    cap1 = cv2.VideoCapture(video1_path)
    cap2 = cv2.VideoCapture(video2_path)
    
    if not cap1.isOpened():
        raise ValueError(f"Could not open first video: {video1_path}")
    if not cap2.isOpened():
        raise ValueError(f"Could not open second video: {video2_path}")
    
    # Get properties from first video
    fps = cap1.get(cv2.CAP_PROP_FPS)
    width = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Write all frames from first video
    print("Writing frames from reference video...")
    frame_count = 0
    while True:
        ret, frame = cap1.read()
        if not ret:
            break
        out.write(frame)
        frame_count += 1
    
    print(f"Wrote {frame_count} frames from reference video")
    
    # Write all frames from second video
    print("Writing frames from interpolated video...")
    frame_count = 0
    while True:
        ret, frame = cap2.read()
        if not ret:
            break
        out.write(frame)
        frame_count += 1
    
    print(f"Wrote {frame_count} frames from interpolated video")
    
    # Release everything
    cap1.release()
    cap2.release()
    out.release()
    
    print(f"Concatenated video saved to: {output_path}")


def main():
    # Path to your video
    video_path = "/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/data/ref_videos/ref_video.mp4"
    
    # Output paths
    interpolated_path = "interpolated_transition.mp4"
    final_output_path = "seamless_loop_video.mp4"
    
    # Checkpoint path for the model (relative to project root)
    checkpoint_path = '../interpolation/train_log'
    
    print("=" * 60)
    print("STEP 1: Extracting first and last frames from video...")
    print("=" * 60)
    first_frame, last_frame, fps = extract_first_and_last_frames(video_path)
    
    print(f"Video FPS: {fps}")
    print(f"First frame shape: {first_frame.shape}")
    print(f"Last frame shape: {last_frame.shape}")
    
    print("\n" + "=" * 60)
    print("STEP 2: Initializing frame interpolation model...")
    print("=" * 60)
    interpolator = FrameIntrpolationBlock(chk_path=checkpoint_path)
    
    print("\n" + "=" * 60)
    print("STEP 3: Generating interpolated frames (last -> first)...")
    print("=" * 60)
    interpolator.execute(
        first_frame=last_frame,  # Start from last frame
        last_frame=first_frame,   # End at first frame
        fps=fps,
        save_path=interpolated_path
    )
    
    print(f"\nInterpolation complete! Video saved to: {interpolated_path}")
    
    print("\n" + "=" * 60)
    print("STEP 4: Concatenating reference video with interpolated frames...")
    print("=" * 60)
    concatenate_videos(video_path, interpolated_path, final_output_path)
    
    print("\n" + "=" * 60)
    print("✓ ALL DONE!")
    print("=" * 60)
    print(f"\nSeamless looping video created: {final_output_path}")
    print("This video will loop smoothly when played repeatedly!")


if __name__ == "__main__":
    main()