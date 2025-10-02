#!/usr/bin/env python3
"""
background_apply.py

Standalone tool to key out green from a lipsynced video and overlay on backgrounds.
- Supports background videos OR still images (images get looped to match duration).
- Lets you tweak chroma key color / similarity / blend.
- Lets you choose which audio to keep (foreground, background, or none).

Usage:
  python background_apply.py \
    --green_video /path/to/output.mp4 \
    --backgrounds /path/to/bg1.mp4 /path/to/bg2.jpg \
    --out_dir /path/to/results \
    --width 1920 --height 1080 \
    --key_color 0x00FF00 --similarity 0.36 --blend 0.0 \
    --audio bg
"""

import argparse
import os
import shlex
import subprocess
from pathlib import Path

def run_cmd(cmd_list):
    subprocess.run(cmd_list, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def which(bin_name):
    from shutil import which as _which
    return _which(bin_name) is not None

def is_image(p: str) -> bool:
    ext = os.path.splitext(p.lower())[1]
    return ext in [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"]

def probe_duration(path: str) -> float:
    try:
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            text=True, capture_output=True, check=True
        )
        s = (res.stdout or "").strip()
        return float(s) if s else 0.0
    except Exception:
        return 0.0

def make_alpha_foreground(green_video: str, tmp_dir: str, w: int, h: int,
                          key_color: str, similarity: float, blend: float) -> str:
    """
    Create an intermediate MOV with alpha (qtrle/argb) by chroma-keying the green screen.
    """
    out = os.path.join(tmp_dir, "temp_transparent.mov")
    # NOTE: Adjust chromakey params for your footage as needed.
    # chromakey=color:similarity:blend
    filter_str = f"chromakey={key_color}:{similarity}:{blend},format=rgba,scale={w}:{h}"
    
    run_cmd([
        "ffmpeg", "-y", "-i", green_video,
        "-filter_complex", filter_str,
        "-c:v", "qtrle", "-pix_fmt", "argb",
        out
    ])
    return out

def prepare_background(bg_path: str, duration: float, tmp_dir: str, w: int, h: int) -> str:
    """
    Ensure the background is a 1920x1080 (or requested) H.264 MP4 that matches the target duration.
    - If image: loop it to duration.
    - If video: trim it to duration.
    """
    base = os.path.splitext(os.path.basename(bg_path))[0]
    out = os.path.join(tmp_dir, f"temp_trimmed_{base}.mp4")
    if is_image(bg_path):
        run_cmd([
            "ffmpeg", "-y",
            "-loop", "1", "-t", f"{duration:.3f}", "-i", bg_path,
            "-vf", f"scale={w}:{h}",
            "-c:v", "libx264", "-crf", "18", "-preset", "slow",
            "-pix_fmt", "yuv420p",
            out
        ])
    else:
        run_cmd([
            "ffmpeg", "-y",
            "-i", bg_path, "-t", f"{duration:.3f}",
            "-vf", f"scale={w}:{h}",
            "-c:v", "libx264", "-crf", "18", "-preset", "slow",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "320k",
            out
        ])
    return out

def composite(bg_trimmed: str, fg_alpha_mov: str, out_path: str, audio_src: str):
    """
    Overlay alpha-embedded foreground over prepared background.
    audio_src: 'bg' (default), 'fg', or 'none'
    """
    # Build -map args based on audio preference
    #  - input 0: background
    #  - input 1: foreground (usually no audio)
    map_args = []
    if audio_src == "bg":
        # take bg audio if exists
        map_args = ["-map", "0:a?", "-map", "0:v", "-map", "1:a?"]
    elif audio_src == "fg":
        map_args = ["-map", "1:a?", "-map", "0:v"]
    else:  # none
        map_args = ["-map", "0:v"]

    run_cmd([
        "ffmpeg", "-y",
        "-i", bg_trimmed, "-i", fg_alpha_mov,
        "-filter_complex", "[1:v]format=rgba[fg];[0:v][fg]overlay=0:0:format=auto",
        *map_args, "-shortest",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        out_path
    ])

def main():
    parser = argparse.ArgumentParser(description="Apply backgrounds to a green-screen (lipsync) video.")
    parser.add_argument("--green_video", type=str, required=True, help="Path to the generated (green background) video.")
    parser.add_argument("--backgrounds", type=str, nargs="+", required=True, help="One or more background paths (images or videos).")
    parser.add_argument("--out_dir", type=str, required=True, help="Where to write the composited outputs.")
    parser.add_argument("--width", type=int, default=1920, help="Output width (default: 1920)")
    parser.add_argument("--height", type=int, default=1080, help="Output height (default: 1080)")
    parser.add_argument("--key_color", type=str, default="0x00FF00", help="Chroma key color (default: 0x00FF00)")
    parser.add_argument("--similarity", type=float, default=0.36, help="Chroma key similarity/threshold (default: 0.36)")
    parser.add_argument("--blend", type=float, default=0.0, help="Chroma key blend/softness (default: 0.0)")
    parser.add_argument("--audio", type=str, choices=["bg", "fg", "none"], default="bg",
                        help="Which audio to keep in output: background ('bg'), foreground ('fg'), or 'none' (default: bg)")
    parser.add_argument("--keep_temps", action="store_true", help="Keep temporary files for debugging.")
    args = parser.parse_args()

    # Basic checks
    if not which("ffmpeg") or not which("ffprobe"):
        raise RuntimeError("ffmpeg/ffprobe not found in PATH. Please install them first.")
    if not os.path.isfile(args.green_video):
        raise FileNotFoundError(f"Missing green_video: {args.green_video}")

    os.makedirs(args.out_dir, exist_ok=True)
    tmp_dir = os.path.join(os.path.dirname(os.path.abspath(args.green_video)), "_bg_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    # 1) Determine duration from the foreground (lipsync) video
    duration = probe_duration(args.green_video)
    if duration <= 0:
        raise RuntimeError("Could not determine duration of the green_video.")

    # 2) Create alpha foreground from green screen (one-time)
    fg_alpha = make_alpha_foreground(
        green_video=args.green_video,
        tmp_dir=tmp_dir,
        w=args.width, h=args.height,
        key_color=args.key_color,
        similarity=args.similarity,
        blend=args.blend
    )

    # 3) Process each background
    for bg in args.backgrounds:
        if not os.path.exists(bg):
            print(f"[WARN] Background not found: {bg} — skipping.")
            continue

        base = os.path.splitext(os.path.basename(bg))[0]
        out_path = os.path.join(args.out_dir, f"{base}.mp4")

        bg_trimmed = prepare_background(bg, duration, tmp_dir, args.width, args.height)
        composite(bg_trimmed, fg_alpha, out_path, args.audio)

        if not args.keep_temps:
            try:
                os.remove(bg_trimmed)
            except Exception:
                pass

        print(f"[OK] Wrote: {out_path}")

    # 4) Cleanup shared temp
    if not args.keep_temps:
        try:
            os.remove(fg_alpha)
            # Optionally remove tmp_dir if empty
            if not os.listdir(tmp_dir):
                os.rmdir(tmp_dir)
        except Exception:
            pass

if __name__ == "__main__":
    main()
