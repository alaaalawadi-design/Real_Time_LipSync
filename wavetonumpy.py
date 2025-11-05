#!/usr/bin/env python3
"""
Script to convert WAV file to numpy array and save it
"""
import numpy as np
import scipy.io.wavfile as wavfile
import sys
import os

def convert_wav_to_numpy(wav_path, output_path=None):
    """
    Convert WAV file to numpy array and save it
    
    Args:
        wav_path: Path to input WAV file
        output_path: Path to save numpy array (optional, defaults to same name with .npy extension)
    """
    # Check if file exists
    if not os.path.exists(wav_path):
        print(f"Error: File not found: {wav_path}")
        return None
    
    # Read WAV file
    print(f"Reading WAV file: {wav_path}")
    sample_rate, audio = wavfile.read(wav_path)
    
    # Convert to float32 and normalize to [-1, 1]
    print(f"Original dtype: {audio.dtype}")
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    elif audio.dtype == np.int32:
        audio = audio.astype(np.float32) / 2147483648.0
    elif audio.dtype == np.uint8:
        audio = (audio.astype(np.float32) - 128) / 128.0
    else:
        audio = audio.astype(np.float32)
    
    # Print info
    print(f"\nAudio Information:")
    print(f"  Sample rate: {sample_rate} Hz")
    print(f"  Shape: {audio.shape}")
    print(f"  Data type: {audio.dtype}")
    print(f"  Duration: {len(audio) / sample_rate:.2f} seconds")
    print(f"  Min value: {audio.min():.4f}")
    print(f"  Max value: {audio.max():.4f}")
    
    if len(audio.shape) > 1:
        print(f"  Channels: {audio.shape[1]} (stereo)")
    else:
        print(f"  Channels: 1 (mono)")
    
    # Determine output path
    if output_path is None:
        output_path = os.path.splitext(wav_path)[0] + '.npy'
    
    # Save numpy array
    np.save(output_path, audio)
    print(f"\nSaved numpy array to: {output_path}")
    
    # Also save sample rate info
    info_path = os.path.splitext(output_path)[0] + '_info.txt'
    with open(info_path, 'w') as f:
        f.write(f"sample_rate: {sample_rate}\n")
        f.write(f"shape: {audio.shape}\n")
        f.write(f"dtype: {audio.dtype}\n")
        f.write(f"duration: {len(audio) / sample_rate:.2f} seconds\n")
    print(f"Saved audio info to: {info_path}")
    
    return audio, sample_rate


if __name__ == "__main__":
    # Default path
    default_wav = "/home/administrator/disk2/alaa/RT_LaSync/realtimelipsync/intro.wav"
    
    # Check command line arguments
    if len(sys.argv) > 1:
        wav_path = sys.argv[1]
    else:
        wav_path = default_wav
    
    # Optional output path
    output_path = sys.argv[2] if len(sys.argv) > 2 else None
    
    # Convert
    print("=" * 60)
    print("WAV to NumPy Converter")
    print("=" * 60)
    
    result = convert_wav_to_numpy(wav_path, output_path)
    
    if result is not None:
        print("\n" + "=" * 60)
        print("Conversion completed successfully!")
        print("=" * 60)
        print("\nTo load the array later, use:")
        print("  audio = np.load('output_file.npy')")
    else:
        print("\nConversion failed!")
        print("\nUsage:")
        print(f"  python {sys.argv[0]} <wav_file> [output_file.npy]")

