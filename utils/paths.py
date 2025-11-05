import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ["PROJECT_ROOT"])
RESOURCES_DIR = PROJECT_ROOT.joinpath("resources")
CHECKPOINTS_DIR = PROJECT_ROOT.joinpath("checkpoints")
LOGS_DIR = PROJECT_ROOT.joinpath("logs")

LIPSYNC_MODELS_DIR = CHECKPOINTS_DIR.joinpath("lipsync")
LIPSYNC_BASE_DIR = PROJECT_ROOT.joinpath("src", "Real_Time_LipSync")

# TTS_PATH = CHECKPOINTS_DIR.joinpath("tts", "f5_8")
TTS_PATH = CHECKPOINTS_DIR.joinpath("tts", "f5_base_v1")
TTS_CKPT = TTS_PATH.joinpath("model_1250000.safetensors")
TTS_VOCAB_FILE_PATH = CHECKPOINTS_DIR.joinpath(TTS_PATH, "vocab.txt")
TTS_CONFIG_FILE_PATH = CHECKPOINTS_DIR.joinpath(TTS_PATH, "F5TTS_v1_Base.yaml")
TTS_VOCODER_CKPT = CHECKPOINTS_DIR.joinpath("tts", "vocos-mel-24khz")
TTS_REF_AUDIO_PATH = RESOURCES_DIR.joinpath("tts", "EN_B00000_S02381_W000023.wav")
