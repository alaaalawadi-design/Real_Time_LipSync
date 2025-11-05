import re
from shutil import get_terminal_size
from typing import Union

import numpy as np
import numpy.typing as npt
import pyaudio as pa

# console display
CONSOLE_LINE_LENGTH = get_terminal_size().columns
CONSOLE_CLEAR_STR = f"\r{' ' * CONSOLE_LINE_LENGTH}\r"


# server config
SERVER_PUBLIC_HOST = "57.217.172.159"
# SERVER_PUBLIC_HOST = "127.0.0.1"
SERVER_BIND_HOST = "0.0.0.0"
PORT = 9998

SYSTEM_Q_TIMEOUT = 0.05

# audio config
AUDIO_CHANNELS: int = 1
MIC_SAMPLE_RATE: int = 16_000
INT16_MAX = np.iinfo(np.int16).max

PA_STREAM_AUDIO_FORMAT = pa.paInt16
MIC_AUDIO_FORMAT = np.int16
MIC_AUDIO_SAMPLEWIDTH: int = np.dtype(MIC_AUDIO_FORMAT).itemsize

TTS_OUTPUT_SR: int = 24_000
TTS_AUDIO_FORMAT = np.float32
AudioType = Union[npt.NDArray[MIC_AUDIO_FORMAT] | npt.NDArray[TTS_AUDIO_FORMAT]]

CHUNK_SIZE_MS: int = 160
CHUNK_SIZE_FRAMES: int = int(MIC_SAMPLE_RATE * CHUNK_SIZE_MS / 1_000)

# vad config
VAD_SILENCE_THRESHOLD: float = 0.7
VAD_SILENCE_DURATION_SEC: float = 2.0
VAD_SPEECH_POS_FRAMES_THRESHOLD: float = 0.7

# tts config
# TTS_REF_TEXT = "خلصت حلقتنا النهاردة استنوني وحكاية جديدة من حكايات برنامج اسمع مني"
# TTS_REF_TEXT = "He and Oppenheimer talked at length about the present state of the atomic problem. Oppie found the visit inspiriting"
# TTS_REF_TEXT = "عشرين عشرين بالنسبالي كdigitial marketing agency كانت هايلة"
# TTS_REF_TEXT = "على طول your spending habits keep shifting إنه هتستثمري في إيه هتsave إزاي هتreinvest فلوسك إزاي هتشعليها إزاي and I feel like us being buisness women."
# TTS_REF_TEXT = "تفهميها و تعرفي إيه الجاجات اللي لما تعرفيها هتشعري بالسعادة و الرضا وتبتدي تحطي routine وتمشي عليه"
TTS_REF_TEXT = "We ... both know that creating these types of slides from scratch is gonna be a huge time-eater."

TTS_SPEED: float = 1.0
TTS_VOCODER_NAME: str = "vocos"
TTS_FINAL_CHUNK_SILENCE_DURATION_MS: int = 500

ARABIC_REGEX = re.compile(r"[\u0600-\u06FF]")

# lipsync config
LIPSYNC_FRAMES_FORMAT = np.uint8
FramesType = npt.NDArray[LIPSYNC_FRAMES_FORMAT]
LIPSYNC_FPS: int = 25
LIPSYNC_FRAMES_WIDTH: int = 1280  # 1920
LIPSYNC_FRAMES_HEIGHT: int = 720  # 1080
LIPSYNC_FRAMES_CHANNELS: int = 3

VideoType = tuple[AudioType, FramesType]

DUMMY_RESUME: str = """Name: Ahmed Hassan
Email: ahmed.hassan@email.com
Phone: +20 111 222 3333
Location: Cairo, Egypt

Professional Summary
NLP Engineer with 3+ years of experience in building, deploying, and optimizing Natural Language Processing solutions. Skilled in deep learning, transformer-based architectures, and production-level deployment of AI systems.

Skills
- Programming Languages: Python, Java, C++
- NLP Frameworks & Libraries: Hugging Face Transformers, spaCy, NLTK, Gensim
- Deep Learning: PyTorch, TensorFlow, Keras
- Data Processing & Databases: SQL, MongoDB, Pandas, NumPy
- DevOps & Tools: Docker, Git, FastAPI, REST APIs
- Languages: Arabic (native), English (fluent)

Professional Experience
NLP Engineer
XYZ AI Solutions, Cairo, Egypt
Jan 2022 – Present
- Developed and fine-tuned transformer-based models (BERT, AraBERT) for text classification and sentiment analysis in Arabic.
- Designed and deployed scalable REST APIs for serving NLP models in production.
- Worked on Named Entity Recognition (NER) pipelines to extract structured data from unstructured text.
- Collaborated with data scientists and software engineers to optimize inference latency and memory usage.

Machine Learning Engineer
DataTech Innovations, Cairo, Egypt
Jun 2020 – Dec 2021
- Implemented topic modeling and text summarization using LDA and extractive approaches.
- Built Arabic-English machine translation prototypes with seq2seq and attention mechanisms.
- Automated data preprocessing workflows for large-scale text corpora.
- Contributed to internal Python NLP utilities library.

Education
B.Sc. in Computer Science
Ain Shams University, 2016 – 2020

Projects
- Arabic Sentiment Analyzer: Fine-tuned AraBERT for multi-class sentiment classification with 90% accuracy.
- Text Summarization Service: Built a FastAPI microservice for automatic news summarization using transformer models.
- Chatbot Framework: Designed a rule-based and ML hybrid chatbot with fallback mechanisms for customer support.
"""

TURN_TOKEN = object()
END_OF_INTERVIEW = object()

AR_HARD_PUNCTUATION = {".", "!", "؟"}
AR_SOFT_PUNCTUATION = {"،", ";", "؛"}

EN_HARD_PUNCTUATION = {".", "!", "?"}
EN_SOFT_PUNCTUATION = {",", ";"}

HARD_PUNCTUATION = AR_HARD_PUNCTUATION | EN_HARD_PUNCTUATION
SOFT_PUNCTUATION = AR_SOFT_PUNCTUATION | EN_SOFT_PUNCTUATION
