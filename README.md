# 🎬 Multimodal Video Analysis

A Google Colab notebook that performs end-to-end AI-powered analysis on video files — extracting audio, transcribing speech, extracting frames, and generating image descriptions using state-of-the-art models.

## 📋 Pipeline Overview

The notebook is organized into 4 steps:

**Step 1 — Audio Extraction & Transcription**
Downloads a YouTube video using `yt-dlp`, extracts the audio track with `ffmpeg`, and transcribes it using OpenAI Whisper (`whisper-small`).

**Step 2 — Text Q&A from Transcript**
Uses `DistilBERT` (fine-tuned on SQuAD) to answer natural language questions about the transcript via an interactive widget UI.

**Step 3 — Frame Extraction**
Extracts uniformly sampled frames from the video using OpenCV and displays them as a contact sheet with Matplotlib.

**Step 4 — Visual Description (Vision → Text)**
Uses the `BLIP` image captioning model (Salesforce) to generate natural language descriptions of frames at user-specified timestamps. Also includes an exact-match accuracy evaluation against ground truth descriptions.

## 🛠️ Libraries Used

| Library | Purpose |
|---|---|
| `yt-dlp` | YouTube video downloading |
| `ffmpeg-python` | Audio extraction and video conversion |
| `openai/whisper` | Speech-to-text transcription |
| `transformers` | Whisper, DistilBERT, and BLIP models |
| `opencv-python` | Frame extraction from video |
| `torch` | Model inference |
| `matplotlib` | Frame visualization |
| `ipywidgets` | Interactive Q&A UI in Colab |
| `librosa` | Audio processing |

## 🚀 Getting Started

This notebook is designed to run on **Google Colab** (GPU recommended).

1. Open the `.ipynb` file in [Google Colab](https://colab.research.google.com/)
2. Run the install cell first:
```bash
!pip install git+https://github.com/openai/whisper.git yt-dlp ffmpeg-python transformers opencv-python-headless accelerate matplotlib librosa
```
3. For YouTube downloads, upload a `cookies.txt` file when prompted (required for age-restricted or login-required videos)
4. Replace the `YOUTUBE_URL` and `video_path` variables with your own video

## ⚠️ Notes

- YouTube downloading requires a valid `cookies.txt` — export from your browser using a cookies extension
- Steps 3 and 4 use a local `.mp4` file — upload your video to Colab's `/content/` directory
- GPU runtime is strongly recommended for Whisper and BLIP inference
