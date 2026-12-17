# Auris Defence — Offline AI Voice Authenticity System

100% offline Windows desktop application that detects AI-cloned speech via live speakerphone scan (4s) or uploaded audio/video files (`.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.aac`, `.mp4`).

## Model Weights
Download **`AurisDefence_v5.onnx`** (201 MB) from the [v5.0 Release](https://github.com/mohitspanwar/auris-defence/releases/tag/v5.0) and place it in the root project folder next to `gui.py` before running.

## Architecture
- **Speech Gating:** Silero VAD (`0.30` threshold, `>=1.0s` active speech, `4.0s` window / `2.0s` stride)
- **Tri-Branch Extraction:** WavLM-6L (`128-dim`) + 60-LFCC SE-ResNet (`96-dim`) + 12-Dim Respiratory Kinematics (`32-dim`)
- **Local Inference:** ONNX Runtime running on CPU (`627–705 ms` latency, zero cloud upload)

## Run Locally
```bash
pip install -r requirements.txt
python gui.py
