import os
import sys
import time
import ctypes
import subprocess
import numpy as np
import scipy.signal as sps
from scipy.fft import dct
import librosa
import onnxruntime as ort
import sounddevice as sd
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QPushButton, QVBoxLayout,
    QHBoxLayout, QGridLayout, QWidget, QLabel, QFileDialog,
    QProgressBar, QFrame
)
from PySide6.QtCore import Qt, QThread, Signal, Slot, QRectF
from PySide6.QtGui import QIcon, QPainter, QPainterPath, QLinearGradient, QColor, QPen

try:
    from silero_vad_lite import SileroVAD
    HAS_SILERO = True
except Exception:
    HAS_SILERO = False

LIVE_SCAN_SECONDS = 4


def get_base_dir():
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(sys.executable)))
    return os.path.dirname(os.path.abspath(__file__))


def build_linear_fbanks(n_freqs=257, f_min=0.0, f_max=8000.0, n_filter=128, sr=16000):
    all_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float32)
    f_pts = np.linspace(f_min, f_max, n_filter + 2, dtype=np.float32)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[np.newaxis, :] - all_freqs[:, np.newaxis]
    down_slopes = (-1.0 * slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    return np.maximum(0.0, np.minimum(down_slopes, up_slopes)).astype(np.float32)


LINEAR_FBANKS = build_linear_fbanks()
STFT_WIN_512 = np.pad(sps.windows.hann(400, sym=False), (56, 56)).astype(np.float32)
STFT_WIN_SUM = float(np.sum(STFT_WIN_512))


def compute_deltas_np(spec: np.ndarray, win_length: int = 5) -> np.ndarray:
    n = (win_length - 1) // 2
    denom = 2.0 * sum(i * i for i in range(1, n + 1))
    padded = np.pad(spec, ((0, 0), (n, n)), mode="edge")
    out = np.zeros_like(spec, dtype=np.float32)
    for i in range(1, n + 1):
        out += i * (padded[:, n + i : n + i + spec.shape[1]] - padded[:, n - i : n - i + spec.shape[1]])
    return out / denom


def extract_lfcc_60(chunk: np.ndarray, sr: int = 16000) -> np.ndarray:
    padded = np.pad(chunk.astype(np.float32), (256, 256), mode="reflect")
    _, _, zxx = sps.stft(
        padded,
        fs=sr,
        window=STFT_WIN_512,
        nperseg=512,
        noverlap=352,
        nfft=512,
        boundary=None,
        padded=False,
    )
    power_spec = (np.abs(zxx * STFT_WIN_SUM) ** 2).astype(np.float32)
    lin_spec = np.maximum(LINEAR_FBANKS.T @ power_spec, 1e-10)
    log_spec = 10.0 * np.log10(lin_spec)
    log_spec = np.maximum(log_spec, np.max(log_spec) - 80.0)

    static = dct(log_spec, type=2, axis=0, norm="ortho")[:20, :].astype(np.float32)
    delta1 = compute_deltas_np(static, win_length=5)
    delta2 = compute_deltas_np(delta1, win_length=5)
    feat_60 = np.concatenate([static, delta1, delta2], axis=0)
    return feat_60[np.newaxis, np.newaxis, :, :].astype(np.float32)


def extract_breath_pause_12(chunk: np.ndarray, sr: int = 16000) -> np.ndarray:
    """12-dim respiratory & pause kinematics extractor."""
    x = chunk.astype(np.float32)
    frame_len = 400
    hop = 160
    n_frames = max(1, (len(x) - frame_len) // hop + 1)

    frames = np.lib.stride_tricks.sliding_window_view(x, frame_len)[::hop][:n_frames]
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    peak_rms = float(np.max(rms)) + 1e-8
    rel_rms = rms / peak_rms

    valley_mask = rel_rms <= 0.18
    speech_mask = ~valley_mask

    pause_ratio = float(np.mean(valley_mask))
    deep_silence_ratio = float(np.mean(rel_rms < 0.015))

    valley_rms = rel_rms[valley_mask] if np.any(valley_mask) else np.array([0.0], dtype=np.float32)
    speech_rms = rel_rms[speech_mask] if np.any(speech_mask) else np.array([0.5], dtype=np.float32)

    valley_rms_std = float(np.std(valley_rms))
    valley_to_speech_db = float(20.0 * np.log10((np.mean(valley_rms) + 1e-6) / (np.mean(speech_rms) + 1e-6))) / 60.0

    padded_v = np.concatenate([[False], valley_mask, [False]])
    starts = np.where(padded_v[1:] & ~padded_v[:-1])[0]
    ends = np.where(~padded_v[1:] & padded_v[:-1])[0]
    durations = (ends - starts) * 0.01
    valid_pauses = durations[durations >= 0.08]

    num_pauses_norm = float(len(valid_pauses)) / 10.0
    mean_pause_dur = float(np.mean(valid_pauses)) if len(valid_pauses) > 0 else 0.0
    std_pause_dur = float(np.std(valid_pauses)) if len(valid_pauses) > 1 else 0.0

    if np.any(valley_mask):
        v_frames = frames[valley_mask]
        spec = np.abs(np.fft.rfft(v_frames * np.hanning(frame_len), n=512, axis=1)) ** 2 + 1e-12
        freqs = np.fft.rfftfreq(512, d=1.0 / sr)
        low_band = np.mean(spec[:, (freqs >= 80) & (freqs < 400)])
        asp_band = spec[:, (freqs >= 400) & (freqs <= 2500)]
        asp_energy = float(np.mean(asp_band))
        aspirate_ratio = float(np.log10((asp_energy + 1e-10) / (low_band + 1e-10)))
        geo_mean = np.exp(np.mean(np.log(asp_band), axis=1))
        arith_mean = np.mean(asp_band, axis=1) + 1e-12
        aspirate_flatness = float(np.mean(geo_mean / arith_mean))
    else:
        aspirate_ratio = 0.0
        aspirate_flatness = 0.0

    onset_slopes = []
    for s in ends:
        if 12 <= s < len(rel_rms):
            ramp = rel_rms[s - 12 : s]
            onset_slopes.append(float(ramp[-1] - ramp[0]))
    inhalation_slope = float(np.mean(onset_slopes)) if onset_slopes else 0.0

    rms_std = float(np.std(rel_rms)) + 1e-6
    env_kurtosis = float(np.mean(((rel_rms - np.mean(rel_rms)) / rms_std) ** 4)) / 10.0

    zcr = np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1)
    v_zcr = float(np.mean(zcr[valley_mask])) if np.any(valley_mask) else 0.0
    s_zcr = float(np.mean(zcr[speech_mask])) + 1e-6
    zcr_ratio = v_zcr / s_zcr

    vec = np.array([
        pause_ratio, deep_silence_ratio, valley_rms_std, valley_to_speech_db,
        num_pauses_norm, mean_pause_dur, std_pause_dur, aspirate_ratio,
        aspirate_flatness, inhalation_slope, env_kurtosis, zcr_ratio,
    ], dtype=np.float32)
    vec = np.nan_to_num(vec, nan=0.0, posinf=1.0, neginf=-1.0)
    return vec[np.newaxis, :].astype(np.float32)


def load_audio_universal(file_path: str, sr: int = 16000) -> np.ndarray:
    try:
        audio, _ = librosa.load(file_path, sr=sr, mono=True)
        return np.asarray(audio, dtype=np.float32)
    except Exception:
        pass

    try:
        import av
        container = av.open(file_path)
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError("No audio track found in file.")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
        chunks = []
        for frame in container.decode(stream):
            for out_frame in resampler.resample(frame):
                chunks.append(out_frame.to_ndarray().reshape(-1))
        for out_frame in resampler.resample(None):
            chunks.append(out_frame.to_ndarray().reshape(-1))
        container.close()
        if not chunks:
            raise ValueError("Decoded 0 audio samples from file.")
        return np.concatenate(chunks).astype(np.float32)
    except ImportError:
        pass

    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            [
                ffmpeg_exe, "-nostdin", "-i", file_path,
                "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(sr), "pipe:1"
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=creationflags,
        )
        if proc.returncode == 0 and proc.stdout:
            return np.frombuffer(proc.stdout, dtype=np.float32).copy()
    except ImportError:
        pass

    raise RuntimeError(
        "Could not decode audio container. Run 'pip install av imageio-ffmpeg' in your terminal."
    )


def extract_active_speech(audio, sr=16000, vad=None, min_sec=1.0):
    if len(audio) == 0:
        return np.array([], dtype=np.float32)

    audio = np.asarray(audio, dtype=np.float32)
    raw_peak = float(np.max(np.abs(audio)))
    if raw_peak < 0.0025:
        return np.array([], dtype=np.float32)

    vad_audio = (audio / raw_peak) * 0.85

    frame_len = int(0.032 * sr)
    hop_rms = int(0.016 * sr)
    rms = librosa.feature.rms(y=vad_audio, frame_length=frame_len, hop_length=hop_rms)[0]
    if len(rms) == 0:
        return np.array([], dtype=np.float32)
    if float(np.std(rms) / (np.mean(rms) + 1e-8)) < 0.16:
        return np.array([], dtype=np.float32)

    if vad is not None:
        try:
            vad.reset()
        except Exception:
            pass
        hop = 512
        num_frames = len(vad_audio) // hop
        if num_frames == 0:
            return np.array([], dtype=np.float32)

        probs = []
        for idx in range(num_frames):
            frame = np.ascontiguousarray(vad_audio[idx * hop : (idx + 1) * hop], dtype=np.float32)
            probs.append(vad.process(frame.tobytes()))

        active_indices = [idx for idx, p in enumerate(probs) if p >= 0.30]
        voiced_sec = (len(active_indices) * hop) / sr
        if voiced_sec < min_sec:
            return np.array([], dtype=np.float32)

        start_frame = max(0, active_indices[0] - 3)
        end_frame = min(num_frames, active_indices[-1] + 4)
        return audio[start_frame * hop : end_frame * hop].astype(np.float32)

    noise_floor = np.percentile(rms, 15)
    threshold = max(noise_floor * 2.0, np.max(rms) * 0.10)
    active_idx = [idx for idx, val in enumerate(rms) if val >= threshold]
    if (len(active_idx) * hop_rms) / sr < min_sec:
        return np.array([], dtype=np.float32)
    start_sample = max(0, active_idx[0] * hop_rms - frame_len)
    end_sample = min(len(audio), active_idx[-1] * hop_rms + frame_len * 2)
    return audio[start_sample:end_sample].astype(np.float32)


def pad_to_target_with_room_floor(speech: np.ndarray, target_samples: int = 64000) -> np.ndarray:
    if len(speech) >= target_samples:
        return speech[:target_samples]
    pad_len = target_samples - len(speech)
    frame_len = 400
    if len(speech) >= frame_len:
        frames = np.lib.stride_tricks.sliding_window_view(speech, frame_len)[::160]
        rms_vals = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
        floor_rms = float(np.percentile(rms_vals, 15))
    else:
        floor_rms = 0.02

    peak = float(np.max(np.abs(speech))) + 1e-8
    target_floor = float(np.clip(floor_rms, 0.022 * peak, 0.045 * peak))
    rng = np.random.default_rng(42)
    noise_pad = rng.normal(0.0, target_floor, size=pad_len).astype(np.float32)

    fade = min(160, len(speech) // 4, pad_len)
    if fade > 0:
        ramp = np.linspace(1.0, 0.0, fade, dtype=np.float32)
        noise_pad[:fade] = speech[-fade:] * ramp + noise_pad[:fade] * (1.0 - ramp)

    return np.concatenate([speech, noise_pad]).astype(np.float32)


class BrandShieldWidget(QWidget):
    """Custom vector navy-and-aqua acoustic shield emblem."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(44, 44)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # Glowing aqua-navy rounded badge background
        bg_grad = QLinearGradient(0, 0, 44, 44)
        bg_grad.setColorAt(0.0, QColor("#0E294B"))
        bg_grad.setColorAt(1.0, QColor("#081931"))
        painter.setBrush(bg_grad)
        painter.setPen(QPen(QColor("#22D3EE"), 1.4))
        painter.drawRoundedRect(QRectF(1.5, 1.5, 41.0, 41.0), 12.0, 12.0)

        # Shield outline
        shield = QPainterPath()
        shield.moveTo(22.0, 8.5)
        shield.lineTo(32.5, 12.5)
        shield.lineTo(32.5, 21.5)
        shield.cubicTo(32.5, 28.5, 27.5, 33.2, 22.0, 35.5)
        shield.cubicTo(16.5, 33.2, 11.5, 28.5, 11.5, 21.5)
        shield.lineTo(11.5, 12.5)
        shield.closeSubpath()

        shield_grad = QLinearGradient(11.5, 8.5, 32.5, 35.5)
        shield_grad.setColorAt(0.0, QColor(34, 211, 238, 55))
        shield_grad.setColorAt(1.0, QColor(6, 182, 212, 20))
        painter.setBrush(shield_grad)
        painter.setPen(QPen(QColor("#38BDF8"), 1.4))
        painter.drawPath(shield)

        # Centered aqua acoustic waveform bars inside shield
        bar_pen = QPen(QColor("#67E8F9"), 2.1, Qt.SolidLine, Qt.RoundCap)
        painter.setPen(bar_pen)
        bars = [
            (16.5, 19.5, 24.5),
            (19.2, 16.5, 27.5),
            (22.0, 14.5, 29.5),
            (24.8, 17.0, 27.0),
            (27.5, 20.0, 24.0),
        ]
        for bx, y1, y2 in bars:
            painter.drawLine(int(bx), int(y1), int(bx), int(y2))


class AnalysisWorker(QThread):
    status_update = Signal(str)
    recording_state = Signal(bool)
    result_ready = Signal(dict)
    error_occurred = Signal(str)

    def __init__(self, mode, session, provider_tag, vad=None, file_path=None):
        super().__init__()
        self.mode = mode
        self.session = session
        self.provider_tag = provider_tag
        self.vad = vad
        self.file_path = file_path

    def run(self):
        try:
            sr = 16000
            if self.mode == "file":
                filename = os.path.basename(self.file_path)
                self.status_update.emit(f"Decoding & isolating speech in {filename}...")
                audio = load_audio_universal(self.file_path, sr=sr)
                source_label = filename
            else:
                self.recording_state.emit(True)
                self.status_update.emit(f"Listening for {LIVE_SCAN_SECONDS}s — speak or play audio clearly...")
                recorded = sd.rec(int(LIVE_SCAN_SECONDS * sr), samplerate=sr, channels=1, dtype="float32")
                sd.wait()
                self.recording_state.emit(False)
                self.status_update.emit("Isolating voice & running Tri-Branch forensic scan...")
                audio = recorded.flatten()
                source_label = f"Live Mic ({LIVE_SCAN_SECONDS}s)"

            active_speech = extract_active_speech(audio, sr=sr, vad=self.vad, min_sec=1.0)
            active_sec = len(active_speech) / sr

            if active_sec < 1.0:
                self.status_update.emit("Scan paused — insufficient continuous speech detected.")
                self.result_ready.emit({
                    "state": "short",
                    "verdict": "INCONCLUSIVE",
                    "subtitle": f"Only {active_sec:.1f}s of clear speech detected. Speak or play audio continuously for at least 1.0s.",
                    "ai_prob": 0.0,
                    "human_prob": 0.0,
                    "speech_sec": active_sec,
                    "windows": 0,
                    "range_str": "—",
                    "latency_ms": 0.0,
                    "source": source_label,
                })
                return

            peak = np.max(np.abs(active_speech))
            if peak > 0:
                active_speech = (active_speech / peak) * 0.90

            target_samples = sr * 4
            stride_samples = sr * 2

            if len(active_speech) < target_samples:
                windows = [pad_to_target_with_room_floor(active_speech, target_samples)]
            else:
                windows = []
                for start in range(0, len(active_speech) - target_samples + 1, stride_samples):
                    windows.append(active_speech[start : start + target_samples])
                if (len(active_speech) - target_samples) % stride_samples != 0:
                    windows.append(active_speech[-target_samples:])

            output_name = self.session.get_outputs()[0].name
            window_probs = []

            t_infer_start = time.perf_counter()
            for idx, chunk in enumerate(windows):
                self.status_update.emit(
                    f"Analyzing segment {idx + 1} of {len(windows)} (Prosody, LFCC & Breath)..."
                )
                w_tensor = chunk[np.newaxis, :].astype(np.float32)
                lfcc_tensor = extract_lfcc_60(chunk, sr=sr)
                breath_tensor = extract_breath_pause_12(chunk, sr=sr)

                calibrated_logits = self.session.run(
                    [output_name],
                    {
                        "waveform": w_tensor,
                        "lfcc": lfcc_tensor,
                        "breath": breath_tensor,
                    },
                )[0]
                logit_val = float(np.squeeze(calibrated_logits))
                prob = float(1.0 / (1.0 + np.exp(-logit_val))) * 100.0
                window_probs.append(prob)
            latency_ms = (time.perf_counter() - t_infer_start) * 1000.0

            mean_prob = float(np.mean(window_probs))
            max_prob = float(np.max(window_probs))
            min_prob = float(np.min(window_probs))

            ai_probability = 0.70 * mean_prob + 0.30 * max_prob
            human_probability = 100.0 - ai_probability

            if ai_probability >= 55.0:
                state = "ai"
                verdict = "AI DEEPFAKE DETECTED"
                subtitle = "Synthetic vocal tract, vocoder, or respiratory cadence markers identified."
            elif ai_probability >= 45.0:
                state = "inconclusive"
                verdict = "INCONCLUSIVE"
                subtitle = "Borderline acoustic score — mixed natural and compressed signal cues."
            else:
                state = "human"
                verdict = "BIOLOGICAL HUMAN"
                subtitle = "Authentic human vocal resonance and natural respiratory phrasing verified."

            self.status_update.emit(f"Verification complete in {latency_ms:.0f} ms.")
            self.result_ready.emit({
                "state": state,
                "verdict": verdict,
                "subtitle": subtitle,
                "ai_prob": ai_probability,
                "human_prob": human_probability,
                "speech_sec": active_sec,
                "windows": len(windows),
                "range_str": f"{min_prob:.0f}%–{max_prob:.0f}%",
                "latency_ms": latency_ms,
                "source": source_label,
            })

        except Exception as exc:
            self.recording_state.emit(False)
            self.error_occurred.emit(str(exc))


class AurisDefenceGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Auris Defence — Voice Authenticity")
        self.setFixedSize(740, 628)
        self.worker = None

        base_dir = get_base_dir()
        icon_path = os.path.join(base_dir, "app_icon.ico")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        model_path = os.path.join(base_dir, "AurisDefence_v5.onnx")
        self.session, self.provider_tag = self._init_onnx_session(model_path)
        self.vad = SileroVAD(16000) if HAS_SILERO else None

        self._apply_global_theme()
        self._build_ui()

    def _apply_global_theme(self):
        self.setStyleSheet("""
            QMainWindow, QWidget#CentralRoot {
                background-color: #070E1D;
                color: #F1F5F9;
                font-family: 'Segoe UI', Arial, sans-serif;
            }
            QFrame#HeaderCard {
                background-color: #0D1830;
                border: 1px solid #1A2E52;
                border-top: 2px solid #22D3EE;
                border-radius: 16px;
            }
            QFrame#ControlCard {
                background-color: #0D1830;
                border: 1px solid #1A2E52;
                border-radius: 16px;
            }
            QFrame#ResultCardIdle {
                background-color: #0D1830;
                border: 1px solid #1A2E52;
                border-radius: 16px;
            }
            QFrame#ResultCardHuman {
                background-color: #09221F;
                border: 1.5px solid #10B981;
                border-top: 3px solid #34D399;
                border-radius: 16px;
            }
            QFrame#ResultCardAI {
                background-color: #240E16;
                border: 1.5px solid #EF4444;
                border-top: 3px solid #F87171;
                border-radius: 16px;
            }
            QFrame#ResultCardWarn {
                background-color: #221A0C;
                border: 1.5px solid #F59E0B;
                border-top: 3px solid #FBBF24;
                border-radius: 16px;
            }
            QFrame#StatBox {
                background-color: rgba(7, 14, 29, 0.65);
                border: 1px solid rgba(56, 189, 248, 0.16);
                border-radius: 11px;
            }
            QPushButton#UploadBtn {
                background-color: #112242;
                color: #E0F2FE;
                border: 1px solid #1E3F73;
                border-radius: 11px;
                font-size: 13.5px;
                font-weight: 600;
                padding: 0 18px;
            }
            QPushButton#UploadBtn:hover {
                background-color: #162C54;
                border-color: #22D3EE;
                color: #FFFFFF;
            }
            QPushButton#UploadBtn:disabled {
                background-color: #0B1426;
                color: #475569;
                border-color: #13223D;
            }
            QPushButton#LiveBtn {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0891B2, stop:1 #0284C7);
                color: #FFFFFF;
                border: 1px solid #22D3EE;
                border-radius: 11px;
                font-size: 13.5px;
                font-weight: 700;
                padding: 0 18px;
            }
            QPushButton#LiveBtn:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #06B6D4, stop:1 #0EA5E9);
                border-color: #67E8F9;
            }
            QPushButton#LiveBtn:disabled {
                background: #0E2942;
                color: #67E8F9;
                border-color: #164E63;
            }
            QPushButton#LiveBtnRecording {
                background-color: #DC2626;
                color: #FFFFFF;
                border: 1px solid #FCA5A5;
                border-radius: 11px;
                font-size: 13.5px;
                font-weight: 700;
                padding: 0 18px;
            }
            QProgressBar#ScanProgress {
                background-color: #070E1D;
                border: 1px solid #164E63;
                border-radius: 4px;
                height: 6px;
            }
            QProgressBar#ScanProgress::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #06B6D4, stop:1 #67E8F9);
                border-radius: 3px;
            }
            QProgressBar#HumanBar {
                background-color: rgba(7, 14, 29, 0.75);
                border: 1px solid rgba(16, 185, 129, 0.30);
                border-radius: 6px;
                height: 11px;
            }
            QProgressBar#HumanBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #059669, stop:1 #34D399);
                border-radius: 5px;
            }
            QProgressBar#AIBar {
                background-color: rgba(7, 14, 29, 0.75);
                border: 1px solid rgba(239, 68, 68, 0.30);
                border-radius: 6px;
                height: 11px;
            }
            QProgressBar#AIBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #DC2626, stop:1 #F87171);
                border-radius: 5px;
            }
        """)

    def _build_ui(self):
        root = QWidget()
        root.setObjectName("CentralRoot")
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(24, 20, 24, 18)
        main_layout.setSpacing(14)

        # 1. Chic Navy & Aqua Header Card
        header_card = QFrame()
        header_card.setObjectName("HeaderCard")
        header_layout = QHBoxLayout(header_card)
        header_layout.setContentsMargins(18, 14, 20, 14)
        header_layout.setSpacing(14)

        shield_logo = BrandShieldWidget()
        header_layout.addWidget(shield_logo)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title_lbl = QLabel("Auris Defence")
        title_lbl.setStyleSheet("font-size: 21px; font-weight: 700; color: #F8FAFC; letter-spacing: 0.3px;")
        subtitle_lbl = QLabel("Voice Authenticity & Acoustic Forensics")
        subtitle_lbl.setStyleSheet("font-size: 12px; color: #7DD3FC;")
        title_col.addWidget(title_lbl)
        title_col.addWidget(subtitle_lbl)
        header_layout.addLayout(title_col)
        header_layout.addStretch()

        vad_short = "Silero VAD" if self.vad else "Energy VAD"
        badge_lbl = QLabel(f"●  v5 Engine  ·  {self.provider_tag}  ·  {vad_short}")
        badge_lbl.setStyleSheet(
            "background-color: #08182E; color: #67E8F9; border: 1px solid #155E75; "
            "border-radius: 13px; padding: 6px 13px; font-size: 11px; font-weight: 600;"
        )
        header_layout.addWidget(badge_lbl)
        main_layout.addWidget(header_card)

        # 2. Action Control Card
        control_card = QFrame()
        control_card.setObjectName("ControlCard")
        control_layout = QVBoxLayout(control_card)
        control_layout.setContentsMargins(20, 16, 20, 15)
        control_layout.setSpacing(11)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(14)

        self.upload_btn = QPushButton("Upload Audio File (.m4a, .mp3, .wav)")
        self.upload_btn.setObjectName("UploadBtn")
        self.upload_btn.setFixedHeight(48)
        self.upload_btn.setCursor(Qt.PointingHandCursor)
        self.upload_btn.clicked.connect(self.select_file)
        btn_row.addWidget(self.upload_btn, stretch=1)

        self.mic_btn = QPushButton(f"Live Voice Scan ({LIVE_SCAN_SECONDS}s)")
        self.mic_btn.setObjectName("LiveBtn")
        self.mic_btn.setFixedHeight(48)
        self.mic_btn.setCursor(Qt.PointingHandCursor)
        self.mic_btn.clicked.connect(self.record_live_audio)
        btn_row.addWidget(self.mic_btn, stretch=1)

        control_layout.addLayout(btn_row)

        self.progress = QProgressBar()
        self.progress.setObjectName("ScanProgress")
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 0)
        self.progress.hide()
        control_layout.addWidget(self.progress)

        self.status_label = QLabel(
            f"Ready. Upload an audio recording or run a {LIVE_SCAN_SECONDS}-second live voice check."
        )
        self.status_label.setStyleSheet("color: #94A3B8; font-size: 12.5px;")
        self.status_label.setAlignment(Qt.AlignCenter)
        control_layout.addWidget(self.status_label)

        main_layout.addWidget(control_card)

        # 3. Result & Confidence Card
        self.result_card = QFrame()
        self.result_card.setObjectName("ResultCardIdle")
        result_layout = QVBoxLayout(self.result_card)
        result_layout.setContentsMargins(24, 18, 24, 18)
        result_layout.setSpacing(14)

        self.verdict_pill = QLabel("AWAITING AUDIO INPUT")
        self.verdict_pill.setAlignment(Qt.AlignCenter)
        self.verdict_pill.setStyleSheet(
            "color: #22D3EE; font-size: 11px; font-weight: 700; letter-spacing: 1.4px;"
        )
        result_layout.addWidget(self.verdict_pill)

        self.verdict_title = QLabel("Ready to Verify Speaker")
        self.verdict_title.setAlignment(Qt.AlignCenter)
        self.verdict_title.setStyleSheet("font-size: 25px; font-weight: 700; color: #F8FAFC;")
        result_layout.addWidget(self.verdict_title)

        self.verdict_sub = QLabel(
            "Evaluates vocal tract prosody, high-frequency spectral harmonics, and natural breathing cadence."
        )
        self.verdict_sub.setWordWrap(True)
        self.verdict_sub.setAlignment(Qt.AlignCenter)
        self.verdict_sub.setStyleSheet("font-size: 12.5px; color: #94A3B8;")
        result_layout.addWidget(self.verdict_sub)

        # Confidence Meters
        meters_box = QWidget()
        meters_layout = QGridLayout(meters_box)
        meters_layout.setContentsMargins(6, 4, 6, 4)
        meters_layout.setHorizontalSpacing(14)
        meters_layout.setVerticalSpacing(10)

        human_lbl = QLabel("Biological Human")
        human_lbl.setStyleSheet("font-size: 12.5px; font-weight: 600; color: #6EE7B7;")
        self.human_bar = QProgressBar()
        self.human_bar.setObjectName("HumanBar")
        self.human_bar.setTextVisible(False)
        self.human_bar.setRange(0, 1000)
        self.human_bar.setValue(0)
        self.human_pct_lbl = QLabel("0.00%")
        self.human_pct_lbl.setFixedWidth(64)
        self.human_pct_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.human_pct_lbl.setStyleSheet("font-size: 13px; font-weight: 700; color: #34D399;")

        ai_lbl = QLabel("Synthetic AI")
        ai_lbl.setStyleSheet("font-size: 12.5px; font-weight: 600; color: #FCA5A5;")
        self.ai_bar = QProgressBar()
        self.ai_bar.setObjectName("AIBar")
        self.ai_bar.setTextVisible(False)
        self.ai_bar.setRange(0, 1000)
        self.ai_bar.setValue(0)
        self.ai_pct_lbl = QLabel("0.00%")
        self.ai_pct_lbl.setFixedWidth(64)
        self.ai_pct_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.ai_pct_lbl.setStyleSheet("font-size: 13px; font-weight: 700; color: #F87171;")

        meters_layout.addWidget(human_lbl, 0, 0)
        meters_layout.addWidget(self.human_bar, 0, 1)
        meters_layout.addWidget(self.human_pct_lbl, 0, 2)
        meters_layout.addWidget(ai_lbl, 1, 0)
        meters_layout.addWidget(self.ai_bar, 1, 1)
        meters_layout.addWidget(self.ai_pct_lbl, 1, 2)
        result_layout.addWidget(meters_box)

        # Telemetry Strip
        stats_row = QHBoxLayout()
        stats_row.setSpacing(10)
        self.stat_speech = self._make_stat_box("ACTIVE SPEECH", "—")
        self.stat_windows = self._make_stat_box("SCAN WINDOWS", "—")
        self.stat_latency = self._make_stat_box("INFERENCE TIME", "—")
        self.stat_source = self._make_stat_box("INPUT SOURCE", "—")
        for box in (self.stat_speech, self.stat_windows, self.stat_latency, self.stat_source):
            stats_row.addWidget(box)
        result_layout.addLayout(stats_row)

        main_layout.addWidget(self.result_card, stretch=1)

        # 4. Privacy & Trust Footer
        footer_lbl = QLabel("100% On-Device Local Verification  ·  Zero Cloud Upload  ·  Auris Defence")
        footer_lbl.setAlignment(Qt.AlignCenter)
        footer_lbl.setStyleSheet("font-size: 11px; color: #64748B;")
        main_layout.addWidget(footer_lbl)

        self.setCentralWidget(root)

    def _make_stat_box(self, title: str, value: str) -> QFrame:
        box = QFrame()
        box.setObjectName("StatBox")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(2)

        t_lbl = QLabel(title)
        t_lbl.setAlignment(Qt.AlignCenter)
        t_lbl.setStyleSheet("font-size: 9.5px; font-weight: 700; color: #7DD3FC; letter-spacing: 0.7px;")

        v_lbl = QLabel(value)
        v_lbl.setObjectName("StatValue")
        v_lbl.setAlignment(Qt.AlignCenter)
        v_lbl.setStyleSheet("font-size: 12.5px; font-weight: 700; color: #F1F5F9;")

        lay.addWidget(t_lbl)
        lay.addWidget(v_lbl)
        return box

    def _set_stat_value(self, box: QFrame, text: str):
        lbl = box.findChild(QLabel, "StatValue")
        if lbl is not None:
            lbl.setText(text)

    def _repolish_card(self, obj_name: str):
        self.result_card.setObjectName(obj_name)
        self.result_card.style().unpolish(self.result_card)
        self.result_card.style().polish(self.result_card)

    def _init_onnx_session(self, model_path):
        available = ort.get_available_providers()
        if "QNNExecutionProvider" in available:
            try:
                sess = ort.InferenceSession(
                    model_path,
                    providers=["QNNExecutionProvider", "CPUExecutionProvider"],
                    provider_options=[{"backend_path": "QnnHtp.dll"}, {}],
                )
                return sess, "Snapdragon NPU"
            except Exception:
                pass
        sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        return sess, "Local CPU"

    def set_busy(self, busy: bool):
        self.upload_btn.setEnabled(not busy)
        self.mic_btn.setEnabled(not busy)
        self.progress.setVisible(busy)

    @Slot(bool)
    def on_recording_state(self, is_recording: bool):
        if is_recording:
            self.mic_btn.setText(f"● Recording ({LIVE_SCAN_SECONDS}s)...")
            self.mic_btn.setObjectName("LiveBtnRecording")
        else:
            self.mic_btn.setText(f"Live Voice Scan ({LIVE_SCAN_SECONDS}s)")
            self.mic_btn.setObjectName("LiveBtn")
        self.mic_btn.style().unpolish(self.mic_btn)
        self.mic_btn.style().polish(self.mic_btn)

    def start_worker(self, mode, file_path=None):
        self.set_busy(True)
        self._repolish_card("ResultCardIdle")
        self.verdict_pill.setText("SCANNING ACOUSTIC SIGNATURE")
        self.verdict_pill.setStyleSheet("color: #22D3EE; font-size: 11px; font-weight: 700; letter-spacing: 1.4px;")
        self.verdict_title.setText("Analyzing Voice Sample...")
        self.verdict_title.setStyleSheet("font-size: 24px; font-weight: 700; color: #F8FAFC;")
        self.verdict_sub.setText("Checking vocal harmonics, pitch transitions, and respiratory timing.")
        self.verdict_sub.setStyleSheet("font-size: 12.5px; color: #94A3B8;")

        self.worker = AnalysisWorker(
            mode=mode,
            session=self.session,
            provider_tag=self.provider_tag,
            vad=self.vad,
            file_path=file_path,
        )
        self.worker.status_update.connect(self.on_status)
        self.worker.recording_state.connect(self.on_recording_state)
        self.worker.result_ready.connect(self.on_result)
        self.worker.error_occurred.connect(self.on_error)
        self.worker.finished.connect(lambda: self.set_busy(False))
        self.worker.start()

    @Slot(str)
    def on_status(self, text):
        self.status_label.setText(text)

    @Slot(dict)
    def on_result(self, data: dict):
        state = data["state"]
        human_p = data["human_prob"]
        ai_p = data["ai_prob"]

        self.human_bar.setValue(int(round(human_p * 10)))
        self.ai_bar.setValue(int(round(ai_p * 10)))
        self.human_pct_lbl.setText(f"{human_p:.2f}%")
        self.ai_pct_lbl.setText(f"{ai_p:.2f}%")

        if state == "human":
            self._repolish_card("ResultCardHuman")
            self.verdict_pill.setText("✓  AUTHENTICITY VERIFIED")
            self.verdict_pill.setStyleSheet("color: #34D399; font-size: 11px; font-weight: 700; letter-spacing: 1.4px;")
            self.verdict_title.setText(data["verdict"])
            self.verdict_title.setStyleSheet("font-size: 26px; font-weight: 800; color: #10B981;")
            self.verdict_sub.setStyleSheet("font-size: 12.5px; color: #A7F3D0;")
        elif state == "ai":
            self._repolish_card("ResultCardAI")
            self.verdict_pill.setText("⚠  SYNTHETIC VOICE ALERT")
            self.verdict_pill.setStyleSheet("color: #F87171; font-size: 11px; font-weight: 700; letter-spacing: 1.4px;")
            self.verdict_title.setText(data["verdict"])
            self.verdict_title.setStyleSheet("font-size: 26px; font-weight: 800; color: #EF4444;")
            self.verdict_sub.setStyleSheet("font-size: 12.5px; color: #FECACA;")
        else:
            self._repolish_card("ResultCardWarn")
            self.verdict_pill.setText("•  VERIFICATION NOTICE")
            self.verdict_pill.setStyleSheet("color: #FBBF24; font-size: 11px; font-weight: 700; letter-spacing: 1.4px;")
            self.verdict_title.setText(data["verdict"])
            self.verdict_title.setStyleSheet("font-size: 26px; font-weight: 800; color: #F59E0B;")
            self.verdict_sub.setStyleSheet("font-size: 12.5px; color: #FDE68A;")

        self.verdict_sub.setText(data["subtitle"])

        src_short = data["source"]
        if len(src_short) > 16:
            src_short = src_short[:14] + "…"

        self._set_stat_value(self.stat_speech, f"{data['speech_sec']:.1f}s")
        self._set_stat_value(
            self.stat_windows,
            f"{data['windows']} ({data['range_str']})" if data["windows"] > 0 else "0",
        )
        self._set_stat_value(
            self.stat_latency,
            f"{data['latency_ms']:.0f} ms" if data["latency_ms"] > 0 else "—",
        )
        self._set_stat_value(self.stat_source, src_short)

    @Slot(str)
    def on_error(self, err):
        self.status_label.setText("Audio analysis encountered an issue.")
        self._repolish_card("ResultCardWarn")
        self.verdict_pill.setText("SYSTEM NOTICE")
        self.verdict_title.setText("Unable to Process Audio")
        self.verdict_title.setStyleSheet("font-size: 22px; font-weight: 700; color: #F59E0B;")
        self.verdict_sub.setText(err)

    def select_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Audio File for Verification",
            "",
            "Audio Files (*.m4a *.mp3 *.wav *.flac *.ogg *.aac *.mp4);;All Files (*.*)",
        )
        if file_path:
            self.start_worker(mode="file", file_path=file_path)

    def record_live_audio(self):
        self.start_worker(mode="mic")


if __name__ == "__main__":
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("aurisdefence.voice.forensics.v5")
        except Exception:
            pass
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = AurisDefenceGUI()
    window.show()
    sys.exit(app.exec())