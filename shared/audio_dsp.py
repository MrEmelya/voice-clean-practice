"""Speech denoising models and DSP post-processing extracted from the research notebook."""

from dataclasses import dataclass
import logging
from pathlib import Path
import shutil
import time
from typing import Dict, Optional, Tuple
import wave

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

TARGET_SR = 16000
N_FFT = 512
HOP_LENGTH = 256
TIME_FRAMES = 187


class SimpleUNet(nn.Module):
    """Convolutional U-Net operating on log-magnitude STFT spectrograms (257 x 187)."""

    def __init__(self, in_ch: int = 1, out_ch: int = 1) -> None:
        super().__init__()
        self.enc1 = self._block(in_ch, 16)
        self.enc2 = self._block(16, 32)
        self.enc3 = self._block(32, 64)
        self.enc4 = self._block(64, 128)
        self.bottleneck = self._block(128, 256)
        self.dec4 = self._block(256 + 128, 128)
        self.dec3 = self._block(128 + 64, 64)
        self.dec2 = self._block(64 + 32, 32)
        self.dec1 = self._block(32 + 16, 16)
        self.final = nn.Conv2d(16, out_ch, kernel_size=1)

    @staticmethod
    def _block(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2))
        b = self.bottleneck(F.max_pool2d(e4, 2))
        d4 = self.dec4(torch.cat([F.interpolate(b, size=e4.shape[2:]), e4], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4, size=e3.shape[2:]), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[2:]), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[2:]), e1], dim=1))
        return self.final(d1)


@dataclass(frozen=True)
class DenoiseOutcome:
    """Output artifact paths and computed metrics for a processed audio file."""

    output_path: Path
    processing_time_ms: float
    duration_sec: float
    sample_rate: int
    pesq: Optional[float] = None
    stoi: Optional[float] = None
    si_snr_db: Optional[float] = None


def load_wav_mono(path: Path, target_sr: int = TARGET_SR) -> Tuple[np.ndarray, int]:
    """Load a WAV file as a float32 mono numpy array resampled to target_sr."""
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    try:
        import librosa

        audio, sr = librosa.load(str(path), sr=target_sr, mono=True)
        return audio.astype(np.float32), int(sr)
    except ImportError:
        with wave.open(str(path), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())

        if sampwidth == 2:
            arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 4:
            arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

        if n_channels > 1:
            arr = arr.reshape(-1, n_channels).mean(axis=1)

        if sr != target_sr and len(arr) > 0:
            new_len = max(1, int(round(len(arr) * target_sr / sr)))
            arr = np.interp(
                np.linspace(0.0, len(arr) - 1, new_len),
                np.arange(len(arr)),
                arr,
            ).astype(np.float32)
            sr = target_sr
        return arr, sr


def save_wav_mono(path: Path, audio: np.ndarray, sr: int = TARGET_SR) -> None:
    """Save a float32 mono signal to WAV, clipping to [-1.0, 1.0]."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0).astype(np.float32)
    try:
        import soundfile as sf

        sf.write(str(path), clipped, sr)
    except ImportError:
        pcm = (clipped * 32767.0).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())


def _stft(audio: np.ndarray, n_fft: int = N_FFT, hop_length: int = HOP_LENGTH) -> np.ndarray:
    tensor = torch.from_numpy(audio.astype(np.float32))
    window = torch.hann_window(n_fft)
    spec = torch.stft(
        tensor,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        return_complex=True,
    )
    return spec.numpy()


def _istft(
    spec: np.ndarray,
    hop_length: int = HOP_LENGTH,
    n_fft: int = N_FFT,
    length: Optional[int] = None,
) -> np.ndarray:
    tensor = torch.from_numpy(spec.astype(np.complex64))
    window = torch.hann_window(n_fft)
    audio = torch.istft(
        tensor,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        length=length,
    )
    return audio.numpy().astype(np.float32)


_UNET_CACHE: Dict[str, SimpleUNet] = {}


def _get_unet_model(weights_path: Path, device: torch.device) -> Optional[SimpleUNet]:
    cache_key = f"{weights_path}:{device}"
    if cache_key in _UNET_CACHE:
        return _UNET_CACHE[cache_key]
    if not weights_path.exists():
        return None
    model = SimpleUNet()
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    _UNET_CACHE[cache_key] = model
    return model


def process_unet(
    input_path: Path,
    output_path: Path,
    weights_path: Path,
) -> None:
    """Denoise speech with SimpleUNet using overlapping 3-second segments and global normalization."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _get_unet_model(weights_path, device)
    if model is None:
        logger.warning(
            "U-Net checkpoint %s not found; falling back to spectral gating",
            weights_path,
        )
        process_noisereduce(input_path, output_path)
        return

    audio, sr = load_wav_mono(input_path, target_sr=TARGET_SR)
    if len(audio) == 0:
        save_wav_mono(output_path, audio, sr)
        return

    segment_samples = TIME_FRAMES * HOP_LENGTH
    full_spec_log = np.log1p(np.abs(_stft(audio)))
    global_mean = float(np.mean(full_spec_log))
    global_std = float(np.std(full_spec_log) + 1e-8)

    overlap = segment_samples // 2
    segments = []
    start = 0
    while start < len(audio):
        seg = audio[start : start + segment_samples]
        if len(seg) < segment_samples:
            seg = np.pad(seg, (0, segment_samples - len(seg)))
        segments.append((start, seg))
        if start + segment_samples >= len(audio):
            break
        start += overlap

    output = np.zeros(len(audio), dtype=np.float32)
    weight = np.zeros(len(audio), dtype=np.float32)

    for seg_start, seg in segments:
        complex_stft = _stft(seg)
        spec_log = np.log1p(np.abs(complex_stft))
        spec_norm = (spec_log - global_mean) / global_std

        orig_frames = spec_norm.shape[1]
        if orig_frames > TIME_FRAMES:
            spec_norm_fixed = spec_norm[:, :TIME_FRAMES]
        elif orig_frames < TIME_FRAMES:
            spec_norm_fixed = np.pad(
                spec_norm, ((0, 0), (0, TIME_FRAMES - orig_frames)), mode="constant"
            )
        else:
            spec_norm_fixed = spec_norm

        inp = torch.from_numpy(spec_norm_fixed).float().unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(inp).squeeze().cpu().numpy()

        pred = pred * global_std + global_mean
        pred_mag = np.maximum(np.expm1(pred), 0.0)
        usable_frames = min(orig_frames, pred_mag.shape[1])
        phase = np.angle(complex_stft[:, :usable_frames])
        reconstructed = _istft(
            pred_mag[:, :usable_frames] * np.exp(1j * phase), length=len(seg)
        )

        end = min(seg_start + len(reconstructed), len(audio))
        seg_len = end - seg_start
        output[seg_start:end] += reconstructed[:seg_len]
        weight[seg_start:end] += 1.0

    output /= np.maximum(weight, 1e-6)
    save_wav_mono(output_path, output, sr)


def process_rnnoise(input_path: Path, output_path: Path) -> None:
    """Denoise speech using RNNoise (chunked 480-sample frames) with safe fallback."""
    audio, sr = load_wav_mono(input_path, target_sr=TARGET_SR)
    try:
        from pyrnnoise import RNNoise

        denoiser = RNNoise(sample_rate=TARGET_SR)
        if hasattr(denoiser, "denoise"):
            denoised = denoiser.denoise(audio.astype(np.float32))
            if denoised.ndim > 1:
                denoised = denoised.flatten()
        else:
            denoised = np.zeros_like(audio)
            chunk_size = 480
            for i in range(0, len(audio), chunk_size):
                chunk = audio[i : i + chunk_size]
                padded = (
                    np.pad(chunk, (0, chunk_size - len(chunk)))
                    if len(chunk) < chunk_size
                    else chunk
                )
                result = np.asarray(denoiser.denoise_chunk(padded.astype(np.float32)))
                if result.ndim > 1:
                    result = result.flatten()
                denoised[i : i + len(chunk)] = result[: len(chunk)]
        save_wav_mono(output_path, denoised, sr)
    except Exception as exc:
        logger.warning("RNNoise unavailable or failed (%s); applying spectral fallback", exc)
        process_noisereduce(input_path, output_path)


def process_noisereduce(
    input_path: Path, output_path: Path, prop_decrease: float = 0.8
) -> None:
    """Denoise speech via adaptive spectral subtraction (noisereduce or STFT gating)."""
    audio, sr = load_wav_mono(input_path, target_sr=TARGET_SR)
    if len(audio) == 0:
        save_wav_mono(output_path, audio, sr)
        return

    try:
        import noisereduce as nr

        noise_len = min(len(audio), int(0.5 * sr))
        if noise_len < int(0.1 * sr):
            noise_len = min(len(audio), int(0.2 * sr))
        reduced = nr.reduce_noise(
            y=audio,
            sr=sr,
            y_noise=audio[: max(1, noise_len)],
            prop_decrease=prop_decrease,
        )
        save_wav_mono(output_path, reduced, sr)
    except ImportError:
        # Pure torch/numpy spectral subtraction fallback when noisereduce is not installed
        spec = _stft(audio)
        mag = np.abs(spec)
        phase = np.angle(spec)
        noise_frames = max(1, min(mag.shape[1], int(0.5 * sr / HOP_LENGTH)))
        noise_profile = np.mean(mag[:, :noise_frames], axis=1, keepdims=True)
        cleaned_mag = np.maximum(mag - prop_decrease * noise_profile, 0.05 * mag)
        cleaned = _istft(cleaned_mag * np.exp(1j * phase), length=len(audio))
        save_wav_mono(output_path, cleaned, sr)


def apply_deesser(
    input_path: Path, output_path: Path, threshold: float = 0.3
) -> None:
    """Attenuate excessive high-frequency sibilance (2-10 kHz band)."""
    try:
        audio, sr = load_wav_mono(input_path, target_sr=TARGET_SR)
        if len(audio) == 0:
            save_wav_mono(output_path, audio, sr)
            return
        spec = _stft(audio)
        mag = np.abs(spec)
        phase = np.angle(spec)
        freqs = np.fft.rfftfreq(N_FFT, d=1.0 / sr)
        band_idx = (freqs >= 2000) & (freqs <= 10000)
        energy = np.sum(mag[band_idx, :], axis=0)
        max_energy = float(np.max(energy)) if energy.size > 0 else 0.0
        gain = np.ones_like(mag)
        if max_energy > 0.0:
            mask = energy > threshold * max_energy
            gain[:, mask] = 0.5
        audio_out = _istft(mag * gain * np.exp(1j * phase), length=len(audio))
        save_wav_mono(output_path, audio_out, sr)
    except Exception as exc:
        logger.warning("De-esser failed (%s); copying unmodified audio", exc)
        if input_path != output_path:
            shutil.copy2(input_path, output_path)


def compute_metrics(
    clean_path: Path, enhanced_path: Path, sr: int = TARGET_SR
) -> Tuple[Optional[float], Optional[float], float]:
    """Compute PESQ, STOI (when installed) and SI-SNR (dB) against a clean reference."""
    clean, _ = load_wav_mono(clean_path, target_sr=sr)
    enhanced, _ = load_wav_mono(enhanced_path, target_sr=sr)
    min_len = min(len(clean), len(enhanced))
    clean = clean[:min_len]
    enhanced = enhanced[:min_len]

    if min_len == 0:
        return None, None, -100.0

    noise = enhanced - clean
    si_snr = float(
        10.0 * np.log10((np.sum(clean**2) + 1e-8) / (np.sum(noise**2) + 1e-8))
    )

    pesq_val: Optional[float] = None
    stoi_val: Optional[float] = None
    try:
        from pesq import pesq

        pesq_val = float(pesq(sr, clean, enhanced, "wb"))
    except Exception:
        pass
    try:
        from pystoi import stoi

        stoi_val = float(stoi(clean, enhanced, sr, extended=False))
    except Exception:
        pass

    return pesq_val, stoi_val, si_snr


def run_denoising_pipeline(
    input_path: Path,
    output_path: Path,
    model_name: str,
    unet_weights_path: Path,
    apply_deesser_flag: bool = True,
    deesser_threshold: float = 0.3,
    reference_clean_path: Optional[Path] = None,
) -> DenoiseOutcome:
    """Execute the full selected denoising pipeline and collect latency & quality metrics."""
    started = time.perf_counter()
    temp_path = output_path.with_suffix(".raw.wav")

    if model_name == "unet":
        process_unet(input_path, temp_path, unet_weights_path)
    elif model_name == "rnnoise":
        process_rnnoise(input_path, temp_path)
    elif model_name == "noisereduce":
        process_noisereduce(input_path, temp_path)
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    if apply_deesser_flag:
        apply_deesser(temp_path, output_path, threshold=deesser_threshold)
        temp_path.unlink(missing_ok=True)
    else:
        shutil.move(str(temp_path), str(output_path))

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    audio, sr = load_wav_mono(output_path, target_sr=TARGET_SR)
    duration_sec = float(len(audio) / sr) if sr > 0 else 0.0

    pesq_val = None
    stoi_val = None
    si_snr_db = None
    if reference_clean_path is not None and reference_clean_path.exists():
        pesq_val, stoi_val, si_snr_db = compute_metrics(
            reference_clean_path, output_path, sr=sr
        )

    return DenoiseOutcome(
        output_path=output_path,
        processing_time_ms=round(elapsed_ms, 2),
        duration_sec=round(duration_sec, 3),
        sample_rate=sr,
        pesq=pesq_val,
        stoi=stoi_val,
        si_snr_db=round(si_snr_db, 3) if si_snr_db is not None else None,
    )
