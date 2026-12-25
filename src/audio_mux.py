from pathlib import Path
import subprocess
import wave
import imageio_ffmpeg
import numpy as np


def generate_chime_wav(wav_path: Path, seconds: int = 12, sample_rate: int = 44100) -> Path:
    """Generates a gentle, royalty-free holiday bell progression if no MP3/WAV is provided."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    notes = [
        (659.25, 0.0, 0.7), (659.25, 0.8, 0.7), (659.25, 1.6, 1.2),
        (659.25, 3.0, 0.7), (659.25, 3.8, 0.7), (659.25, 4.6, 1.2),
        (659.25, 6.0, 0.7), (783.99, 6.8, 0.7), (523.25, 7.6, 0.8),
        (587.33, 8.4, 0.7), (659.25, 9.2, 2.4),
    ]
    t = np.linspace(0, seconds, int(seconds * sample_rate), endpoint=False)
    signal = np.zeros_like(t, dtype=np.float64)

    for freq, start, dur in notes:
        mask = (t >= start) & (t < start + dur)
        local = t[mask] - start
        env = np.exp(-3.2 * local) * (1.0 - np.exp(-40.0 * local))
        tone = (
            0.65 * np.sin(2 * np.pi * freq * local)
            + 0.25 * np.sin(2 * np.pi * freq * 2.0 * local)
            + 0.10 * np.sin(2 * np.pi * freq * 3.0 * local)
        )
        signal[mask] += tone * env

    signal = np.tanh(signal * 0.6) * 0.35
    pcm = (signal * 32767).astype(np.int16)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return wav_path


def mux_audio(video_path: Path, audio_path: Path, out_path: Path) -> Path:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i", str(video_path),
        "-i", str(audio_path),
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    return out_path