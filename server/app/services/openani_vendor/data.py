"""Audio feature extraction, turn state segmentation, and root-frame utilities for OpenANI-1 inference."""
import wave
from math import gcd

import numpy as np
import torch
from scipy.signal import resample_poly

from . import features
from .model import MEL_BINS, PAUSE, SPEAKING, TAIL

RATE, HOP, FFT = 24000, 400, 1024   # 60 mel frames per second: two per pose frame
MEL_BEFORE = 28                      # mel frames before the window start; MEL_FRAMES - 28 - 24 = 20 ahead
STYLES, DEFAULT_STYLE, UNKNOWN_STYLE = 84, 18, 83
# The root command (inspired by ANI-2 as a behavioral reference): the way from where she stands to a target place
# divided by 2.4 s (m/s to her side and ahead of her), the heading still to turn over 2.4 s (rad/s), and whether she
# is to move and to turn. Zero while she is close enough: farther than 0.7 m she is told to move until within 0.6 m,
# more than 25 degrees off she is told to turn until within 15.
COMMAND_SCALE = (2.0, 2.0, 3.0, 1.0, 1.0)
COMMAND_LIMIT = (0.5, 0.5, 0.227)


def root_command(x, z, yaw, goal, moving, turning):
    """Unscaled command for a pose at (x, z) facing `yaw` and a goal (x, z, yaw)."""
    dx, dz = goal[0] - x, goal[1] - z
    turn = np.arctan2(np.sin(goal[2] - yaw), np.cos(goal[2] - yaw))
    way = np.stack((dx * np.cos(yaw) - dz * np.sin(yaw), dx * np.sin(yaw) + dz * np.cos(yaw), turn), -1) / 2.4
    way = np.clip(way, -np.array(COMMAND_LIMIT), COMMAND_LIMIT) * np.stack((moving, moving, turning), -1)
    return np.concatenate((way, np.stack((moving, turning), -1)), -1).astype(np.float32)


def relative(x, z, yaw, gx, gz, heading):
    """A pose (x, z, yaw) seen from a goal (gx, gz, heading)."""
    dx, dz = x - gx, z - gz
    return dx * np.cos(heading) - dz * np.sin(heading), dx * np.sin(heading) + dz * np.cos(heading), yaw - heading


def mel_basis():
    def hz(m):
        return 700 * (10 ** (m / 2595) - 1)
    edges = hz(np.linspace(2595 * np.log10(1 + 50 / 700), 2595 * np.log10(1 + 11000 / 700), MEL_BINS + 2))
    bins = np.fft.rfftfreq(FFT, 1 / RATE)
    lower = (bins[None] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    upper = (edges[2:, None] - bins[None]) / (edges[2:] - edges[1:-1])[:, None]
    return np.clip(np.minimum(lower, upper), 0, None).astype(np.float32)


BASIS = mel_basis()


def read_wav(path):
    with wave.open(str(path)) as wav:
        if wav.getsampwidth() != 2:
            raise ValueError(f"{path}: expected PCM16")
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float32) / 32768
        if wav.getnchannels() > 1:
            pcm = pcm.reshape(-1, wav.getnchannels()).mean(1)
        rate = wav.getframerate()
    if rate != RATE:
        divisor = gcd(rate, RATE)
        pcm = resample_poly(pcm, RATE // divisor, rate // divisor).astype(np.float32)
    return pcm


def log_mel(pcm, frames):
    """[samples] -> [frames*2, MEL_BINS] log-mel aligned so mel frame 2i starts with pose frame i."""
    need = frames * 2 * HOP + FFT
    pcm = np.pad(pcm[:need], (0, max(0, need - len(pcm))))
    spectrum = torch.stft(torch.from_numpy(pcm), FFT, HOP, window=torch.hann_window(FFT), center=False,
                          return_complex=True).abs().numpy()[:, :frames * 2]
    return np.log(np.maximum(BASIS @ spectrum, 1e-5)).T.astype(np.float32)


def turn_states(pcm, frames):
    """Per pose frame: SPEAKING, PAUSE (silence with speech still to come) or TAIL (after the last sound)."""
    step = RATE // features.FPS
    pcm = np.pad(pcm[:frames * step], (0, max(0, frames * step - len(pcm))))
    level = np.sqrt((pcm.reshape(frames, step) ** 2).mean(1))
    voiced = level > max(0.004, 0.08 * np.percentile(level, 95))
    quiet, start = ~voiced, None
    for index in range(frames + 1):
        if index < frames and quiet[index]:
            start = index if start is None else start
        elif start is not None:
            if index - start < 6:
                quiet[start:index] = False
            start = None
    state = np.where(quiet, PAUSE, SPEAKING).astype(np.int64)
    last = np.flatnonzero(~quiet)
    end = int(last[-1]) + 1 if len(last) else 0
    state[end:] = TAIL
    return state, end
