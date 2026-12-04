"""Tests for voiceclonnx.audio.resample."""

import numpy as np

from voiceclonnx.audio import resample


def _tone(freq, sr, amp=0.42, seconds=1.0):
    t = np.arange(int(sr * seconds)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def test_tone_above_new_nyquist_is_removed():
    out = resample(_tone(11000, 48000), 48000, 16000)
    assert _rms(out) < 0.01


def test_tone_below_new_nyquist_is_kept():
    x = _tone(1000, 48000)
    out = resample(x, 48000, 16000)
    assert out.dtype == np.float32
    assert abs(_rms(out) - _rms(x)) < 0.02 * _rms(x)
    spectrum = np.abs(np.fft.rfft(out))
    assert abs(int(np.argmax(spectrum)) * 16000 / len(out) - 1000) <= 16000 / len(out)


def test_output_length_rule():
    for sr in (48000, 44100):
        out = resample(np.zeros(sr, dtype=np.float32), sr, 16000)
        assert len(out) == 16000
    assert len(resample(np.zeros(1001, dtype=np.float32), 48000, 16000)) == 334
    assert len(resample(np.zeros(1000, dtype=np.float32), 44100, 16000)) == 363


def test_same_rate_is_unchanged():
    x = _tone(440, 16000)
    np.testing.assert_array_equal(resample(x, 16000, 16000), x)
