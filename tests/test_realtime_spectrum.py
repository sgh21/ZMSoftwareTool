"""实时速度幅值谱的单位、窗口边界与固定缓存回归。"""

import numpy as np
import pytest

from core.algorithms.realtime_spectrum import SpectrumSettings, StreamingVelocitySpectrum


def test_three_channel_peak_amplitude_and_dc_removal():
    rate = 25600
    time_s = np.arange(rate) / rate
    frequencies = np.array([100, 250, 800])
    peaks_g = np.array([0.01, 0.02, 0.03])
    raw = peaks_g[:, None] * np.sin(2 * np.pi * frequencies[:, None] * time_s)
    offsets = np.array([0.7, -0.2, 0.1])[:, None]
    analyzer = StreamingVelocitySpectrum(rate)
    frame = analyzer.process(raw + offsets)
    assert frame.end_sample == rate
    assert frame.amplitude_mm_s.shape == (3, 891)
    np.testing.assert_array_equal(analyzer.frequency_hz[np.argmax(frame.amplitude_mm_s, axis=1)], frequencies)
    for channel, frequency in enumerate(frequencies):
        expected = peaks_g[channel] * 9806.65 / (2 * np.pi * frequency)
        actual = frame.amplitude_mm_s[channel, analyzer.frequency_hz == frequency].item()
        assert actual == pytest.approx(expected, rel=1e-11)
    without_dc = StreamingVelocitySpectrum(rate).process(raw)
    np.testing.assert_allclose(frame.amplitude_mm_s, without_dc.amplitude_mm_s, atol=1e-13)
    assert frame.compute_ms >= 0


@pytest.mark.parametrize("window_s, refresh_s", [(0.5, 0.13), (1.0, 0.2), (2.0, 0.3), (0.5, 0.7)])
def test_arbitrary_chunks_preserve_window_and_hop_boundaries(window_s, refresh_s):
    rate = 2000
    settings = SpectrumSettings(window_s, refresh_s)
    analyzer = StreamingVelocitySpectrum(rate, settings)
    raw = np.random.default_rng(5).normal(size=(3, rate * 5 + 73))
    buffer = analyzer._buffer
    end_sample = 0
    seen_frames = []
    for count in (17, 23, 1201, 59, 3200, 1, 837, raw.shape[1]):
        block = raw[:, end_sample:end_sample + count]
        end_sample += block.shape[1]
        frame = analyzer.process(block)
        if frame is None:
            continue
        expected_end = analyzer.window_samples + (
            (end_sample - analyzer.window_samples) // analyzer.hop_samples * analyzer.hop_samples
        )
        assert frame.end_sample == expected_end
        reference = StreamingVelocitySpectrum(rate, settings).process(
            raw[:, expected_end - analyzer.window_samples:expected_end]
        )
        np.testing.assert_allclose(frame.amplitude_mm_s, reference.amplitude_mm_s, rtol=1e-13, atol=1e-13)
        seen_frames.append(frame.end_sample)
    assert len(seen_frames) >= 3
    assert seen_frames == sorted(set(seen_frames))
    assert analyzer._buffer is buffer
    assert buffer.shape == (3, round(rate * window_s))
    assert buffer.nbytes == 3 * round(rate * window_s) * 8
    assert np.diff(analyzer.frequency_hz)[0] == pytest.approx(1 / window_s)


def test_no_partial_window_and_first_refresh_time():
    analyzer = StreamingVelocitySpectrum(25600)
    assert analyzer.process(np.zeros((3, 0))) is None
    assert analyzer.process(np.zeros((3, 25599))) is None
    first = analyzer.process(np.zeros((3, 1)))
    assert first.end_sample == 25600
    np.testing.assert_array_equal(first.amplitude_mm_s, 0)
    assert analyzer.process(np.zeros((3, 5119))) is None
    assert analyzer.process(np.zeros((3, 1))).end_sample == 30720


def test_nyquist_amplitude_is_not_doubled():
    rate = 1000
    analyzer = StreamingVelocitySpectrum(rate, SpectrumSettings(max_hz=500))
    raw = np.tile(0.02 * (-1.0) ** np.arange(rate), (3, 1))
    frame = analyzer.process(raw)
    np.testing.assert_allclose(frame.amplitude_mm_s[:, -1], 0.02 * 9806.65 / (2 * np.pi * 500), rtol=1e-12)


@pytest.mark.parametrize("settings", [SpectrumSettings(window_s=0), SpectrumSettings(refresh_s=float("nan")),
                                     SpectrumSettings(min_hz=0), SpectrumSettings(min_hz=901, max_hz=900)])
def test_invalid_settings(settings):
    with pytest.raises(ValueError):
        StreamingVelocitySpectrum(25600, settings)


def test_invalid_input_does_not_advance_stream():
    analyzer = StreamingVelocitySpectrum(1000)
    for raw in (np.zeros((2, 100)), np.full((3, 100), np.nan)):
        with pytest.raises(ValueError):
            analyzer.process(raw)
    assert analyzer.process(np.zeros((3, 1000))).end_sample == 1000
