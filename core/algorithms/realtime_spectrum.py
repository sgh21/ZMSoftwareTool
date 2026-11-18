"""三通道原始加速度的滑动窗速度幅值谱，独立于时域显示降采样。"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.signal.windows import hann


@dataclass(frozen=True)
class SpectrumSettings:
    window_s: float = 1.0
    refresh_s: float = 0.2
    min_hz: float = 10.0
    max_hz: float = 900.0


@dataclass(frozen=True)
class SpectrumFrame:
    end_sample: int
    amplitude_mm_s: np.ndarray
    compute_ms: float


class StreamingVelocitySpectrum:
    """固定原始样本缓存；满窗后按采样序号更新，返回本块最新到期频谱。

    输出为单边峰值幅值（mm/s），不是 RMS 或功率谱密度。
    end_sample 是窗口右端的开区间样本索引。
    """

    def __init__(self, sample_rate_hz: float, settings: SpectrumSettings = SpectrumSettings()):
        parameters = (sample_rate_hz, settings.window_s, settings.refresh_s,
                      settings.min_hz, settings.max_hz)
        if not all(np.isfinite(value) and value > 0 for value in parameters):
            raise ValueError("频谱采样率、窗口、刷新周期及频率必须为有限正数")
        if settings.max_hz < settings.min_hz:
            raise ValueError("频谱频率上限不能小于下限")
        self.window_samples = round(sample_rate_hz * settings.window_s)
        self.hop_samples = round(sample_rate_hz * settings.refresh_s)
        if self.window_samples < 2 or self.hop_samples < 1:
            raise ValueError("频谱窗口至少需要两个样本，刷新步长至少一个样本")
        frequency = np.fft.rfftfreq(self.window_samples, 1 / sample_rate_hz)
        self._selected = np.flatnonzero((frequency >= settings.min_hz) & (frequency <= settings.max_hz))
        if not self._selected.size:
            raise ValueError("当前采样率与窗口下的频谱分析范围没有有效频点")
        self.frequency_hz = frequency[self._selected]
        self._window = hann(self.window_samples, sym=False)
        self._scale = 2 / (self._window.sum() * 2 * np.pi * self.frequency_hz)
        if self.window_samples % 2 == 0:
            self._scale[self._selected == self.window_samples // 2] *= 0.5
        self._buffer = np.empty((3, self.window_samples), dtype=np.float64)
        self._write_index = 0
        self._samples_seen = 0
        self._next_end = self.window_samples

    def process(self, raw_g: np.ndarray) -> SpectrumFrame | None:
        values = np.asarray(raw_g, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] != 3 or not np.isfinite(values).all():
            raise ValueError("频谱输入必须是有限的三通道加速度数组 [3, N]，单位 g")
        end_sample = self._samples_seen + values.shape[1]
        if end_sample < self._next_end:
            self._append(values)
            return None
        # 大块输入只计算最后一个到期窗口，避免积压过时的显示结果。
        latest_end = self._next_end + (end_sample - self._next_end) // self.hop_samples * self.hop_samples
        split = latest_end - self._samples_seen
        self._append(values[:, :split])
        started = perf_counter()
        samples = (self._buffer if self._write_index == 0 else
                   np.concatenate((self._buffer[:, self._write_index:],
                                   self._buffer[:, :self._write_index]), axis=1))
        acceleration = (samples - samples.mean(axis=1, keepdims=True)) * 9806.65
        spectrum = np.fft.rfft(acceleration * self._window, axis=1)
        amplitude = np.abs(spectrum[:, self._selected]) * self._scale
        frame = SpectrumFrame(latest_end, amplitude, (perf_counter() - started) * 1000)
        self._next_end = latest_end + self.hop_samples
        self._append(values[:, split:])
        return frame

    def _append(self, values: np.ndarray) -> None:
        count = values.shape[1]
        self._samples_seen += count
        if count >= self.window_samples:
            self._buffer[:] = values[:, -self.window_samples:]
            self._write_index = 0
            return
        first = min(count, self.window_samples - self._write_index)
        self._buffer[:, self._write_index:self._write_index + first] = values[:, :first]
        self._buffer[:, :count - first] = values[:, first:]
        self._write_index = (self._write_index + count) % self.window_samples
