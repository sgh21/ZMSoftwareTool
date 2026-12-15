"""宽带速度数据供离线主轴评估与频带基线使用。"""

from collections import deque

import numpy as np

from core.algorithms.spindle_band_diagnosis import (
    CHANNELS, SUMMARY_WINDOWS, WIDEBAND_LIMITS, WIDEBAND_RATE, empty_result, steady_speed, velocity_spectrum,
)


def create_wideband_dataset(group, count):
    group.file.attrs["diagnostic_sample_rate_hz"] = WIDEBAND_RATE
    group.file.attrs["diagnostic_frequency_band_hz"] = WIDEBAND_LIMITS
    shape = (count, len(CHANNELS), 10 * WIDEBAND_RATE)
    return group.create_dataset("diagnostic_velocity", shape=shape, dtype="float32",
                                chunks=(1, *shape[1:]), compression="lzf")


def band_context(metadata):
    return {"speed_rpm": metadata.get("speed_rpm"), "operation": metadata.get("operation"),
            "condition": metadata.get("condition", {}),
            "source": "simulation" if metadata.get("source_type") == "simulation" else "acquisition"}


def _frames(path, run, analyzer):
    import h5py

    channels = run["metadata"]["velocity_channels"]
    channel_order = [channels.index(channel) for channel in CHANNELS]
    times = run["telemetry"]["time_s"]
    valid = np.flatnonzero(np.isfinite(times))
    order = valid[np.argsort(times[valid])]
    times, speed = times[order], run["telemetry"]["actual_speed_rpm"][order]
    positive_steps = np.diff(times)
    positive_steps = positive_steps[positive_steps > 0]
    interval = float(np.median(positive_steps)) if positive_steps.size else .1
    stale_after = max(.5, 3 * interval)
    with h5py.File(path, "r") as stream:
        dataset = stream["windows_10s/diagnostic_velocity"]
        for chunk, start in zip(dataset, run["start_time_s"]):
            for second, window in enumerate(np.split(chunk[channel_order], 10, axis=1), 1):
                end = float(start + second)
                steady = steady_speed(times, speed, end, analyzer.settings["target_rpm"],
                                      analyzer.settings["speed_tolerance_rpm"], stale_after)
                frequency, amplitude = velocity_spectrum(window, WIDEBAND_RATE)
                yield end, steady, frequency, amplitude


def normal_windows(path, run, analyzer):
    frames = deque(maxlen=SUMMARY_WINDOWS)
    windows = []
    last_time = None
    for end, steady, frequency, amplitude in _frames(path, run, analyzer):
        if not steady or last_time is None or not np.isclose(end - last_time, 1, atol=.005):
            frames.clear()
        last_time = end
        if steady:
            features = analyzer.extract(frequency, amplitude)
            if not np.isfinite(features).all() or np.any(features <= 0):
                frames.clear()
                continue
            frames.append(features)
            if len(frames) == SUMMARY_WINDOWS:
                windows.append(np.median(frames, axis=0))
    return np.asarray(windows)


def evaluate_bands(path, run, analyzer, reference):
    if not run.get("diagnostic_wideband"):
        coverage = sum(band["high_hz"] <= 900 for band in analyzer.bands)
        message = f"旧速度数据完整覆盖 {coverage}/{len(analyzer.bands)} 条，需要 10–2048 Hz 宽带速度"
        return empty_result("limited", coverage, message, "频带覆盖不足"), None

    best = empty_result("baseline", len(analyzer.bands), "请从同工况正常采集建立频带基线", "待建立基线")
    monitor = analyzer.monitor(reference) if reference else None
    selected_spectrum = None
    summed_spectrum = None
    spectrum_count = 0
    rank = {"suspected": 4, "untyped": 4, "broadband": 3, "normal": 2, "watch": 1, "waiting": 0, "unstable": -1}
    best_key = (-3, 0)
    for end, steady, frequency, amplitude in _frames(path, run, analyzer):
        if np.isfinite(amplitude).all():
            summed_spectrum = amplitude.copy() if summed_spectrum is None else summed_spectrum + amplitude
            spectrum_count += 1
        if monitor is None:
            continue
        output = monitor.push(end, analyzer.extract(frequency, amplitude), steady)
        max_score = max((item["score"] for item in output["scores"].values()), default=0)
        key = (rank.get(output["status"], -2), max_score)
        if key >= best_key:
            best, best_key = output, key
            selected_spectrum = amplitude if output["alarm_count"] else None
    best["reference_id"] = reference["id"] if reference else None
    spectrum = None
    if spectrum_count:
        values = summed_spectrum / spectrum_count if selected_spectrum is None else selected_spectrum
        spectrum = {"frequency_hz": frequency.tolist(), "channels": list(CHANNELS),
                    "amplitude_mm_s": values.tolist()}
    return best, spectrum
