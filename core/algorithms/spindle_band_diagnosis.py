"""主轴窄带监测。幅值用于报警，扣除通道整体变化后的谱形用于研判。"""

from collections import deque

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.signal.windows import hann
from scipy.special import expit, logsumexp, softmax


FAULTS = {"gap": "配合间隙变化", "outer": "外圈点蚀", "inner": "内圈点蚀"}
CHANNELS = ("ACC1", "ACC2", "ACC3")
WIDEBAND_RATE = 8192
WIDEBAND_LIMITS = (10, 2048)
SUMMARY_WINDOWS = 4


def velocity_spectrum(samples, sample_rate):
    """周期 Hann 单边速度峰值谱。输入为 [3, N]、mm/s。"""
    window = hann(samples.shape[-1], sym=False)
    frequency = np.fft.rfftfreq(len(window), 1 / sample_rate)
    spectrum = np.fft.rfft((samples - samples.mean(axis=-1, keepdims=True)) * window, axis=-1)
    amplitude = 2 * np.abs(spectrum) / window.sum()
    selected = (frequency >= WIDEBAND_LIMITS[0]) & (frequency <= WIDEBAND_LIMITS[1])
    return frequency[selected], amplitude[:, selected]


def steady_speed(times, values, end_s, target, tolerance, stale_after_s):
    """用该分析秒内的实际转速，缺测或升降速终止诊断窗口。"""
    first, stop = np.searchsorted(times, (end_s - 1.0, end_s), side="left")
    return (stop > first and times[first] - (end_s - 1.0) <= stale_after_s
            and end_s - times[stop - 1] <= stale_after_s
            and bool(np.all(np.diff(times[first:stop]) <= stale_after_s))
            and bool(np.all(np.abs(values[first:stop] - target) <= tolerance)))


def empty_result(status, coverage, message, title=None):
    return {"status": status, "coverage": coverage, "title": title or message, "message": message,
            "bands": [], "scores": {}, "probabilities": None, "fault": None, "alarm_count": 0,
            "reference_id": None}


def band_peaks(frequency, amplitude, bands):
    """按左闭右开的边界提取频带峰值，边界频点只计入一侧。"""
    return np.asarray([amplitude[channel, lo:hi].max() for channel, lo, hi in (
        (channel, *np.searchsorted(frequency, (low, high))) for channel, low, high in bands
    )])


def band_changes(features, center, band_channels, control_channels):
    delta = 20 * np.log10(features) - center
    bands, controls = np.split(delta, [len(band_channels)], axis=-1)
    gain = np.stack([np.median(controls[..., control_channels == channel], axis=-1)
                     for channel in range(len(CHANNELS))], axis=-1)
    return bands - gain[..., band_channels], gain


def _median_and_scale(values):
    center = np.median(values, axis=0)
    spread = 1.4826 * np.median(np.abs(values - center), axis=0)
    if np.any(spread <= 0) or not np.isfinite(spread).all():
        raise ValueError("部分频带或通道的健康波动无法估计，请增加独立正常采集")
    return center, spread


class BandAnalyzer:
    def __init__(self, catalog):
        self.version = catalog["version"]
        self.bands = catalog["bands"]
        self.controls = catalog["controls"]
        self.settings = catalog["settings"]
        self.band_channels = np.asarray([CHANNELS.index(band["channel"]) for band in self.bands])
        self.control_channels = np.asarray([CHANNELS.index(band["channel"]) for band in self.controls])
        self.peak_ranges = [(CHANNELS.index(band["channel"]), band["low_hz"], band["high_hz"])
                            for band in self.bands + self.controls]
        self.templates = {kind: np.asarray([profile["change_db"] for profile in catalog["templates"][kind]])
                          for kind in FAULTS}
        self.support_groups = {kind: list({band["group"] for band in self.bands if band["fault"] == kind})
                               for kind in FAULTS}
        self.groups = np.asarray([band["group"] for band in self.bands])

    def extract(self, frequency, amplitude):
        return band_peaks(frequency, amplitude, self.peak_ranges)

    def fit_reference(self, captures):
        """按完整采集留出校准，整组频带共同确定越界阈值。"""
        if len(captures) < 3:
            raise ValueError("至少需要 3 次同工况、含宽带速度的独立正常采集")
        held_count = max(1, len(captures) // 3)
        fitting, held = captures[:-held_count], captures[-held_count:]
        count = min(map(len, fitting))
        fitting = np.concatenate([windows[:count] for windows in fitting])
        center = np.median(20 * np.log10(fitting), axis=0)
        bands, gain = band_changes(fitting, center, self.band_channels, self.control_channels)
        band_center, band_spread = _median_and_scale(bands)
        gain_center, gain_spread = _median_and_scale(gain)
        # 通道级报警还需超过背景带自身的典型波动，避免把其中位数的微小漂移当作整体变化。
        control_delta = 20 * np.log10(fitting[:, len(self.bands):]) - center[len(self.bands):]
        control_spread = 1.4826 * np.median(np.abs(control_delta), axis=0)
        typical_control = [np.median(control_spread[self.control_channels == channel]) for channel in range(len(CHANNELS))]
        gain_spread = np.maximum(gain_spread, typical_control)
        residual_limit, gain_limit = 3.5, 3.5
        for windows in held:
            bands, gain = band_changes(windows, center, self.band_channels, self.control_channels)
            normal_z = np.max(np.abs((bands - band_center) / band_spread), axis=1)
            global_z = np.max(np.abs((gain - gain_center) / gain_spread), axis=1)
            residual_limit = max(residual_limit, float(np.quantile(normal_z, 0.99)))
            gain_limit = max(gain_limit, float(np.quantile(global_z, 0.99)))
        return {"version": self.version, "center_db": center.tolist(), "band_center_db": band_center.tolist(),
                "band_spread_db": band_spread.tolist(), "gain_center_db": gain_center.tolist(),
                "gain_spread_db": gain_spread.tolist(), "limit": residual_limit, "gain_limit": gain_limit,
                "fit_count": len(captures) - held_count, "held_count": held_count}

    def monitor(self, reference):
        return BandMonitor(self, reference)

    def compare(self, z, confirmed, templates, template_groups, limit):
        """结合相似度、独立峰组数和持续增加的幅值偏离。"""
        scores = {}
        magnitude = np.linalg.norm(z)
        minimum_similarity = self.settings["minimum_similarity"]
        for kind, shapes in templates.items():
            similarity = np.clip(shapes @ z / max(magnitude, np.finfo(float).eps), 0, 1)
            agrees = (np.sign(shapes) == np.sign(z)) & confirmed
            supports = np.zeros(len(shapes), dtype=int)
            for indices in template_groups[kind]:
                supports += np.any(agrees[:, indices], axis=1)
            support = np.minimum(1, supports / self.settings["target_support"])
            shape_match = np.maximum(0, (similarity - minimum_similarity) / (1 - minimum_similarity))
            # 相似度衡量谱形，投影量反映这种谱形在实际信号中的强度。
            strength = similarity * magnitude / np.sqrt(len(z))
            score = 100 * shape_match * support * strength / (strength + limit)
            index = int(np.argmax(score if score.any() else similarity))
            scores[kind] = {"score": float(score[index]), "similarity": float(similarity[index]),
                            "support": int(supports[index])}
        return scores


class BandMonitor:
    """每个完整采集或回放独立持有，输入每秒一帧，读数不跨缺测段累计。"""

    def __init__(self, analyzer, reference):
        self.analyzer, self.reference = analyzer, reference
        self.spread = np.asarray(reference["band_spread_db"])
        shapes = {kind: vectors / self.spread for kind, vectors in analyzer.templates.items()}
        self.templates = {kind: values / np.linalg.norm(values, axis=1, keepdims=True)
                          for kind, values in shapes.items()}
        self.template_groups = {kind: [analyzer.groups == group for group in analyzer.support_groups[kind]]
                                for kind in FAULTS}
        self.frames = deque(maxlen=SUMMARY_WINDOWS)
        self.last_end = None
        self.direction = np.zeros(len(analyzer.bands) + len(CHANNELS))
        self.streak = np.zeros_like(self.direction, dtype=int)
        self.active = np.zeros_like(self.direction)

    def reset(self):
        self.frames.clear()
        self.last_end = None
        self.direction.fill(0)
        self.streak.fill(0)
        self.active.fill(0)

    def push(self, end_s, features, steady):
        analyzer, reference = self.analyzer, self.reference
        coverage = len(analyzer.bands)
        if not steady:
            self.reset()
            return empty_result("unstable", coverage, "等待同工况有效转速", "待稳定")
        if not np.isfinite(features).all() or np.any(features <= 0):
            self.reset()
            return empty_result("unavailable", coverage, "频带或对照带幅值无效", "信号不足")
        if self.last_end is not None and not np.isclose(end_s - self.last_end, 1.0, atol=0.005):
            self.reset()
        self.last_end = end_s
        self.frames.append(features)
        if len(self.frames) < SUMMARY_WINDOWS:
            return empty_result("waiting", coverage, "等待四个完整分析窗", "积累频谱")

        features = np.median(self.frames, axis=0)
        residual, gain = band_changes(features, reference["center_db"], analyzer.band_channels,
                                      analyzer.control_channels)
        z = (residual - reference["band_center_db"]) / self.spread
        global_z = (gain - reference["gain_center_db"]) / reference["gain_spread_db"]
        limit, gain_limit = reference["limit"], reference["gain_limit"]
        direction = np.r_[np.where(np.abs(z) > limit, np.sign(z), 0),
                          np.where(np.abs(global_z) > gain_limit, np.sign(global_z), 0)]
        self.streak = np.where(direction == self.direction, self.streak + 1, 1)
        self.direction = direction
        persistent = self.streak >= analyzer.settings["persistence_windows"]
        self.active[persistent] = direction[persistent]
        alarm = self.active[:coverage] != 0
        broadband = self.active[coverage:] != 0
        status, title = "normal", "无频带异常"
        fault, scores, probabilities = None, {}, None
        if alarm.any():
            scores = analyzer.compare(z, alarm, self.templates, self.template_groups, limit)
            best, second, _ = sorted(scores, key=lambda kind: scores[kind]["score"], reverse=True)
            winner = scores[best]
            if (winner["support"] >= analyzer.settings["minimum_support"]
                    and winner["similarity"] >= analyzer.settings["minimum_similarity"]
                    and winner["score"] - scores[second]["score"] >= analyzer.settings["minimum_margin"]):
                status, title, fault = "suspected", "疑似" + FAULTS[best], best
            else:
                status, title = "untyped", "频带异常 · 待判型"
        elif broadband.any():
            status = "broadband"
            title = "整体振动偏高" if np.any(self.active[coverage:] > 0) else "整体振动偏低"
        elif np.any(direction):
            status, title = "watch", "等待越界确认"
        probability_model = reference.get("probability_model")
        if probability_model and status in ("normal", "suspected"):
            probabilities = fault_probabilities(scores, probability_model)
        center = (np.asarray(reference["center_db"][:coverage]) + gain[analyzer.band_channels]
                  + reference["band_center_db"])
        lower, upper = (10 ** ((center + side * limit * self.spread) / 20) for side in (-1, 1))
        bands = [{**band, "amplitude": float(features[index]), "low": float(lower[index]),
                  "high": float(upper[index]), "z": float(z[index]),
                  "change_db": float(z[index] * self.spread[index]), "alarm": bool(alarm[index])}
                 for index, band in enumerate(analyzer.bands)]
        return {"status": status, "title": title, "message": title, "reference_id": reference["id"],
                "coverage": coverage, "bands": bands, "scores": scores, "fault": fault,
                "alarm_count": int(alarm.sum()), "gain_db": gain.tolist(), "time_s": end_s,
                "probabilities": probabilities, "probability_source": (probability_model or {}).get("source"),
                "broadband": bool(broadband.any()), "residual_limit": limit}


def fit_simulation_probabilities(examples):
    """用与测试采集独立的合成四类标签拟合两阶段概率。"""
    features = np.array([[scores.get(kind, {}).get("score", 0) / 100 for kind in FAULTS]
                         for _, scores in examples])
    labels = [label for label, _ in examples]
    if set(labels) != {"normal", *FAULTS}:
        raise ValueError("合成概率校准需要正常与三类故障样本")
    fault = np.array([label != "normal" for label in labels])
    maxima = features.max(axis=1)

    def binary_loss(params):
        intercept, slope = params
        logits = intercept + slope * maxima
        return float(np.mean(np.logaddexp(0, logits) - fault * logits) + 1e-6 * slope ** 2)

    intercept, slope = minimize(binary_loss, [-4.0, 20.0], bounds=((None, None), (0, None)),
                                method="L-BFGS-B").x
    expected = np.array([tuple(FAULTS).index(label) for label in labels if label != "normal"])

    def type_loss(sharpness):
        logits = features[fault] * sharpness
        return float(np.mean(logsumexp(logits, axis=1) - logits[np.arange(len(expected)), expected]))

    sharpness = minimize_scalar(type_loss, bounds=(0, 100), method="bounded").x
    return {"source": "simulation", "intercept": float(intercept), "slope": float(slope),
            "type_sharpness": float(sharpness)}


def fault_probabilities(scores, model):
    features = np.array([scores.get(kind, {}).get("score", 0) / 100 for kind in FAULTS])
    fault = float(expit(model["intercept"] + model["slope"] * features.max()))
    return {"normal": 1 - fault, **dict(zip(FAULTS, (fault * softmax(features * model["type_sharpness"])).tolist()))}
