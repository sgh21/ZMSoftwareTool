"""宽带转换、通道增益剔除与频带判型的回归。"""

import numpy as np
import pytest

from core.algorithms.spindle_band_diagnosis import BandAnalyzer, FAULTS, fit_simulation_probabilities
from core.algorithms.spindle_monitoring import acceleration_to_velocity
from core.runtime_paths import bundle_root
from core.services.position_persistence import read_json


@pytest.fixture(scope="module")
def analyzer():
    return BandAnalyzer(read_json(bundle_root() / "config/spindle_band_diagnosis.json"))


def reference(analyzer):
    return {"id": "test-reference", "center_db": [0] * len(analyzer.peak_ranges),
            "band_center_db": [0] * len(analyzer.bands), "band_spread_db": [.2] * len(analyzer.bands),
            "gain_center_db": [0] * 3, "gain_spread_db": [.2] * 3, "limit": 3.5, "gain_limit": 3.5}


def stable_case(analyzer, baseline, feature):
    monitor = analyzer.monitor(baseline)
    for second in range(1, 9):
        result = monitor.push(second, feature, True)
    return result


def test_wideband_velocity_recovers_pitting_frequency_above_narrow_passband():
    time = np.arange(256000) / 25600
    frequency = 1198
    g = np.tile(.01 * np.cos(2 * np.pi * frequency * time), (3, 1))
    wide = acceleration_to_velocity(g, wideband=True)
    target = .01 * 9806.65 / (2 * np.pi * frequency) * np.sin(2 * np.pi * frequency * np.arange(81920) / 8192)
    np.testing.assert_allclose(wide[0], target, atol=1e-8)
    assert np.max(np.abs(acceleration_to_velocity(g))) < 1e-9


def test_per_channel_gain_is_broadband_only(analyzer):
    channel = np.r_[analyzer.band_channels, analyzer.control_channels]
    feature = np.array([2, 1.5, .8])[channel]
    result = stable_case(analyzer, reference(analyzer), feature)
    assert result["status"] == "broadband"
    assert not result["alarm_count"] and result["probabilities"] is None
    np.testing.assert_allclose(result["gain_db"], 20 * np.log10([2, 1.5, .8]))


def test_same_peak_in_adjacent_bands_counts_once(analyzer):
    feature = np.ones(len(analyzer.peak_ranges))
    indices = [i for i, band in enumerate(analyzer.bands) if band["group"] == "gap_115"]
    assert len(indices) == 2
    feature[indices] = 2
    result = stable_case(analyzer, reference(analyzer), feature)
    assert result["alarm_count"] == 2
    assert result["status"] == "untyped"
    assert result["scores"]["gap"]["support"] <= 1


def test_valid_speed_gap_resets_confirmation(analyzer):
    feature = np.ones(len(analyzer.peak_ranges))
    feature[0] = 2
    monitor = analyzer.monitor(reference(analyzer))
    for second in range(1, 5):
        result = monitor.push(second, feature, True)
    assert result["status"] == "watch"
    assert monitor.push(5, feature, False)["status"] == "unstable"
    for second in range(6, 10):
        result = monitor.push(second, feature, True)
    assert result["status"] == "watch"
    assert monitor.push(10, feature, True)["alarm_count"] == 1


def test_four_class_simulation_probabilities_are_normalized(analyzer):
    baseline = reference(analyzer)
    examples = [("normal", {})]
    examples.extend((kind, {kind: {"score": 60}}) for kind in FAULTS)
    baseline["probability_model"] = fit_simulation_probabilities(examples)
    result = stable_case(analyzer, baseline, np.ones(len(analyzer.peak_ranges)))
    probabilities = result["probabilities"]
    assert result["status"] == "normal"
    assert sum(probabilities.values()) == pytest.approx(1)
    assert 1 - probabilities["normal"] < .01
