"""真实温度/转速映射、缺测与原始时间轴的正式回归。"""

import csv
import io
import lzma

import numpy as np
import pytest

from core.services.realtime_telemetry import load_realtime_telemetry


def temperature_source(tmp_path, *, channels=("device/other", "COM9/ntc1"),
                       unit="degC", times=(0, .1, .2, .8, .9), sensor_id="NTC1"):
    kind = "temperature_ntc" if sensor_id == "NTC1" else "temperature_rtd"
    manifest = {"configuration": {"groups": [{
        "signal_type": kind, "settings": {"sample_rate_hz": 10},
        "channels": [{"physical_name": "COM9/ntc1", "sensor": {"sensor_id": sensor_id}}],
    }]}}
    values = np.array([np.arange(len(times)) + 20, np.arange(len(times)) + 30.], dtype=float)
    values[1, 2] = np.nan
    payload = io.BytesIO()
    np.savez(payload, time_s=np.array(times), data=values, channels=np.array(channels),
             sample_start_index=0, sample_rate_hz=10, signal_type=kind, unit=unit)
    (tmp_path / "temperature.npz.xz").write_bytes(lzma.compress(payload.getvalue()))
    with (tmp_path / "segment_records.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["signal_type", "sample_start_index", "data_file"])
        writer.writeheader()
        writer.writerow({"signal_type": kind, "sample_start_index": 0, "data_file": "temperature.npz.xz"})
    return manifest


@pytest.mark.parametrize("sensor_id", ["NTC1", "RTD1"])
def test_temperature_uses_sensor_mapping_and_preserves_real_points_and_gaps(tmp_path, sensor_id):
    manifest = temperature_source(tmp_path, sensor_id=sensor_id)
    result = load_realtime_telemetry(tmp_path, manifest)
    assert set(result) == {sensor_id.lower()}
    series = result[sensor_id.lower()]
    np.testing.assert_allclose(series.time_s, [0, .1, .2, .3, .8, .9])
    np.testing.assert_allclose(series.values, [30, 31, np.nan, np.nan, 33, 34], equal_nan=True)
    assert series.stale_after_s == .5
    assert sensor_id in series.source
    assert ("非严格硬件同步" in series.source) == (sensor_id == "NTC1")


def test_actual_speed_masks_invalid_values_and_breaks_time_gaps(tmp_path):
    (tmp_path / "spindle_telemetry.csv").write_text(
        "time_s,target_rpm,actual_speed_rpm,speed_ok\n"
        "0,7000,501.2,True\n.1,7000,9999,False\n.2,7000,,True\n"
        ".8,7000,998.7,1\n.9,7000,1001.3,0\n", encoding="utf-8")
    series = load_realtime_telemetry(tmp_path, {})["speed"]
    np.testing.assert_allclose(series.time_s, [0, .1, .2, .3, .8, .9])
    np.testing.assert_allclose(series.values, [501.2, np.nan, np.nan, np.nan, 998.7, np.nan], equal_nan=True)
    assert "actual_speed_rpm / speed_ok" in series.source


def test_optional_sources_are_absent_and_declared_missing_file_is_an_error(tmp_path):
    assert load_realtime_telemetry(tmp_path, {"configuration": {"groups": []}}) == {}
    with pytest.raises(ValueError, match="转速遥测文件缺失"):
        load_realtime_telemetry(tmp_path, {"spindle_control": {"telemetry_csv": "missing.csv"}})
    manifest = temperature_source(tmp_path)
    (tmp_path / "temperature.npz.xz").unlink()
    with pytest.raises(ValueError, match="温度分片缺失"):
        load_realtime_telemetry(tmp_path, manifest)


@pytest.mark.parametrize("change", ["channel", "unit", "time"])
def test_rejects_wrong_temperature_identity_units_and_nonmonotonic_time(tmp_path, change):
    options = {"channels": ("wrong/channel", "other/channel")} if change == "channel" else (
        {"unit": "g"} if change == "unit" else {"times": (0, .1, .1, .8, .9)})
    manifest = temperature_source(tmp_path, **options)
    with pytest.raises(ValueError, match="不一致|时间轴无效"):
        load_realtime_telemetry(tmp_path, manifest)


def test_speed_keeps_irregular_real_time_without_resampling(tmp_path):
    (tmp_path / "actual.csv").write_text(
        "time_s,actual_speed_rpm\n.063,139.79\n.266,501.15\n.438,500.56\n", encoding="utf-8")
    manifest = {"spindle_control": {"telemetry_csv": "actual.csv"}}
    series = load_realtime_telemetry(tmp_path, manifest)["speed"]
    np.testing.assert_allclose(series.time_s, [.063, .266, .438])
    np.testing.assert_allclose(series.values, [139.79, 501.15, 500.56])
    assert series.stale_after_s == pytest.approx(.5625)
