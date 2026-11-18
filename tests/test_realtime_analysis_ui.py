"""隔离格式输入的频谱及遥测界面回归；测试数值不是实测数据。"""

import csv
import json

import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication

from core.services.realtime_telemetry import TelemetrySeries
from tests.test_realtime_telemetry import temperature_source
from tests.test_realtime_vibration_ui import curve_data, wait_until
from tests.test_realtime_vibration_ui import monitor as monitor
from tests.test_vibration_replay import make_run_folder


pytestmark = pytest.mark.usefixtures("styled_application")


def make_analysis_folder(tmp_path):
    folder = make_run_folder(tmp_path, counts=(25600,) * 3)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    with (folder / "segment_records.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    for sensor_id in ("NTC1", "RTD1"):
        source = tmp_path / sensor_id
        source.mkdir()
        # 两种通道排列产生不同温度，验证按传感器映射而非数组位置读取。
        channels = ("device/other", "COM9/ntc1") if sensor_id == "NTC1" else ("COM9/ntc1", "device/other")
        sensor_manifest = temperature_source(source, channels=channels, sensor_id=sensor_id)
        group = sensor_manifest["configuration"]["groups"][0]
        manifest["configuration"]["groups"].append(group)
        filename = f"{sensor_id}_temperature.npz.xz"
        (folder / filename).write_bytes((source / "temperature.npz.xz").read_bytes())
        rows.append({"signal_type": group["signal_type"], "sample_start_index": 0, "data_file": filename})
    with (folder / "segment_records.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    manifest["spindle_control"] = {"telemetry_csv": "actual.csv"}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (folder / "actual.csv").write_text(
        "time_s,target_rpm,actual_speed_rpm,speed_ok\n"
        "0,7000,501.2,True\n.1,7000,503.4,True\n.2,7000,9999,False\n"
        ".8,7000,998.7,True\n.9,7000,1001.3,True\n", encoding="utf-8")
    return folder


def load_paused(dialog, folder):
    dialog.load_recording(folder)
    wait_until(dialog, lambda: dialog.replay_state == "playing")
    dialog.simulate_button.click()
    assert dialog.replay_state == "paused"


def advance_to(dialog, seconds):
    """推进已暂停的测试时钟，仍经实际后台生产和主线程消费。"""
    dialog.elapsed_before_pause = seconds

    def reached():
        dialog._update_replay()
        return dialog.replay.samples_consumed >= round(seconds * dialog.recording.sample_rate_hz)

    wait_until(dialog, reached)
    dialog._refresh_telemetry(force=True)


def test_spectra_wait_for_full_window_keep_channel_mapping_and_reuse_curves(monitor, tmp_path):
    _, dialog = monitor
    load_paused(dialog, make_analysis_folder(tmp_path))
    curves = dict(dialog.spectrum_curves)
    advance_to(dialog, .4)
    assert dialog.latest_spectrum is None
    assert all(curve.getData()[0] is None or not curve.getData()[0].size for curve in curves.values())
    for key in curves:
        assert dialog.plot_messages[dialog.plot_frames[f"{key}_spectrum"]].isVisible()

    advance_to(dialog, 1)
    assert dialog.latest_spectrum.end_sample == 25600
    for index, key in enumerate(("acc1", "acc2", "acc3")):
        curve = curves[key]
        frequency, amplitude = curve.getData()
        peak = int(np.argmax(amplitude))
        assert frequency[peak] == 50
        assert amplitude[peak] == pytest.approx(.004 * (index + 1) * 9806.65 / (2 * np.pi * 50), rel=1e-6)
        assert dialog.spectrum_curves[key] is curve
        assert dialog.spectrum_plots[key].listDataItems() == [curve]
        assert not dialog.plot_messages[dialog.plot_frames[f"{key}_spectrum"]].isVisible()
        bottom = dialog.spectrum_plots[key].getAxis("bottom")
        assert not bottom.style["showValues"] and not bottom.label.isVisible()
        assert bottom.labelUnits == ""
        assert bottom.height() == 0
        assert dialog.spectrum_plots[key].getAxis("left").labelUnits == "mm/s"
    assert dialog.frequency_axis.minimum == frequency[0]
    assert dialog.frequency_axis.maximum == frequency[-1]
    assert dialog.frequency_axis.unit == "f/Hz"

    frame = dialog.latest_spectrum
    engine = dialog.replay.spectrum
    saved = {key: tuple(array.copy() for array in curve.getData()) for key, curve in curves.items()}
    for window in (.5, 1, 5):
        dialog.window_select.setCurrentIndex(dialog.window_select.findData(window))
        assert dialog.replay.spectrum is engine
        assert dialog.latest_spectrum is frame
        for key, curve in curves.items():
            for actual, expected in zip(curve.getData(), saved[key]):
                np.testing.assert_array_equal(actual, expected)
    advance_to(dialog, 1.4)
    assert dialog.latest_spectrum.end_sample == round(1.4 * 25600)
    assert all(dialog.spectrum_curves[key] is curve for key, curve in curves.items())


def test_telemetry_values_trends_have_real_times_and_show_invalid_or_stale_as_missing(monitor, tmp_path):
    _, dialog = monitor
    load_paused(dialog, make_analysis_folder(tmp_path))
    curves = dict(dialog.trend_curves)
    advance_to(dialog, .1)
    assert "31.00 ℃" in dialog.temperature_legends["ntc1"].text()
    assert "21.00 ℃" in dialog.temperature_legends["rtd1"].text()
    assert dialog.speed_value.text() == "503.4 r/min"
    for key, curve in curves.items():
        x, y = curve.getData()
        expected = [30, 31] if key == "ntc1" else [20, 21] if key == "rtd1" else [501.2, 503.4]
        np.testing.assert_allclose(x, [-.1, 0])
        np.testing.assert_allclose(y, expected)
        assert x.max() <= 0
        assert curve.opts["connect"] == "finite"

    advance_to(dialog, .2)
    assert "— ℃" in dialog.temperature_legends["ntc1"].text()
    assert dialog.speed_value.text() == "— r/min"
    assert np.isnan(curves["speed"].getData()[1][-1])
    advance_to(dialog, .8)
    assert dialog.speed_value.text() == "998.7 r/min"
    for curve in curves.values():
        x, y = curve.getData()
        assert np.isnan(y).any()
        assert x.max() <= 0

    advance_to(dialog, 1.5)
    assert dialog.speed_value.text() == "— r/min"
    assert all("— ℃" in label.text() for label in dialog.temperature_legends.values())
    assert all(dialog.trend_curves[key] is curve for key, curve in curves.items())
    assert "非严格硬件同步" in dialog.temperature_legends["ntc1"].toolTip()
    saved = {key: tuple(array.copy() for array in curve.getData()) for key, curve in curves.items()}
    dialog.window_select.setCurrentIndex(dialog.window_select.findData(.5))
    for key, curve in curves.items():
        for actual, expected in zip(curve.getData(), saved[key]):
            np.testing.assert_array_equal(actual, expected)


def test_independent_windows_slice_each_trend_without_resetting_vibration(monitor, tmp_path):
    _, dialog = monitor
    load_paused(dialog, make_analysis_folder(tmp_path))
    advance_to(dialog, 1)
    # 扩展隔离测试的遥测时间轴，无需生成 400 秒高采样率振动文件。
    times = np.arange(401, dtype=float)
    for index, key in enumerate(("ntc1", "rtd1", "speed")):
        dialog.recording.telemetry[key] = TelemetrySeries(times, times + index * 1000, .5, "测试遥测")
    dialog.replay.samples_consumed = round(350 * dialog.recording.sample_rate_hz)
    consumed = dialog.replay.samples_consumed
    counts = {key: {window: buffer.count for window, buffer in plot.buffers.items()}
              for key, plot in dialog.wave_plots.items()}
    spectrum_engine, spectrum_frame = dialog.replay.spectrum, dialog.latest_spectrum

    def choose(selector, window):
        selector.setCurrentIndex(selector.findData(window))

    def assert_trend(key, window, offset):
        x, y = dialog.trend_curves[key].getData()
        np.testing.assert_array_equal(x, np.arange(-window, 1))
        np.testing.assert_array_equal(y, np.arange(350 - window, 351) + offset)
        group = "speed" if key == "speed" else "temperature"
        assert dialog.trend_plots[group].viewRange()[0] == pytest.approx((-window, 0))
        assert x.max() == 0

    choose(dialog.temperature_window_select, 300)
    choose(dialog.speed_window_select, 10)
    choose(dialog.window_select, .5)
    for key, offset in (("ntc1", 0), ("rtd1", 1000)):
        assert_trend(key, 300, offset)
    assert_trend("speed", 10, 2000)
    assert dialog.temperature_time_axis.window_s == 300
    assert dialog.speed_time_axis.window_s == 10
    assert dialog.time_axis.window_s == .5

    choose(dialog.temperature_window_select, 60)
    choose(dialog.window_select, 1)
    assert_trend("ntc1", 60, 0)
    assert_trend("rtd1", 60, 1000)
    assert_trend("speed", 10, 2000)
    choose(dialog.speed_window_select, 300)
    assert_trend("speed", 300, 2000)
    assert_trend("ntc1", 60, 0)
    assert dialog.replay.samples_consumed == consumed
    assert dialog.replay.spectrum is spectrum_engine
    assert dialog.latest_spectrum is spectrum_frame
    assert {key: {window: buffer.count for window, buffer in plot.buffers.items()}
            for key, plot in dialog.wave_plots.items()} == counts


def test_channel_selection_hides_telemetry_and_spectra_without_layout_space(monitor, tmp_path):
    _, dialog = monitor
    load_paused(dialog, make_analysis_folder(tmp_path))
    advance_to(dialog, 1)
    dialog.channel_checks["ntc1"].setChecked(False)
    assert not dialog.trend_curves["ntc1"].isVisible()
    assert dialog.trend_curves["rtd1"].isVisible()
    assert dialog.plot_grid.indexOf(dialog.plot_frames["temperature"]) >= 0
    dialog.channel_checks["rtd1"].setChecked(False)
    dialog.channel_checks["speed"].setChecked(False)
    dialog.channel_checks["acc2"].setChecked(False)
    QApplication.processEvents()
    for key in ("temperature", "speed", "acc2_waveform", "acc2_spectrum"):
        assert dialog.plot_frames[key].isHidden()
        assert dialog.plot_grid.indexOf(dialog.plot_frames[key]) == -1
    assert dialog.temperature_time_axis.isHidden()
    assert dialog.speed_time_axis.isHidden()
    dialog.channel_checks["acc2"].setChecked(True)
    dialog.channel_checks["rtd1"].setChecked(True)
    dialog.channel_checks["speed"].setChecked(True)
    QApplication.processEvents()
    assert dialog.spectrum_curves["acc2"].getData()[0].size > 0
    assert dialog.temperature_time_axis.isVisible()
    assert dialog.speed_time_axis.isVisible()
    assert dialog.temperature_time_axis.reference_plot is dialog.trend_plots["temperature"]
    assert dialog.speed_time_axis.reference_plot is dialog.trend_plots["speed"]


def test_missing_optional_telemetry_does_not_block_vibration_or_spectra(monitor, tmp_path):
    _, dialog = monitor
    load_paused(dialog, make_run_folder(tmp_path, counts=(25600,) * 2))
    advance_to(dialog, 1)
    assert dialog.recording.telemetry == {}
    assert dialog.latest_spectrum is not None
    assert all(curve_data(plot)[0].size > 0 for plot in dialog.wave_plots.values())
    assert dialog.speed_value.text() == "— r/min"
    for key in ("temperature", "speed"):
        assert not dialog.trend_plots[key].isVisible()
        assert dialog.plot_messages[dialog.plot_frames[key]].isVisible()
    for curve in dialog.trend_curves.values():
        assert curve.getData()[0] is None or not curve.getData()[0].size
