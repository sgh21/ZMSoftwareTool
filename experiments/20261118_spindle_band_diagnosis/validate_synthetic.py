"""在隔离目录以实际 Qt 窗口复验宽带导入、判型和实时回放，截图使用合成信号。"""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import io
import json
import lzma
import os
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import h5py
import numpy as np

from build_catalog import ROOT, heldout_shapes

from core.algorithms.spindle_band_diagnosis import CHANNELS, FAULTS
from core.algorithms.spindle_monitoring import PREPROCESSING, acceleration_to_velocity
from core.services.position_persistence import read_json, write_document
from core.services.spindle_band_analysis import create_wideband_dataset


RAW_RATE = 25600
SECONDS = 10
LEVELS = (2, 5, 10)
CONDITION = {"bench": "synthetic_spindle"}
ACQUIRED = datetime(2026, 11, 18, 9, tzinfo=timezone(timedelta(hours=8)))
KEY_BANDS = {"gap": ("ACC3", 465, 470), "outer": ("ACC1", 900, 905), "inner": ("ACC2", 1195, 1200)}


class SyntheticSignals:
    def __init__(self, catalog):
        self.slots = catalog["bands"] + catalog["controls"]
        self.count = len(catalog["bands"])
        base = np.random.default_rng(607).uniform(.002, .006, len(self.slots))
        self.amplitudes = base
        self.time = np.arange(RAW_RATE) / RAW_RATE

    def acceleration(self, seed, shape=None, level=0, gain_db=0):
        rng = np.random.default_rng(seed)
        deviations = rng.uniform(-.28, .28, len(self.slots)) + gain_db
        if shape is not None:
            deviations[:self.count] += shape / np.max(np.abs(shape)) * level
        amplitude = self.amplitudes * 10 ** (deviations / 20)
        result = np.zeros((3, RAW_RATE))
        for slot, value, phase in zip(self.slots, amplitude, rng.uniform(0, 2 * np.pi, len(self.slots))):
            frequency = (slot["low_hz"] + slot["high_hz"]) // 2
            angular = 2 * np.pi * frequency
            result[CHANNELS.index(slot["channel"])] += value * angular / 9806.65 * np.cos(angular * self.time + phase)
        return np.tile(result.astype(np.float32), SECONDS)


def telemetry():
    return "time_s,actual_speed_rpm,current_a,speed_ok\n" + "".join(
        f"{index / 10:.1f},7000,0.4,true\n" for index in range(10 * SECONDS + 1))


def signals_h5(run_id, title, raw, timestamp):
    payload = io.BytesIO()
    with h5py.File(payload, "w") as h5:
        h5.attrs.update({"run_id": run_id, "run_name": title, "captured_at": timestamp, "run_date": timestamp[:10],
                         "velocity_sample_rate_hz": 2048, "velocity_unit": "mm/s", "velocity_channels": list(CHANNELS),
                         "velocity_frequency_band_hz": [10, 900], "target_speed_rpm": 7000})
        group = h5.create_group("windows_10s")
        group["velocity"] = acceleration_to_velocity(raw)[None]
        group["temperature"] = np.broadcast_to(np.array([27.7, 23.1])[None, :, None], (1, 2, 100))
        group["temperature_valid"] = np.ones((1, 2, 100), dtype=bool)
        group["start_time_s"] = [0.0]
        group["sample_valid"] = [True]
        group["source_segment_index"] = [0]
        create_wideband_dataset(group, 1)[0] = acceleration_to_velocity(raw, wideband=True)
    return payload.getvalue()


def build_package(folder, package_id, cases, signals, *, keep=()):
    path = folder / (package_id + ".zip")
    runs, saved_raw = [], {}
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=1) as package:
        for index, (run_id, title, options) in enumerate(cases):
            timestamp = (ACQUIRED + timedelta(seconds=30 * index)).isoformat()
            raw = signals.acceleration(**options)
            entry = {"run_id": run_id, "run_name": title, "captured_at": timestamp, "operation": "idle",
                     "speed_rpm": 7000, "condition": CONDITION, "data_file": f"{run_id}/signals.h5",
                     "telemetry_file": f"{run_id}/spindle_telemetry.csv"}
            package.writestr(entry["data_file"], signals_h5(run_id, title, raw, timestamp))
            package.writestr(entry["telemetry_file"], telemetry())
            runs.append(entry)
            if run_id in keep:
                saved_raw[run_id] = raw
        manifest = {"schema_version": 1, "package_id": package_id, "captured_date": "2026-11-18",
                    "source_type": "simulation", "preprocessing": PREPROCESSING, "runs": runs}
        package.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False))
    return path, saved_raw


def write_replay(folder, raw):
    folder.mkdir()
    physical = [f"device/ai{index}" for index in range(3)]
    config = {"signal_type": "acceleration", "settings": {"sample_rate_hz": RAW_RATE},
              "channels": [{"physical_name": name, "sensor": {"sensor_id": channel}}
                           for name, channel in zip(physical, CHANNELS)]}
    manifest = {"run_id": folder.name, "configuration": {"groups": [config]},
                "diagnostic_context": {"source_type": "simulation", "operation": "idle", "speed_rpm": 7000,
                                       "condition": CONDITION}}
    write_document(folder / "manifest.json", manifest)
    (folder / "spindle_telemetry.csv").write_text(telemetry(), encoding="utf-8")
    filename = "000001.npz.xz"
    payload = io.BytesIO()
    np.savez(payload, data=raw, time_s=np.arange(raw.shape[1]) / RAW_RATE, channels=physical,
             sample_start_index=0, sample_rate_hz=RAW_RATE, signal_type="acceleration", unit="g")
    (folder / filename).write_bytes(lzma.compress(payload.getvalue(), preset=1))
    row = {"signal_type": "acceleration", "sample_start_index": 0, "sample_count": raw.shape[1],
           "time_start_s": 0, "sample_rate_hz": RAW_RATE, "unit": "g", "data_file": filename}
    with (folder / "segment_records.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def summarize(result):
    return {key: result[key] for key in ("status", "fault", "alarm_count", "scores", "probabilities")} | {
        "bands": [[band["channel"], band["low_hz"], band["high_hz"]] for band in result["bands"] if band["alarm"]],
        "time_s": result.get("time_s"),
    }


@patch("PyQt6.QtWidgets.QMessageBox.warning", return_value=0)
def validate(archive, output, _dismiss_error_dialog):
    output.mkdir(parents=True, exist_ok=False)
    os.environ["ZMSOFTWARE_DATA_DIR"] = str(output / "isolated_data")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PyQt6.QtGui import QFontDatabase, QFontMetrics
    from PyQt6.QtWidgets import QFileDialog
    from app.main_window import MainWindow
    from main import create_application

    application = create_application()
    if application.platformName() == "offscreen" and not QFontDatabase.families() and "WINDIR" in os.environ:
        QFontDatabase.addApplicationFont(str(Path(os.environ["WINDIR"]) / "Fonts/msyh.ttc"))
    assert QFontMetrics(application.font()).inFont("主"), "截图需要可用的中文字体"
    window = MainWindow()
    window.precision_page.tab_bar.setCurrentIndex(1)
    window.resize(1600, 1000)
    window.show()
    page = window.precision_page.content_stack.currentWidget()
    service = page.service

    def wait_until(condition, description, timeout=75):
        deadline = monotonic() + timeout
        while not condition():
            application.processEvents()
            if monotonic() > deadline:
                raise RuntimeError(description + "超时。\n" + page.process_log.toPlainText())
            sleep(.012)
        application.processEvents()

    def import_daily(path):
        wait_until(lambda: page.task is None and not page.selection_timer.isActive(), "等待导入入口")
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "ZIP")):
            page.daily_button.click()
        assert page.task is not None, "日常导入未启动"
        wait_until(lambda: page.task is None and not page.selection_timer.isActive(), "日常导入")
        assert page.progress.value() == 100, page.process_log.toPlainText()

    def capture(widget, filename):
        application.processEvents()
        assert widget.grab().save(str(output / filename)), filename

    catalog = read_json(ROOT / "config/spindle_band_diagnosis.json")
    signals = SyntheticSignals(catalog)
    background = [(f"ref_{index:02d}", f"合成健康基线 {index + 1:02d}", {"seed": index}) for index in range(42)]
    path, _ = build_package(output, "01_healthy_reference", background, signals)
    import_daily(path)
    service.set_labels([case[0] for case in background], "healthy", "独立合成健康基线", include_in_training=False)
    page.band_reference_button.click()
    wait_until(lambda: page.task is None and not page.selection_timer.isActive(), "建立频带基线")
    assert service.state.get("band_references"), page.process_log.toPlainText()
    print("Synthetic healthy baseline established", flush=True)

    calibration = [(f"cal_n{index}", "合成概率校准 · 正常", {"seed": index + 100}) for index in range(12)]
    labels = {case[0]: "normal" for case in calibration}
    for index, kind in enumerate(FAULTS):
        shape = np.asarray(catalog["templates"][kind][-1]["change_db"])
        for step, level in enumerate((2.5, 6, 11)):
            run_id = f"cal_{kind}_{step}"
            calibration.append((run_id, "合成概率校准 · " + FAULTS[kind],
                                {"seed": 130 + 3 * index + step, "shape": shape, "level": level}))
            labels[run_id] = kind
    path, _ = build_package(output, "02_probability_calibration", calibration, signals)
    import_daily(path)
    reference = service.calibrate_simulation_probabilities(labels)
    print("Four-class simulation probabilities calibrated", flush=True)

    shapes = heldout_shapes(archive, catalog)
    tests = [(f"normal_{seed}", f"合成正常 {seed}", {"seed": seed}) for seed in range(180, 195)]
    tests.append(("broad_gain", "合成整体涨幅 6 dB", {"seed": 181, "gain_db": 20 * np.log10(2)}))
    for kind, shape in shapes.items():
        for level in LEVELS:
            tests.append((f"{kind}_{level}", f"模拟{FAULTS[kind]} · 注入 {level} dB",
                          {"seed": 181, "shape": shape, "level": level}))
    replay_cases = (("05_realtime_normal.png", "normal_181"), ("06_realtime_outer.png", "outer_10"),
                    ("09_realtime_inner.png", "inner_10"), ("10_realtime_gap.png", "gap_10"))
    path, replay_raw = build_package(output, "03_validation", tests, signals,
                                     keep={run_id for _, run_id in replay_cases})
    import_daily(path)
    observed = {run_id: summarize(service.latest_result(run_id)["band_diagnosis"]) for run_id, _, _ in tests}
    report = {"scope": "synthetic software validation", "reference": reference, "levels_db": LEVELS,
              "offline": observed, "replay": {}, "screenshots": []}
    write_document(output / "validation.json", report)

    for seed in range(180, 195):
        result = observed[f"normal_{seed}"]
        assert result["status"] == "normal" and result["alarm_count"] == 0, result
        assert 1 - result["probabilities"]["normal"] < .01, result
    broad = observed["broad_gain"]
    assert broad["status"] == "broadband" and broad["alarm_count"] == 0 and broad["probabilities"] is None, broad
    for kind in FAULTS:
        triplet = []
        for level in LEVELS:
            result = observed[f"{kind}_{level}"]
            assert result["status"] == "suspected" and result["fault"] == kind, (kind, level, result)
            assert list(KEY_BANDS[kind]) in result["bands"], (kind, level, result)
            scores = {name: entry["score"] for name, entry in result["scores"].items()}
            assert scores[kind] - max(score for name, score in scores.items() if name != kind) >= 6, scores
            assert np.isclose(sum(result["probabilities"].values()), 1), result
            assert max(result["probabilities"], key=result["probabilities"].get) == kind, result
            triplet.append(scores[kind])
        assert triplet[0] < triplet[1] < triplet[2], (kind, triplet)
        print(kind, "match scores:", [round(value, 2) for value in triplet], flush=True)

    for filename, run_id, kind in (("01_normal.png", "normal_181", None), ("02_outer.png", "outer_10", "outer"),
                                   ("03_inner.png", "inner_10", "inner"), ("04_gap.png", "gap_10", "gap"),
                                   ("07_broad_gain.png", "broad_gain", None)):
        page._refresh(run_id)
        assert page.result["run_id"] == run_id
        if observed[run_id]["probabilities"] is not None:
            visible = [float(row[2].text().rstrip("%")) for row in page.fault_panel.rows.values()]
            assert np.isclose(sum(visible), 100)
        if kind:
            band = next(band for band in page.result["band_diagnosis"]["bands"]
                        if (band["channel"], band["low_hz"], band["high_hz"]) == KEY_BANDS[kind])
            page.band_table.selected.emit(band)
            assert page.plots["spectrum"].highlights
        capture(window, filename)
        report["screenshots"].append(filename)
        if kind == "outer":
            page.full_spectrum_button.click()
            assert len(page.plots["spectrum"].series[0][0]) == 2039
            capture(window, "08_outer_full.png")
            report["screenshots"].append("08_outer_full.png")

    for filename, run_id in replay_cases:
        folder = output / ("replay_" + run_id)
        write_replay(folder, replay_raw[run_id])
        page.realtime_button.click()
        dialog = page.realtime_dialog
        dialog.resize(1460, 900)
        for key in ("ntc1", "rtd1"):
            dialog.channel_checks[key].setChecked(False)
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(folder)):
            dialog.simulate_button.click()
        wait_until(lambda: dialog.replay_state == "finished", "实时回放 " + run_id, timeout=25)
        current = summarize(dialog.latest_diagnosis)
        assert current["status"] == observed[run_id]["status"], current
        assert current["fault"] == observed[run_id]["fault"], current
        assert current["bands"] == observed[run_id]["bands"], current
        assert bool(dialog.alarm_regions) == bool(current["alarm_count"]), current
        for kind, match in current["scores"].items():
            assert abs(match["score"] - observed[run_id]["scores"][kind]["score"]) < .05, current
        report["replay"][run_id] = current
        capture(dialog, filename)
        report["screenshots"].append(filename)
        dialog.close()

    report["passed"] = True
    write_document(output / "validation.json", report)
    window.close()
    print(f"Validated {len(tests)} offline captures and {len(replay_cases)} live replays: {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    validate(args.archive.resolve(), args.output.resolve())
