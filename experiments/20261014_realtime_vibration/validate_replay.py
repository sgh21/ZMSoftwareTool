"""用真实 Qt 界面按 1× 流速验证完整实测振动回放。"""

import argparse
import csv
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import psutil
import pyqtgraph as pg
from PyQt6.QtGui import QFontDatabase

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from main import create_application  # noqa: E402
from app.pages.spindle_rotation_page import SpindleRotationPage  # noqa: E402
from core.services.spindle_monitoring_service import SpindleMonitoringService  # noqa: E402


def percentiles(values):
    return {key: float(np.percentile(values, percentile)) if values else None
            for key, percentile in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--duration-seconds", type=float)
    parser.add_argument("--offscreen", action="store_true", help="离屏验证，不打开前台窗口")
    args = parser.parse_args()
    report = args.report_dir.resolve()
    report.mkdir(parents=True, exist_ok=True)
    if args.offscreen:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = create_application()
    if args.offscreen and sys.platform == "win32":
        for name in ("msyh.ttc", "msyhbd.ttc"):
            QFontDatabase.addApplicationFont(str(Path(os.environ["WINDIR"]) / "Fonts" / name))
    process = psutil.Process()
    paint_times = []
    original_paint = pg.PlotWidget.paintEvent

    def measured_paint(widget, event):
        started = perf_counter()
        original_paint(widget, event)
        paint_times.append((perf_counter() - started) * 1000)

    pg.PlotWidget.paintEvent = measured_paint
    metrics = {"interval_ms": [], "update_ms": [], "lag_ms": []}
    memory = []
    waveform_heights = []
    snapshots = []
    fixed_ranges = None
    started_at = None
    next_progress = 0
    next_memory = 0
    snapshot_times = [5, 60, 600, 1200]
    max_points = 0
    y_stable = True
    spectrum_frames = []
    spectrum_wall_times = []
    max_queue_size = 0
    curves_reused = True
    result = {}
    with TemporaryDirectory(prefix="zm_vibration_validation_") as store:
        page = SpindleRotationPage(SpindleMonitoringService(Path(store)))
        page.ui_scale = 1.0
        page.resize(1600, 1000)
        page.show()
        page.realtime_button.click()
        dialog = page.realtime_dialog
        dialog.resize(1400, 1000)
        curve_ids = [id(curve) for curve in (*dialog.spectrum_curves.values(), *dialog.trend_curves.values())]
        frame_file = (report / "frames.csv").open("w", newline="", encoding="utf-8")
        writer = csv.DictWriter(frame_file, fieldnames=["wall_s", "source_s", "interval_ms", "update_ms", "lag_ms"])
        writer.writeheader()

        def save_snapshot(source_s, name):
            dialog.grab().save(str(report / name))
            occupancy = {}
            for key, wave in dialog.wave_plots.items():
                samples = np.concatenate([y for _, y in wave.buffer.display_segments()])
                lower, upper = wave.plot.viewRange()[1]
                occupancy[key] = float(np.ptp(samples) / (upper - lower)) if samples.size else 0
            snapshots.append({"source_s": source_s, "file": name, "waveform_height_fraction": occupancy})

        def observe():
            nonlocal started_at, next_progress, next_memory, fixed_ranges, max_points, y_stable, result
            nonlocal max_queue_size, curves_reused
            frame = dialog.frame_stats
            if not frame:
                return
            if started_at is None:
                started_at = perf_counter() - dialog.replay_elapsed_s()
                fixed_ranges = {key: wave.plot.viewRange()[1] for key, wave in dialog.wave_plots.items()}
                print(json.dumps({"event": "started", "duration_s": dialog.recording.duration_s,
                                  "sample_rate_hz": dialog.recording.sample_rate_hz,
                                  "total_samples": dialog.recording.total_samples}), flush=True)
            wall_s = perf_counter() - started_at
            source_s = frame["source_s"]
            spectrum = dialog.latest_spectrum
            if spectrum is not None and (not spectrum_frames or spectrum.end_sample != spectrum_frames[-1][0]):
                spectrum_frames.append((spectrum.end_sample, spectrum.compute_ms))
                spectrum_wall_times.append(perf_counter())
            max_queue_size = max(max_queue_size, dialog.replay._queue.qsize())
            curves_reused &= curve_ids == [id(curve) for curve in (*dialog.spectrum_curves.values(), *dialog.trend_curves.values())]
            for key in metrics:
                metrics[key].append(frame[key])
            writer.writerow({"wall_s": wall_s, **frame})
            for key, wave in dialog.wave_plots.items():
                max_points = max(max_points, *(buffer.count for buffer in wave.buffers.values()))
                y_stable &= wave.plot.viewRange()[1] == fixed_ranges[key]
            if source_s >= next_memory:
                memory.append({"source_s": source_s, "rss_mb": process.memory_info().rss / 1024 ** 2})
                height = {"source_s": source_s}
                for key, wave in dialog.wave_plots.items():
                    values = np.concatenate([y for _, y in wave.buffer.display_segments()]) if wave.buffer.count else np.array([])
                    limits = wave.plot.viewRange()[1]
                    height[key] = float(np.ptp(values) / (limits[1] - limits[0])) if values.size else 0
                waveform_heights.append(height)
                next_memory += 10
            if snapshot_times and source_s >= snapshot_times[0]:
                moment = snapshot_times.pop(0)
                save_snapshot(source_s, f"waveform_{moment:04d}s.png")
            if source_s >= next_progress:
                progress = {"event": "progress", "source_s": source_s, "wall_s": wall_s,
                            "samples": dialog.replay.samples_consumed, "rss_mb": memory[-1]["rss_mb"],
                            "frame_interval_ms": percentiles(metrics["interval_ms"]), "lag_ms": frame["lag_ms"]}
                (report / "progress.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")
                print(json.dumps(progress), flush=True)
                frame_file.flush()
                next_progress += 60
            requested_s = args.duration_seconds or dialog.recording.duration_s
            if dialog.replay.finished or source_s >= min(requested_s, dialog.recording.duration_s):
                save_snapshot(source_s, "waveform_final.png")
                complete = dialog.replay.finished and dialog.replay.samples_consumed == dialog.recording.total_samples
                rss_baseline = next((row["rss_mb"] for row in memory if row["source_s"] >= 60), memory[0]["rss_mb"])
                result = {"complete": complete, "at_least_20_minutes": complete and source_s >= 1200,
                          "recording": str(args.run_dir.resolve()), "duration_s": dialog.recording.duration_s,
                          "source_s": source_s, "wall_s": wall_s, "speed": "1x",
                          "samples_consumed": dialog.replay.samples_consumed, "total_samples": dialog.recording.total_samples,
                          "sample_rate_hz": dialog.recording.sample_rate_hz,
                          "display_rates_hz": dialog.recording.display_rates, "display_passbands_hz": dialog.recording.passbands,
                          "frame_interval_ms": percentiles(metrics["interval_ms"]),
                          "ui_data_update_ms": percentiles(metrics["update_ms"]),
                          "qt_paint_ms": percentiles(paint_times), "replay_lag_ms": percentiles(metrics["lag_ms"]),
                          "frame_intervals_over_250ms": sum(value > 250 for value in metrics["interval_ms"]),
                          "frames": len(metrics["interval_ms"]), "max_curve_points": max_points,
                          "offscreen": args.offscreen, "max_queue_chunks": max_queue_size,
                          "spectrum_window_s": dialog.spectrum_settings.window_s,
                          "spectrum_refresh_s": dialog.spectrum_settings.refresh_s,
                          "spectrum_frames": len(spectrum_frames),
                          "spectrum_compute_ms": percentiles([item[1] for item in spectrum_frames]),
                          "spectrum_display_interval_ms": percentiles((np.diff(spectrum_wall_times) * 1000).tolist()),
                          "spectrum_source_intervals_s": np.unique(np.round(np.diff([item[0] for item in spectrum_frames])
                                                                          / dialog.recording.sample_rate_hz, 6)).tolist(),
                          "spectrum_frequency_hz": [float(dialog.replay.spectrum.frequency_hz[0]),
                                                    float(dialog.replay.spectrum.frequency_hz[-1])],
                          "spectrum_frequency_step_hz": dialog.recording.sample_rate_hz / dialog.replay.spectrum.window_samples,
                          "telemetry_refresh_ms": dialog.telemetry_refresh_s * 1000,
                          "telemetry_sources": {key: {"source": item.source, "samples": item.time_s.size,
                                                      "last_time_s": float(item.time_s[-1]),
                                                      "nan_count": int(np.isnan(item.values).sum())}
                                                for key, item in dialog.recording.telemetry.items()},
                          "final_readings": {key: label.text() for key, label in
                                             (*dialog.temperature_legends.items(), ("speed", dialog.speed_value))},
                          "y_axis_fixed": y_stable, "fixed_y_ranges": fixed_ranges,
                          "rss_baseline_after_warmup_mb": rss_baseline, "rss_final_mb": memory[-1]["rss_mb"],
                          "rss_peak_mb": max(row["rss_mb"] for row in memory),
                          "rss_growth_after_warmup_mb": memory[-1]["rss_mb"] - rss_baseline,
                          "memory_samples": memory, "screenshots": snapshots,
                          "waveform_height_samples": waveform_heights,
                          "waveform_height_median": {key: float(np.median([sample[key] for sample in waveform_heights
                                                                          if sample["source_s"] >= 60]))
                                                       for key in dialog.wave_plots} if source_s >= 60 else {}}
                result["checks"] = {"requested_duration_reached": source_s >= min(requested_s, dialog.recording.duration_s),
                                    "fixed_y_axis": y_stable,
                                    "bounded_plot_buffers": max_points <= 4096,
                                    "bounded_replay_queue": max_queue_size <= 50,
                                    "analysis_curves_reused": curves_reused,
                                    "spectrum_received": bool(spectrum_frames),
                                    "frame_p99_under_100ms": result["frame_interval_ms"]["p99"] < 100,
                                    "no_frame_gap_over_250ms": not result["frame_intervals_over_250ms"],
                                    "rss_growth_under_64mb": result["rss_growth_after_warmup_mb"] < 64}
                (report / "validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
                print(json.dumps({"event": "finished", "complete": complete, "source_s": source_s,
                                  "checks": result["checks"]}), flush=True)
                dialog.shutdown()
                dialog.close()
                page.close()
                app.quit()

        dialog.replay_timer.timeout.connect(observe)
        dialog.load_recording(args.run_dir)
        app.exec()
        dialog.shutdown()
        frame_file.close()
    pg.PlotWidget.paintEvent = original_paint
    return 0 if result and all(result["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
