"""从已归档的完整仿真波形导出频带目录与三类幅值模板。"""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.algorithms.spindle_band_diagnosis import (  # noqa: E402
    CHANNELS, SUMMARY_WINDOWS, band_changes, band_peaks, velocity_spectrum,
)


SUMMARY = "20261030_spindle_degradation_fusion_tcn_summary"
SOURCES = {
    "gap": ("20261029_20DOF_K10C10_sync_0to5um_21cases/generation", "gap_*", "gap_01p00um", "gap_05p00um"),
    "outer": ("20261029_F1F2_outer_pitting_0to4mm_20cases/generation/cases", "case_*", "case_01", "case_20"),
    "inner": ("20261030_F1F2_inner_pitting_0to4mm_21cases_beta_600_2048/generation/cases", "case_*", "case_01", "case_21"),
}
SAME_PEAK = {("gap", 110): 115, ("gap", 340): 345, ("outer", 865): 870}


def archived_peaks(path, ranges):
    with np.load(path) as record:
        indices = [next(i for i, value in enumerate(record["channel_names"]) if value.startswith(channel + "_"))
                   for channel in CHANNELS]
        frames = np.array_split(record["velocity_mm_s"][indices][:, record["formal_mask"]], SUMMARY_WINDOWS, axis=1)
        sample_rate = float(record["fs_hz"])
    return np.median([band_peaks(*velocity_spectrum(frame, sample_rate), ranges) for frame in frames], axis=0)


def ranges_for(bands):
    return [(CHANNELS.index(band["channel"]), band["low_hz"], band["high_hz"]) for band in bands]


def template_shape(features, healthy, band_channels, control_channels):
    """压低仿真中极弱背景幅值对比值的放大，保留同通道可辨的相对幅值变化。"""
    channels = np.r_[band_channels, control_channels]
    floor = np.array([np.quantile(healthy[channels == channel], .75) for channel in range(len(CHANNELS))])[channels]
    return band_changes(np.maximum(features, floor), 20 * np.log10(np.maximum(healthy, floor)),
                        band_channels, control_channels)[0]


def heldout_shapes(archive, catalog):
    bands, controls = catalog["bands"], catalog["controls"]
    ranges = ranges_for(bands + controls)
    result = {}
    for kind, (folder, _, healthy, holdout) in SOURCES.items():
        baseline = archived_peaks(archive / folder / healthy / "signal.npz", ranges)
        features = archived_peaks(archive / folder / holdout / "signal.npz", ranges)
        result[kind] = template_shape(features, baseline, np.array([item[0] for item in ranges[:len(bands)]]),
                                      np.array([item[0] for item in ranges[len(bands):]]))
    return result


def build_catalog(archive):
    with (archive / SUMMARY / "data/selected_bands.csv").open(encoding="utf-8-sig", newline="") as stream:
        bands = []
        for row in csv.DictReader(stream):
            low, high, kind = int(row["low_hz"]), int(row["high_hz"]), row["experiment"]
            bands.append({"low_hz": low, "high_hz": high, "channel": row["winning_channel"].split("_")[0],
                          "fault": kind, "group": f"{kind}_{SAME_PEAK.get((kind, low), low)}",
                          "theory": row["theory"] or row["historical"]})
    background = [(low, low + 5) for low in range(15, 2040, 5)
                  if all(low + 10 <= band["low_hz"] or low >= band["high_hz"] + 5 for band in bands)]
    ranges = ranges_for(bands) + [(channel, low, high) for channel in range(3) for low, high in background]
    base_by_kind, records_by_kind = {}, {}
    for kind, (folder, pattern, healthy, holdout) in SOURCES.items():
        directory = archive / folder
        base_by_kind[kind] = 20 * np.log10(archived_peaks(directory / healthy / "signal.npz", ranges))
        records_by_kind[kind] = {path.parent.name: archived_peaks(path, ranges)
                                 for path in sorted(directory.glob(f"{pattern}/signal.npz"))
                                 if path.parent.name not in (healthy, holdout)}
    n = len(bands)
    abs_changes = [np.abs(20 * np.log10(features[n:]) - base_by_kind[kind][n:])
                   for kind, records in records_by_kind.items() for features in records.values()]
    drift = np.quantile(abs_changes, .75, axis=0)
    baseline = np.median([values[n:] for values in base_by_kind.values()], axis=0)
    control_indices = []
    for channel in range(3):
        for region in np.array_split(np.arange(len(background)) + channel * len(background), 6):
            observable = region[baseline[region] >= np.quantile(baseline[region], .30)]
            control_indices.extend(sorted(observable, key=lambda index: drift[index])[:3])
    controls = [{"channel": CHANNELS[ranges[n + index][0]], "low_hz": ranges[n + index][1],
                 "high_hz": ranges[n + index][2]} for index in control_indices]
    selected = np.r_[np.arange(n), n + np.asarray(control_indices)]
    band_channels = np.array([channel for channel, _, _ in ranges[:n]])
    control_channels = np.array([CHANNELS.index(control["channel"]) for control in controls])
    templates = {kind: [{"case": case, "change_db": template_shape(features[selected],
                                                                    10 ** (base_by_kind[kind][selected] / 20),
                                                                    band_channels, control_channels).round(5).tolist()}
                        for case, features in records.items()] for kind, records in records_by_kind.items()}
    return {"version": "spindle_bands_20261030_v1", "source": SUMMARY, "bands": bands, "controls": controls,
            "template_floor": "per-channel 75th percentile of simulated healthy band peaks",
            "settings": {"target_rpm": 7000, "speed_tolerance_rpm": 5, "persistence_windows": 2,
                         "target_support": 3, "minimum_support": 2, "minimum_similarity": .72,
                         "minimum_margin": 6},
            "templates": templates}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "config/spindle_band_diagnosis.json")
    args = parser.parse_args()
    args.output.write_text(json.dumps(build_catalog(args.archive), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
