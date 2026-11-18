"""读取同次采集中的真实温度和转速，保留各自时间轴与缺测。"""

from dataclasses import dataclass
import csv
import io
import lzma
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TelemetrySeries:
    time_s: np.ndarray
    values: np.ndarray
    stale_after_s: float
    source: str


def _series(time_s, values, interval_s: float, source: str) -> TelemetrySeries:
    time_s = np.asarray(time_s, dtype=float)
    values = np.asarray(values, dtype=float).copy()
    if (time_s.ndim != 1 or values.shape != time_s.shape or not time_s.size
            or not np.isfinite(time_s).all() or np.any(np.diff(time_s) <= 0)):
        raise ValueError(f"温度或转速时间轴无效：{source}")
    values[~np.isfinite(values)] = np.nan
    gaps = np.flatnonzero(np.diff(time_s) > interval_s * 1.5) + 1
    if gaps.size:
        # 只添加断线标记，所有真实点的时间和值均保持原样。
        gap_times = time_s[gaps - 1] + interval_s
        time_s = np.insert(time_s, gaps, gap_times)
        values = np.insert(values, gaps, np.nan)
    return TelemetrySeries(time_s, values, max(.5, 3 * interval_s), source)


def _temperature(folder: Path, rows: list[dict], files: dict[str, Path],
                 group: dict, physical_name: str, sensor_id: str) -> TelemetrySeries | None:
    kind = group["signal_type"]
    records = sorted((row for row in rows if row["signal_type"] == kind),
                     key=lambda row: int(row["sample_start_index"]))
    if not records:
        return None
    rate = float(group["settings"]["sample_rate_hz"])
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError(f"温度采样频率无效：{sensor_id}")
    times, values = [], []
    for row in records:
        filename = row["data_file"]
        if filename not in files:
            raise ValueError(f"温度分片缺失：{filename}")
        with lzma.open(files[filename], "rb") as stream:
            payload = stream.read()
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            channels = [str(value) for value in archive["channels"].reshape(-1)]
            actual_kind = str(archive["signal_type"].reshape(-1)[0])
            unit = str(archive["unit"].reshape(-1)[0])
            actual_rate = float(archive["sample_rate_hz"].reshape(-1)[0])
            time_s = np.asarray(archive["time_s"], dtype=float)
            data = np.asarray(archive["data"], dtype=float)
        if actual_kind != kind or unit != "degC" or channels.count(physical_name) != 1:
            raise ValueError(f"温度分片通道、类型或单位不一致：{filename}")
        if not np.isclose(actual_rate, rate) or data.shape != (len(channels), time_s.size):
            raise ValueError(f"温度分片采样频率或形状不一致：{filename}")
        times.append(time_s)
        values.append(data[channels.index(physical_name)])
    source = f"{folder.name}/{files[records[0]['data_file']].parent.name} · {sensor_id} · {physical_name} · degC"
    if kind == "temperature_ntc":
        source += "；串口轮询计时，按记录相对时间对齐，非严格硬件同步"
    return _series(np.concatenate(times), np.concatenate(values), 1 / rate, source)


def load_realtime_telemetry(folder: Path, manifest: dict) -> dict[str, TelemetrySeries]:
    """预扫后台调用；没有可选源时省略，不用目标转速或其他值代替实测。"""
    folder = Path(folder)
    result = {}
    sensors = []
    for group in manifest.get("configuration", {}).get("groups", []):
        for channel in group["channels"]:
            sensor_id = channel.get("sensor", {}).get("sensor_id")
            if sensor_id in ("NTC1", "RTD1"):
                expected = "temperature_ntc" if sensor_id == "NTC1" else "temperature_rtd"
                if group["signal_type"] != expected or any(item[2] == sensor_id for item in sensors):
                    raise ValueError(f"温度传感器映射不明确：{sensor_id}")
                sensors.append((group, channel["physical_name"], sensor_id))
    if sensors:
        with (folder / "segment_records.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        files = {path.name: path for path in folder.rglob("*.npz.xz")}
        for group, physical_name, sensor_id in sensors:
            series = _temperature(folder, rows, files, group, physical_name, sensor_id)
            if series is not None:
                result[sensor_id.lower()] = series

    declared_csv = manifest.get("spindle_control", {}).get("telemetry_csv")
    speed_path = folder / (declared_csv or "spindle_telemetry.csv")
    if not speed_path.exists():
        if declared_csv:
            raise ValueError(f"转速遥测文件缺失：{declared_csv}")
        return result
    with speed_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"time_s", "actual_speed_rpm"}.issubset(reader.fieldnames or []):
            raise ValueError(f"转速遥测缺少 time_s 或 actual_speed_rpm：{speed_path.name}")
        rows = list(reader)
    if rows:
        times = np.array([float(row["time_s"]) for row in rows])
        values = np.array([float(row["actual_speed_rpm"]) if row["actual_speed_rpm"] else np.nan
                           for row in rows])
        valid = np.array([str(row.get("speed_ok", "true")).lower() in ("true", "1") for row in rows])
        values[~valid] = np.nan
        interval = float(np.median(np.diff(times))) if times.size > 1 else .1
        result["speed"] = _series(times, values, interval,
                                  f"{speed_path.name} · actual_speed_rpm / speed_ok · r/min")
    return result
