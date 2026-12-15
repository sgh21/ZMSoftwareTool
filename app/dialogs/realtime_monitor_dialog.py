"""加工过程实时监测：通道布局和实测振动的连续回放。"""

from time import perf_counter

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QSize, Qt, QThreadPool, QTimer
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QFrame, QGraphicsView, QGridLayout, QHBoxLayout,
    QLabel, QLayout, QMenu, QMessageBox, QScrollArea, QSizePolicy, QToolButton,
    QVBoxLayout, QWidget, QWidgetAction,
)

from app.resources import DISPLAY, PROJECT_ROOT, REALTIME_MONITOR, UiScale, fit_dialog, make_button, make_note
from app.spindle_band_widgets import ALARM_STATES, diagnosis_caption
from app.tasks import ServiceTask
from core.algorithms.realtime_spectrum import SpectrumSettings
from core.algorithms.realtime_vibration import PlotBuffer
from core.services.vibration_replay import WINDOWS, VibrationReplay, load_vibration_recording


CHANNELS = (
    ("acc1", "前轴承 Y · ACC1"),
    ("acc2", "前轴承 X · ACC2"),
    ("acc3", "台面 Y · ACC3"),
    ("ntc1", "轴承温度 · NTC1"),
    ("rtd1", "环境温度 · RTD1"),
    ("speed", "主轴转速"),
)
VIBRATION_TITLES = {"acc2": "前轴X", "acc1": "前轴Y", "acc3": "台面"}


class RealtimeTimeAxis(QWidget):
    """图框外的公共横轴，按实际绘图区位置对齐。"""

    def __init__(self, parent):
        super().__init__(parent)
        self.window_s = 5
        self.minimum, self.maximum, self.unit = -5, 0, "t/s"
        self.reference_plot = None
        self.reference_widget = None
        self.ui_scale = 1.0
        self.setFixedHeight(32)
        self.hide()

    def set_window(self, window_s):
        self.window_s = window_s
        self.set_range(-window_s, 0, "t/s")

    def set_range(self, minimum, maximum, unit):
        self.minimum, self.maximum, self.unit = minimum, maximum, unit
        self.update()

    def paintEvent(self, event):
        if self.reference_widget is None:
            return
        plot = self.reference_plot
        if plot is not None and plot.isVisible():
            bounds = plot.getViewBox().sceneBoundingRect()
            left = self.mapFromGlobal(plot.viewport().mapToGlobal(plot.mapFromScene(bounds.topLeft()))).x()
            right = self.mapFromGlobal(plot.viewport().mapToGlobal(plot.mapFromScene(bounds.topRight()))).x()
        else:
            # 尚未接入数据时也为纵轴预留宽度。
            widget = self.reference_widget
            axis_width = plot.getAxis("left").width() if plot is not None else 56 * self.ui_scale
            bounds = widget.rect().adjusted(round(axis_width) + 1, 0, -1, 0)
            left = self.mapFromGlobal(widget.mapToGlobal(bounds.topLeft())).x()
            right = self.mapFromGlobal(widget.mapToGlobal(bounds.topRight())).x()
        scale = self.ui_scale
        painter = QPainter(self)
        painter.setPen(QColor(DISPLAY["colors"]["border"]))
        line_y = round(8 * scale)
        # 单位横排在轴的右端，留一小段空隙避免与轴线重叠。
        painter.drawLine(left, line_y, right - round(32 * scale), line_y)
        metrics = self.fontMetrics()
        text_y = line_y + round(6 * scale) + metrics.ascent()
        span = self.maximum - self.minimum
        if self.unit == "f/Hz":
            step = 10 ** np.floor(np.log10(span))
            ticks = np.arange(np.ceil(self.minimum / step) * step, self.maximum + step * .01, step)
        else:
            ticks = np.linspace(self.minimum, self.maximum, 7 if self.window_s == 60 else 6)
        for value in ticks:
            x = round(left + (value - self.minimum) / span * (right - left))
            painter.drawLine(x, line_y, x, line_y + round(4 * scale))
            painter.setPen(QColor(DISPLAY["colors"]["inactive"]))
            text = f"{value:g}"
            text_width = metrics.horizontalAdvance(text)
            text_left = min(max(0, x - text_width // 2), self.width() - text_width)
            painter.drawText(text_left, text_y, text)
            painter.setPen(QColor(DISPLAY["colors"]["border"]))
        painter.setPen(QColor(DISPLAY["colors"]["inactive"]))
        painter.drawText(right - metrics.horizontalAdvance(self.unit) - round(5 * scale),
                         line_y + metrics.ascent() // 2, self.unit)


class RealtimeVibrationPlot(QWidget):
    """复用曲线与环形数组，只绘制最近窗口内的有限点。"""

    def __init__(self, color, parent):
        super().__init__(parent)
        self.buffers = {}
        self.buffer = None
        self.clipped = False
        self.plot = pg.PlotWidget(background="w")
        # 滚动曲线的包围框会缩小，完整擦除当前视口，避免边缘遗留旧像素。
        self.plot.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.plot.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.plot.showGrid(x=True, y=True, alpha=.18)
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        self.plot.enableAutoRange(x=False, y=False)
        for axis in ("left", "bottom"):
            self.plot.getAxis(axis).setTextPen(DISPLAY["colors"]["inactive"])
            self.plot.getAxis(axis).setPen(DISPLAY["colors"]["border"])
        bottom_axis = self.plot.getAxis("bottom")
        bottom_axis.setStyle(showValues=False)
        bottom_axis.setHeight(0)
        self.curves = [self.plot.plot(pen=pg.mkPen(color, width=1), antialias=False, connect="all")
                       for _ in range(2)]
        for curve in self.curves:
            curve.setClipToView(True)
            curve.setSkipFiniteCheck(True)
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plot, 0, 0)
        self.clipping_note = QLabel("峰值超出显示范围")
        self.clipping_note.setProperty("realtimeClipping", True)
        layout.addWidget(self.clipping_note, 0, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)
        self.clipping_note.hide()

    def configure(self, recording, channel, window_s):
        self.ranges = {window: recording.ranges[window][channel] for window in WINDOWS}
        self.buffers = {window: PlotBuffer(recording.sample_rate_hz, window) for window in WINDOWS}
        self.plot.setLabel("left", units=recording.unit, color=DISPLAY["colors"]["inactive"])
        self.set_window(window_s)

    def set_window(self, window_s):
        if self.buffers:
            self.buffer = self.buffers[window_s]
            self.plot.setXRange(-window_s, 0, padding=0)
            self.plot.setYRange(*self.ranges[window_s], padding=0)
            self.refresh()

    def append(self, values, channel):
        for window_s, samples in values.items():
            self.buffers[window_s].append_display(samples[channel])

    def refresh(self):
        segments = self.buffer.display_segments() if self.buffer is not None else []
        for index, curve in enumerate(self.curves):
            if index < len(segments):
                curve.setData(*segments[index])
            else:
                curve.clear()
        limits = self.plot.viewRange()[1]
        clipped = any(values.size and (values.min() < limits[0] or values.max() > limits[1]) for _, values in segments)
        if clipped != self.clipped:
            self.clipped = clipped
            self.clipping_note.setVisible(clipped)


class RealtimeMonitorDialog(QDialog):
    def __init__(self, parent, *, band_analyzer=None, band_reference_for=None):
        super().__init__(parent)
        self.setWindowTitle("实时监测")
        self.setObjectName("RealtimeMonitorDialog")
        self.setWindowFlags(
            Qt.WindowType.Window | Qt.WindowType.WindowMinMaxButtonsHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.ui_scale = parent.window().ui_scale
        self.two_columns = None
        self.recording = None
        self.replay = None
        self.replay_state = "empty"
        self.load_task = None
        self.elapsed_before_pause = 0.0
        self.play_started = 0.0
        self.last_frame_at = 0.0
        self.frame_stats = {}
        self.spectrum_settings = SpectrumSettings(**REALTIME_MONITOR["spectrum"])
        self.telemetry_refresh_s = REALTIME_MONITOR["telemetry_refresh_ms"] / 1000
        self.latest_spectrum = None
        self.band_analyzer = band_analyzer
        self.band_reference_for = band_reference_for
        self.latest_diagnosis = None
        self.alarm_regions = {}
        self.alarm_curves = {}
        self.alarm_ranges = {}
        self.spectrum_limits = {}
        self.last_telemetry_time = -np.inf
        self.replay_timer = QTimer(self)
        self.replay_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.replay_timer.setInterval(33)
        self.replay_timer.timeout.connect(self._update_replay)
        body = QVBoxLayout(self)
        body.setContentsMargins(20, 16, 20, 16)
        body.setSpacing(10)
        heading = QHBoxLayout()
        title = QLabel("加工过程实时监测")
        title.setProperty("monitorTitle", True)
        heading.addWidget(title)
        self.simulate_button = make_button("模拟采集", self._toggle_replay, True)
        heading.addWidget(self.simulate_button)
        self.stop_button = make_button("停止", self._stop_replay)
        self.stop_button.setEnabled(False)
        heading.addWidget(self.stop_button)
        self.channel_button = QToolButton()
        self.channel_button.setObjectName("SpindleSignalSelect")
        self.channel_button.setText("显示通道")
        self.channel_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.channel_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.channel_menu = QMenu(self.channel_button)
        self.channel_menu.setProperty("spindleMenu", True)
        self.channel_checks = {key: QCheckBox(text) for key, text in CHANNELS}
        self.waveform_check = QCheckBox("振动波形")
        self.spectrum_check = QCheckBox("振动频谱")
        ordered_keys = (*VIBRATION_TITLES, *(key for key, _ in CHANNELS[3:]))
        checks = [self.channel_checks[key] for key in ordered_keys]
        for check in (*checks, self.waveform_check, self.spectrum_check):
            if check is self.waveform_check:
                self.channel_menu.addSeparator()
            check.setChecked(True)
            action = QWidgetAction(self.channel_menu)
            action.setDefaultWidget(check)
            self.channel_menu.addAction(action)
        self.channel_button.setMenu(self.channel_menu)
        heading.addWidget(self.channel_button)
        heading.addStretch()
        self.replay_status = make_note("数据状态：尚未接入")
        heading.addWidget(self.replay_status)
        body.addLayout(heading)
        self.band_status = make_note("频带诊断 · 等待采集")
        self.band_status.setVisible(band_analyzer is not None)
        body.addWidget(self.band_status)

        self.plot_scroll = QScrollArea()
        self.plot_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.plot_scroll.setWidgetResizable(True)
        self.plot_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.plot_scroll.setObjectName("RealtimePlotScroll")
        self.plot_canvas = QWidget()
        self.plot_canvas.setObjectName("RealtimePlotCanvas")
        self.plot_grid = QGridLayout(self.plot_canvas)
        self.plot_grid.setContentsMargins(0, 0, 0, 0)
        self.plot_grid.setSpacing(8)
        self.plot_grid.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self.plot_scroll.setWidget(self.plot_canvas)
        body.addWidget(self.plot_scroll, 1)

        self.plot_frames = {}
        self.wave_plots = {}
        self.spectrum_plots = {}
        self.spectrum_curves = {}
        self.plot_messages = {}
        self.plot_contents = {}
        for index, (key, text) in enumerate(CHANNELS[:3]):
            for kind, name in (("waveform", "波形"), ("spectrum", "频谱")):
                self.plot_frames[f"{key}_{kind}"] = self._placeholder(VIBRATION_TITLES[key])
                self.plot_frames[f"{key}_{kind}"].setToolTip(f"{text} · {name}")
            frame = self.plot_frames[f"{key}_waveform"]
            self.wave_plots[key] = RealtimeVibrationPlot(
                (DISPLAY["colors"]["action"], DISPLAY["colors"]["axis_y"], DISPLAY["colors"]["axis_z"])[index], frame)
            self.plot_contents[frame].layout().addWidget(self.wave_plots[key], 0, 0)
            self.wave_plots[key].hide()
            spectrum = self._live_plot(self.plot_frames[f"{key}_spectrum"], "mm/s")
            self.spectrum_plots[key] = spectrum
            color = ("action", "axis_y", "axis_z")[index]
            self.spectrum_curves[key] = spectrum.plot(pen=pg.mkPen(DISPLAY["colors"][color], width=1), antialias=False)
        self.plot_frames["temperature"] = self._placeholder("温度趋势")
        self.plot_frames["speed"] = self._placeholder("主轴转速")
        self.trend_plots = {key: self._live_plot(self.plot_frames[key], unit)
                            for key, unit in (("temperature", "℃"), ("speed", "r/min"))}
        self.trend_curves = {}
        for key, group, color in (("ntc1", "temperature", "action"), ("rtd1", "temperature", "axis_z"),
                                  ("speed", "speed", "action")):
            self.trend_curves[key] = self.trend_plots[group].plot(
                pen=pg.mkPen(DISPLAY["colors"][color], width=1), connect="finite", antialias=False)
        self.time_axis = RealtimeTimeAxis(self.plot_canvas)
        self.frequency_axis = RealtimeTimeAxis(self.plot_canvas)
        self.frequency_axis.set_range(self.spectrum_settings.min_hz, self.spectrum_settings.max_hz, "f/Hz")
        self.temperature_time_axis = RealtimeTimeAxis(self.plot_canvas)
        self.speed_time_axis = RealtimeTimeAxis(self.plot_canvas)
        self.window_select = self._window_selector("振动", (.5, 1, 5), 1)
        self.temperature_window_select = self._window_selector("温度", (10, 60, 300), 60)
        self.speed_window_select = self._window_selector("转速", (10, 60, 300), 60)
        for axis, selector in ((self.time_axis, self.window_select),
                               (self.temperature_time_axis, self.temperature_window_select),
                               (self.speed_time_axis, self.speed_window_select)):
            axis_layout = QHBoxLayout(axis)
            axis_layout.setContentsMargins(0, 0, 0, 0)
            axis_layout.addWidget(selector, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            axis_layout.addStretch()
        self.plot_headers = {}
        for kind, text in (("waveform", "波形"), ("spectrum", "频谱")):
            header = QWidget(self.plot_canvas)
            header_layout = QGridLayout(header)
            header_layout.setContentsMargins(0, 0, 0, 0)
            label = QLabel(text)
            label.setObjectName("RealtimeGroupTitle")
            label.setProperty("realtimeHeading", True)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            header_layout.addWidget(label, 0, 0)
            header.setFixedHeight(24)
            header.hide()
            self.plot_headers[kind] = header
        legend = QWidget()
        legend_layout = QHBoxLayout(legend)
        legend_layout.setContentsMargins(0, 0, 0, 0)
        legend_layout.setSpacing(12)
        self.temperature_legends = {}
        for (key, text), color in zip(CHANNELS[3:5], ("action", "axis_z")):
            label = QLabel(f'<span style="color:{DISPLAY["colors"][color]}">━━</span> {text}')
            label.setProperty("realtimeLegend", True)
            legend_layout.addWidget(label)
            self.temperature_legends[key] = label
        self.plot_contents[self.plot_frames["temperature"]].layout().addWidget(
            legend, 0, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)
        self.speed_value = QLabel("— r/min")
        self.speed_value.setProperty("realtimeLegend", True)
        self.speed_value.hide()
        self.plot_contents[self.plot_frames["speed"]].layout().addWidget(
            self.speed_value, 0, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)
        self.empty_state = make_note("请选择要显示的通道或振动图表类型")
        self.empty_state.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_state.setParent(self.plot_canvas)
        self.empty_state.hide()

        # 保存设计尺寸，后续跟随主窗口缩放时始终从原值计算。
        self.ui_metrics = UiScale(self)
        fit_dialog(self, 1400, 900)
        self.ui_metrics.apply(self.ui_scale)
        self.setMinimumSize(QSize(round(640 * self.ui_scale), round(420 * self.ui_scale)))
        available = self.screen().availableGeometry()
        self.resize(self.size().boundedTo(QSize(round(available.width() * .9), round(available.height() * .9))))
        self.move(available.center() - self.rect().center())
        for check in (*self.channel_checks.values(), self.waveform_check, self.spectrum_check):
            check.toggled.connect(self._rebuild_layout)
        self.plot_scroll.viewport().installEventFilter(self)
        for selector in (self.window_select, self.temperature_window_select, self.speed_window_select):
            selector.currentIndexChanged.connect(self._set_plot_window)
        self._set_plot_window()
        self._rebuild_layout()

    def _window_selector(self, title, windows, default):
        selector = QComboBox()
        selector.setProperty("robotInput", True)
        selector.setProperty("realtimeWindow", True)
        selector.setFixedWidth(80)
        selector.setToolTip(f"{title}显示窗口")
        selector.setAccessibleName(f"{title}显示窗口")
        for window in windows:
            selector.addItem(f"{window:g} 秒", window)
        selector.setCurrentIndex(selector.findData(default))
        return selector

    def _live_plot(self, frame, unit):
        plot = pg.PlotWidget(background="w")
        plot.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        plot.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        plot.showGrid(x=True, y=True, alpha=.18)
        plot.setMouseEnabled(x=False, y=False)
        plot.setMenuEnabled(False)
        plot.hideButtons()
        plot.enableAutoRange(x=False, y=False)
        for axis in ("left", "bottom"):
            plot.getAxis(axis).setTextPen(DISPLAY["colors"]["inactive"])
            plot.getAxis(axis).setPen(DISPLAY["colors"]["border"])
            plot.getAxis(axis).enableAutoSIPrefix(False)
        plot.setLabel("left", units=unit, color=DISPLAY["colors"]["inactive"])
        plot.getAxis("bottom").setStyle(showValues=False)
        plot.getAxis("bottom").setHeight(0)
        self.plot_contents[frame].layout().addWidget(plot, 0, 0)
        plot.hide()
        return plot

    def _placeholder(self, title):
        frame = QFrame(self.plot_canvas)
        frame.setProperty("realtimePlot", True)
        frame.hide()
        frame.setMinimumHeight(120)
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)
        label = QLabel("\n".join(title))
        label.setObjectName("PlotTitle")
        label.setProperty("realtimeVerticalTitle", True)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setFixedWidth(26)
        label.setToolTip(title)
        label.setAccessibleName(title)
        layout.addWidget(label)
        content = QWidget()
        content_layout = QGridLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(content, 1)
        message = make_note("数据显示区域\n尚未接入数据")
        message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        content_layout.addWidget(message, 0, 0)
        self.plot_messages[frame] = message
        self.plot_contents[frame] = content
        return frame

    def _toggle_replay(self):
        if self.replay_state == "playing":
            self.elapsed_before_pause = self.replay_elapsed_s()
            self.replay_timer.stop()
            self.replay_state = "paused"
            self.simulate_button.setText("继续模拟")
            self.replay_status.setText("模拟采集已暂停")
        elif self.replay_state == "paused":
            self.play_started = perf_counter()
            self.last_frame_at = self.play_started
            self.replay_state = "playing"
            self.simulate_button.setText("暂停模拟")
            self.replay_timer.start()
        else:
            folder = QFileDialog.getExistingDirectory(self, "选择完整的振动采集目录", str(PROJECT_ROOT / "data/spindle_error"))
            if folder:
                self.load_recording(folder)

    def load_recording(self, folder):
        self._stop_replay()
        self.latest_spectrum = None
        self.spectrum_limits.clear()
        for curve in (*self.spectrum_curves.values(), *self.trend_curves.values()):
            curve.setData([], [])
        for key, plot in self.spectrum_plots.items():
            plot.hide()
            message = self.plot_messages[self.plot_frames[f"{key}_spectrum"]]
            message.setText("准备频谱数据")
            message.show()
        self.replay_state = "loading"
        self.simulate_button.setEnabled(False)
        self.stop_button.setEnabled(False)
        task = ServiceTask(lambda progress: load_vibration_recording(folder, progress))
        self.load_task = task
        task.signals.progress.connect(lambda percent, message: self.replay_status.setText(f"准备数据 {percent}% · {message}"))
        task.signals.completed.connect(self._recording_ready)
        task.signals.failed.connect(self._replay_failed)
        QThreadPool.globalInstance().start(task)

    def _recording_ready(self, recording):
        self.load_task = None
        self.recording = recording
        reference = self.band_reference_for(recording) if self.band_reference_for else None
        try:
            self.replay = VibrationReplay(recording, self.spectrum_settings, band_analyzer=self.band_analyzer,
                                          band_reference=reference)
        except ValueError as error:
            self._replay_failed(str(error))
            return
        window_s = self.window_select.currentData()
        for channel, (key, _) in enumerate(CHANNELS[:3]):
            frame = self.plot_frames[f"{key}_waveform"]
            self.plot_messages[frame].hide()
            self.wave_plots[key].configure(recording, channel, window_s)
            self.wave_plots[key].show()
            spectrum = self.spectrum_plots[key]
            frequency = self.replay.spectrum.frequency_hz
            spectrum.setXRange(float(frequency[0]), float(frequency[-1]), padding=0)
            spectrum.setYRange(0, 1, padding=0)
            spectrum.setToolTip(
                f"速度单边峰值幅值 · mm/s\nHann 窗 {self.spectrum_settings.window_s:g} s；"
                f"每 {self.spectrum_settings.refresh_s * 1000:g} ms 更新；"
                f"频点间隔 {recording.sample_rate_hz / self.replay.spectrum.window_samples:g} Hz")
            spectrum.show()
            message = self.plot_messages[self.plot_frames[f"{key}_spectrum"]]
            message.setText("等待完整频谱窗口")
            message.show()
            message.raise_()
        self.frequency_axis.set_range(float(frequency[0]), float(frequency[-1]), "f/Hz")
        if self.band_analyzer is not None:
            available = self.replay.band_monitor is not None
            self.band_status.setText("频带诊断 · 等待完整窗口" if available else
                                     "频带诊断 · 频谱范围或采样窗口不匹配" if reference else
                                     "频带诊断 · 待匹配同工况健康基线")
        self._configure_telemetry()
        self._set_plot_window()
        self.replay.start()
        self.elapsed_before_pause = 0.0
        self.play_started = self.last_frame_at = perf_counter()
        self.replay_state = "playing"
        self.simulate_button.setEnabled(True)
        self.simulate_button.setText("暂停模拟")
        self.stop_button.setEnabled(True)
        self.replay_timer.start()
        if not self.isVisible():
            self._toggle_replay()

    def _set_plot_window(self):
        window_s = self.window_select.currentData()
        self.time_axis.set_window(window_s)
        for key, text in CHANNELS[:3]:
            plot = self.wave_plots[key]
            plot.set_window(window_s)
            if self.recording is not None:
                title = self.plot_frames[f"{key}_waveform"].findChild(QLabel, "PlotTitle")
                title.setToolTip(f"{text} · 最近 {window_s} 秒\n"
                                 f"原始 {self.recording.sample_rate_hz:g} Hz；显示 {self.recording.display_rates[window_s]:g} Hz；"
                                 f"显示带宽 ≤ {self.recording.passbands[window_s]:g} Hz。纵轴按实测常规幅值固定；"
                                 "超出范围的峰值明确标记，数据和原始采样率保留。")
        for key, selector, axis in (("temperature", self.temperature_window_select, self.temperature_time_axis),
                                    ("speed", self.speed_window_select, self.speed_time_axis)):
            duration = selector.currentData()
            self.trend_plots[key].setXRange(-duration, 0, padding=0)
            axis.set_window(duration)
        self._refresh_telemetry(force=True)

    def _configure_telemetry(self):
        for key, members in (("temperature", ("ntc1", "rtd1")), ("speed", ("speed",))):
            plot = self.trend_plots[key]
            series = [self.recording.telemetry[name] for name in members if name in self.recording.telemetry]
            plot.setVisible(bool(series))
            message = self.plot_messages[self.plot_frames[key]]
            message.setText("该记录没有实测温度数据" if key == "temperature" else "该记录没有实测转速数据")
            message.setVisible(not series)
            values = np.concatenate([item.values[np.isfinite(item.values)] for item in series]) if series else np.array([])
            if values.size:
                lower, upper = float(values.min()), float(values.max())
                if key == "temperature":
                    center = (lower + upper) / 2
                    span = max(5, upper - lower + 1)
                    limits = (np.floor(center - span / 2), np.ceil(center + span / 2))
                else:
                    limits = (min(0, lower * 1.1), max(100, upper * 1.1))
                plot.setYRange(*limits, padding=0)
            else:
                plot.setYRange(0, 50 if key == "temperature" else 100, padding=0)
        self.speed_value.show()
        self.last_telemetry_time = -np.inf

    def _refresh_telemetry(self, force=False):
        if self.recording is None or self.replay is None:
            return
        now = self.replay.samples_consumed / self.recording.sample_rate_hz + self.recording.segments[0].time_start_s
        if not force and now - self.last_telemetry_time < self.telemetry_refresh_s:
            return
        self.last_telemetry_time = now
        for key, title in CHANNELS[3:]:
            curve = self.trend_curves[key]
            curve.setVisible(self.channel_checks[key].isChecked())
            series = self.recording.telemetry.get(key)
            value = np.nan
            if series is not None:
                selector = self.speed_window_select if key == "speed" else self.temperature_window_select
                window_s = selector.currentData()
                stop = series.time_s.searchsorted(now, side="right")
                start = series.time_s.searchsorted(now - window_s)
                curve.setData(series.time_s[start:stop] - now, series.values[start:stop])
                if stop and now - series.time_s[stop - 1] <= series.stale_after_s:
                    value = series.values[stop - 1]
            else:
                curve.setData([], [])
            if key == "speed":
                text = f"{value:.1f}" if np.isfinite(value) else "—"
                label = self.speed_value
                label.setText(f"{text} r/min")
            else:
                text = f"{value:.2f}" if np.isfinite(value) else "—"
                label = self.temperature_legends[key]
                color = DISPLAY["colors"]["action" if key == "ntc1" else "axis_z"]
                label.setText(f'<span style="color:{color}">━━</span> {title} · {text} ℃')
            label.setToolTip((series.source if series is not None else "记录中无此实测通道")
                             + ("" if np.isfinite(value) else "\n当前无有效读数或已超过采样等待时间"))

    def _refresh_spectrum(self):
        if self.latest_spectrum is None:
            return
        for channel, key in enumerate(self.wave_plots):
            plot = self.spectrum_plots[key]
            if not plot.isVisible():
                continue
            amplitude = self.latest_spectrum.amplitude_mm_s[channel]
            frequency = self.replay.spectrum.frequency_hz
            self.spectrum_curves[key].setData(frequency, amplitude)
            if key in self.alarm_curves:
                marked = np.zeros(frequency.size, dtype=bool)
                for low, high in self.alarm_ranges[key]:
                    marked |= (frequency >= low) & (frequency < high)
                self.alarm_curves[key].setData(frequency, np.where(marked, amplitude, np.nan), connect="finite")
            peak = float(amplitude.max())
            if key not in self.spectrum_limits or peak > self.spectrum_limits[key]:
                # 仅峰值越界时扩大，避免逐帧自动缩放；新记录重新确定范围。
                self.spectrum_limits[key] = max(peak * 1.2, .001)
                plot.setYRange(0, self.spectrum_limits[key], padding=0)
            self.plot_messages[self.plot_frames[f"{key}_spectrum"]].hide()

    def _show_diagnosis(self, result):
        self.latest_diagnosis = result
        ranges = {key: [(band["low_hz"], band["high_hz"]) for band in (result or {}).get("bands", [])
                        if band["alarm"] and band["channel"].lower() == key]
                  for key in self.spectrum_plots}
        color = DISPLAY["colors"]["error"]
        for key, intervals in ranges.items():
            if intervals == self.alarm_ranges.get(key, []):
                continue
            plot = self.spectrum_plots[key]
            for marker in self.alarm_regions.pop(key, []):
                plot.removeItem(marker)
            curve = self.alarm_curves.pop(key, None)
            if curve is not None:
                plot.removeItem(curve)
            if intervals:
                alarm_brush = QColor(color)
                alarm_brush.setAlpha(48)
                regions = [pg.LinearRegionItem(interval, movable=False, brush=pg.mkBrush(alarm_brush),
                                               pen=pg.mkPen(color)) for interval in intervals]
                for region in regions:
                    region.setZValue(-1)
                    plot.addItem(region, ignoreBounds=True)
                self.alarm_regions[key] = regions
                curve = pg.PlotCurveItem(pen=pg.mkPen(color, width=2))
                plot.addItem(curve, ignoreBounds=True)
                self.alarm_curves[key] = curve
        self.alarm_ranges = ranges
        if result is None:
            self.band_status.setText("频带诊断 · 等待采集")
            self.band_status.setStyleSheet("")
            return
        details = diagnosis_caption(result)
        if result.get("probabilities") is not None:
            chosen = result["fault"] or "normal"
            details += f" · 合成概率 {result['probabilities'][chosen]:.2%}"
        if details == result["title"]:
            details = ""
        self.band_status.setText("频带诊断 · " + result["title"] + (" · " + details if details else ""))
        self.band_status.setStyleSheet(f"color: {color};" if result["status"] in ALARM_STATES else "")

    def replay_elapsed_s(self):
        return self.elapsed_before_pause + (perf_counter() - self.play_started if self.replay_state == "playing" else 0.0)

    def _update_replay(self):
        started = perf_counter()
        elapsed = min(self.replay_elapsed_s(), self.recording.duration_s)
        try:
            chunks = self.replay.poll(elapsed)
        except Exception as error:
            self._replay_failed(str(error))
            return
        spectrum = None
        diagnosis = None
        for chunk in chunks:
            for channel, (key, _) in enumerate(CHANNELS[:3]):
                self.wave_plots[key].append(chunk.values, channel)
            if chunk.spectrum is not None:
                spectrum = chunk.spectrum
            if chunk.diagnosis is not None:
                diagnosis = chunk.diagnosis
        if chunks:
            for plot in self.wave_plots.values():
                if plot.isVisible():
                    plot.refresh()
        if diagnosis is not None:
            self._show_diagnosis(diagnosis)
        if spectrum is not None:
            self.latest_spectrum = spectrum
            self._refresh_spectrum()
        self._refresh_telemetry()
        source_s = self.replay.samples_consumed / self.recording.sample_rate_hz
        self.frame_stats = {"interval_ms": (started - self.last_frame_at) * 1000,
                            "update_ms": (perf_counter() - started) * 1000,
                            "source_s": source_s, "lag_ms": (elapsed - source_s) * 1000}
        self.last_frame_at = started
        self.replay_status.setText(f"1× 模拟 · {int(source_s) // 60:02d}:{int(source_s) % 60:02d}"
                                  f" / {int(self.recording.duration_s) // 60:02d}:{int(self.recording.duration_s) % 60:02d}")
        if self.replay.finished:
            self.elapsed_before_pause = self.recording.duration_s
            self.replay_state = "finished"
            self.replay_timer.stop()
            self.simulate_button.setText("模拟采集")
            self.replay_status.setText(f"完整回放结束 · {self.recording.duration_s / 60:.2f} min")

    def _stop_replay(self):
        self.replay_timer.stop()
        if self.replay is not None:
            self.replay.close()
        self.replay = None
        self.replay_state = "empty"
        self.simulate_button.setText("模拟采集")
        self.stop_button.setEnabled(False)
        self.replay_status.setText("模拟采集已停止")
        self._show_diagnosis(None)

    def shutdown(self):
        self._stop_replay()

    def _replay_failed(self, message):
        self.load_task = None
        self._stop_replay()
        self.replay_state = "error"
        self.simulate_button.setEnabled(True)
        self.replay_status.setText("数据准备或回放失败")
        QMessageBox.warning(self, "模拟采集失败", message)

    def closeEvent(self, event):
        if self.replay_state == "playing":
            self._toggle_replay()
        super().closeEvent(event)

    def reject(self):
        if self.replay_state == "playing":
            self._toggle_replay()
        super().reject()

    def _rebuild_layout(self):
        self.two_columns = self.plot_scroll.viewport().width() >= round(800 * self.ui_scale)
        while self.plot_grid.count():
            self.plot_grid.takeAt(0).widget().hide()
        for row in range(self.plot_grid.rowCount()):
            self.plot_grid.setRowStretch(row, 0)
        columns = 2 if self.two_columns else 1
        self.plot_grid.setColumnStretch(0, 1)
        self.plot_grid.setColumnStretch(1, int(self.two_columns))
        rows = []
        selected = [key for key in VIBRATION_TITLES if self.channel_checks[key].isChecked()]
        kinds = [kind for kind, check in (("waveform", self.waveform_check), ("spectrum", self.spectrum_check))
                 if check.isChecked()]
        if selected and "waveform" in kinds:
            self.time_axis.reference_plot = self.wave_plots[selected[-1]].plot
            self.time_axis.reference_widget = self.plot_contents[self.plot_frames[f"{selected[-1]}_waveform"]]
        if selected and "spectrum" in kinds:
            self.frequency_axis.reference_plot = self.spectrum_plots[selected[-1]]
            self.frequency_axis.reference_widget = self.plot_contents[self.plot_frames[f"{selected[-1]}_spectrum"]]
        if selected and kinds:
            if self.two_columns and len(kinds) == 2:
                rows.append([self.plot_headers[kind] for kind in kinds])
                rows.extend([self.plot_frames[f"{key}_{kind}"] for kind in kinds] for key in selected)
                rows.append([self.time_axis, self.frequency_axis])
            else:
                for kind in kinds:
                    rows.append([self.plot_headers[kind]])
                    rows.extend([self.plot_frames[f"{key}_{kind}"]] for key in selected)
                    rows.append([self.time_axis if kind == "waveform" else self.frequency_axis])
        for key, label in self.temperature_legends.items():
            label.setVisible(self.channel_checks[key].isChecked())
        for key, selected, axis in (
                ("temperature", any(self.channel_checks[key].isChecked() for key, _ in CHANNELS[3:5]),
                 self.temperature_time_axis),
                ("speed", self.channel_checks["speed"].isChecked(), self.speed_time_axis)):
            if selected:
                axis.reference_widget = self.plot_contents[self.plot_frames[key]]
                axis.reference_plot = self.trend_plots[key]
                rows.extend(([self.plot_frames[key]], [axis]))
        graph_frames = set(self.plot_frames.values())
        for row, plots in enumerate(rows or [[self.empty_state]]):
            for column, plot in enumerate(plots):
                self.plot_grid.addWidget(plot, row, column, 1, columns if len(plots) == 1 else 1)
                plot.show()
            self.plot_grid.setRowStretch(row, int(plots[0] in graph_frames or plots[0] is self.empty_state))
        for wave in self.wave_plots.values():
            wave.plot.getAxis("left").setWidth(round(56 * self.ui_scale))
            if wave.isVisible() and wave.buffer is not None:
                wave.refresh()
        for plot in (*self.spectrum_plots.values(), *self.trend_plots.values()):
            plot.getAxis("left").setWidth(round(80 * self.ui_scale))
        if self.replay is not None:
            self._refresh_spectrum()
            self._refresh_telemetry(force=True)
        for axis in (self.time_axis, self.frequency_axis, self.temperature_time_axis, self.speed_time_axis):
            axis.ui_scale = self.ui_scale
            axis.update()

    def sync_scale(self, scale):
        if scale != self.ui_scale:
            self.ui_scale = scale
            self.ui_metrics.apply(scale)
            self.setMinimumSize(round(640 * scale), round(420 * scale))
            self._rebuild_layout()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Resize:
            if (watched.width() >= round(800 * self.ui_scale)) != self.two_columns:
                self._rebuild_layout()
        return super().eventFilter(watched, event)
