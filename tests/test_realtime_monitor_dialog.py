"""实时监测占位窗口：独立打开、通道选择和响应式布局。"""

import pytest
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLabel, QToolButton, QWidget, QWidgetAction

from app.pages.spindle_rotation_page import SpindleRotationPage
from core.services.spindle_monitoring_service import SpindleMonitoringService


pytestmark = pytest.mark.usefixtures("styled_application")


def settle_layout():
    QApplication.processEvents()
    QTest.qWait(20)
    QApplication.processEvents()


@pytest.fixture
def page(application, tmp_path):
    widget = SpindleRotationPage(SpindleMonitoringService(tmp_path / "spindle_store"))
    widget.ui_scale = 1.0
    widget.resize(1500, 1000)
    widget.show()
    settle_layout()
    yield widget
    if widget.realtime_dialog is not None:
        widget.realtime_dialog.close()
    widget.close()
    widget.deleteLater()
    QApplication.processEvents()


def open_monitor(page):
    page.realtime_button.click()
    settle_layout()
    return page.realtime_dialog


def grid_positions(dialog):
    keys = {frame: key for key, frame in dialog.plot_frames.items()}
    positions = {}
    for index in range(dialog.plot_grid.count()):
        frame = dialog.plot_grid.itemAt(index).widget()
        if frame in (dialog.empty_state, dialog.time_axis, dialog.frequency_axis,
                     dialog.temperature_time_axis, dialog.speed_time_axis, *dialog.plot_headers.values()):
            continue
        assert frame in keys, "绘图区布局存在不是占位框的残留项"
        assert not frame.isHidden(), "隐藏通道仍占用绘图区布局"
        positions[keys[frame]] = dialog.plot_grid.getItemPosition(index)
    return positions


def test_realtime_entry_keeps_original_plots_and_opens_while_busy(page):
    original_plots = dict(page.plots)
    assert set(original_plots) == {"waveform", "spectrum", "energy", "distribution"}
    assert page.realtime_dialog is None

    page._set_busy(True)
    assert page.realtime_button.isEnabled()
    dialog = open_monitor(page)

    assert dialog.isVisible() and dialog.isWindow()
    assert dialog.parentWidget() is page
    assert not dialog.isModal()
    assert page.plots == original_plots
    assert all(plot.isVisible() for plot in original_plots.values())
    assert all(check.isChecked() for check in dialog.channel_checks.values())
    assert dialog.waveform_check.isChecked() and dialog.spectrum_check.isChecked()
    assert dialog.time_axis.isVisible()
    assert dialog.time_axis.reference_plot is dialog.wave_plots["acc3"].plot
    assert [header.findChild(QLabel, "RealtimeGroupTitle").text()
            for header in dialog.plot_headers.values()] == ["波形", "频谱"]
    assert dialog.window_select.parentWidget() is dialog.time_axis
    assert dialog.frequency_axis.isVisible()
    assert dialog.frequency_axis.reference_plot is dialog.spectrum_plots["acc3"]
    assert dialog.temperature_time_axis.reference_widget is dialog.plot_contents[dialog.plot_frames["temperature"]]
    assert dialog.speed_time_axis.reference_widget is dialog.plot_contents[dialog.plot_frames["speed"]]
    assert dialog.temperature_window_select.parentWidget() is dialog.temperature_time_axis
    assert dialog.speed_window_select.parentWidget() is dialog.speed_time_axis
    assert all("\n" in frame.findChild(QLabel, "PlotTitle").text() for frame in dialog.plot_frames.values())
    page._set_busy(False)


def test_channel_menu_replaces_fixed_panel_and_defaults_to_all_selected(page):
    dialog = open_monitor(page)
    button = dialog.channel_button
    menu = dialog.channel_menu
    assert isinstance(button, QToolButton)
    assert button.text() == "显示通道"
    assert button.menu() is menu
    assert button.popupMode() == QToolButton.ToolButtonPopupMode.InstantPopup
    heading = dialog.layout().itemAt(0).layout()
    assert heading.indexOf(button) == heading.indexOf(dialog.stop_button) + 1
    assert button.geometry().left() > dialog.stop_button.geometry().right()
    assert button.geometry().center().y() == pytest.approx(dialog.stop_button.geometry().center().y(), abs=1)
    assert dialog.findChild(QWidget, "RealtimeChannelSelection") is None
    checks = (*dialog.channel_checks.values(), dialog.waveform_check, dialog.spectrum_check)
    menu_widgets = {action.defaultWidget() for action in menu.actions() if isinstance(action, QWidgetAction)}
    assert len(checks) == len(menu_widgets) == 8
    assert menu_widgets == set(checks)
    assert all(check.isChecked() for check in checks)
    assert not menu.isVisible()
    assert set(grid_positions(dialog)) == set(dialog.plot_frames)


def test_channel_menu_mouse_selection_stays_open_and_survives_reopen(page):
    dialog = open_monitor(page)
    menu = dialog.channel_menu
    checks = (*dialog.channel_checks.values(), dialog.waveform_check, dialog.spectrum_check)
    menu.popup(dialog.channel_button.mapToGlobal(QPoint(0, dialog.channel_button.height())))
    settle_layout()
    assert menu.isVisible()
    for check in checks:
        assert check.isVisible() and check.isChecked()
        QTest.mouseClick(check, Qt.MouseButton.LeftButton, pos=QPoint(8, check.height() // 2))
        settle_layout()
        assert not check.isChecked()
        assert menu.isVisible(), "选择通道后菜单应保持展开，便于继续选择"
    assert grid_positions(dialog) == {}
    assert dialog.empty_state.isVisible()

    menu.close()
    dialog.close()
    settle_layout()
    assert open_monitor(page) is dialog
    assert not any(check.isChecked() for check in checks)
    menu.popup(dialog.channel_button.mapToGlobal(QPoint(0, dialog.channel_button.height())))
    settle_layout()
    for check in checks:
        QTest.mouseClick(check, Qt.MouseButton.LeftButton, pos=QPoint(8, check.height() // 2))
        settle_layout()
        assert check.isChecked() and menu.isVisible()
    menu.close()
    assert set(grid_positions(dialog)) == set(dialog.plot_frames)
    assert not dialog.empty_state.isVisible()


def test_compact_controls_leave_equal_graph_heights_and_fill_available_space(page):
    dialog = open_monitor(page)
    dialog.resize(1920, 1000)
    settle_layout()
    heights = [frame.height() for frame in dialog.plot_frames.values()]
    assert max(heights) - min(heights) <= 1
    assert dialog.plot_scroll.verticalScrollBar().maximum() == 0
    assert dialog.plot_canvas.height() == dialog.plot_scroll.viewport().height()
    assert dialog.speed_time_axis.geometry().bottom() == dialog.plot_canvas.height() - 1
    assert dialog.time_axis.geometry().top() > max(
        dialog.plot_frames[f"{key}_waveform"].geometry().bottom() for key in dialog.wave_plots)
    assert not dialog.plot_headers["waveform"].isAncestorOf(dialog.window_select)


def test_realtime_window_is_single_instance_and_keeps_selection_on_reopen(page):
    dialog = open_monitor(page)
    dialog.channel_checks["acc2"].setChecked(False)
    dialog.waveform_check.setChecked(False)
    dialog.window_select.setCurrentIndex(dialog.window_select.findData(.5))
    dialog.temperature_window_select.setCurrentIndex(dialog.temperature_window_select.findData(300))
    dialog.speed_window_select.setCurrentIndex(dialog.speed_window_select.findData(10))
    dialog.showMaximized()
    settle_layout()
    assert dialog.isMaximized()

    dialog.close()
    settle_layout()
    assert not dialog.isVisible()
    assert open_monitor(page) is dialog
    assert not dialog.channel_checks["acc2"].isChecked()
    assert not dialog.waveform_check.isChecked()
    assert dialog.window_select.currentData() == .5
    assert dialog.temperature_window_select.currentData() == 300
    assert dialog.speed_window_select.currentData() == 10
    assert dialog.isMaximized()
    assert not dialog.isModal()
    assert open_monitor(page) is dialog


def test_channel_changes_remove_empty_rows_and_restore_all_placeholders(page):
    dialog = open_monitor(page)
    dialog.resize(1300, 800)
    for key in ("acc1", "acc3", "ntc1", "speed"):
        dialog.channel_checks[key].setChecked(False)
    settle_layout()

    positions = grid_positions(dialog)
    assert set(positions) == {"acc2_waveform", "acc2_spectrum", "temperature"}
    assert positions["acc2_waveform"] == (1, 0, 1, 1)
    assert positions["acc2_spectrum"] == (1, 1, 1, 1)
    assert positions["temperature"] == (3, 0, 1, 2)
    assert dialog.plot_grid.getItemPosition(dialog.plot_grid.indexOf(dialog.time_axis)) == (2, 0, 1, 1)
    assert dialog.plot_grid.getItemPosition(dialog.plot_grid.indexOf(dialog.frequency_axis)) == (2, 1, 1, 1)
    assert dialog.time_axis.reference_plot is dialog.wave_plots["acc2"].plot
    assert dialog.temperature_legends["ntc1"].isHidden()
    assert dialog.temperature_legends["rtd1"].isVisible()
    assert dialog.temperature_time_axis.reference_widget is dialog.plot_contents[dialog.plot_frames["temperature"]]
    assert dialog.speed_time_axis.isHidden()
    assert not dialog.empty_state.isVisible()

    dialog.waveform_check.setChecked(False)
    settle_layout()
    positions = grid_positions(dialog)
    assert positions == {"acc2_spectrum": (1, 0, 1, 2), "temperature": (3, 0, 1, 2)}
    assert dialog.time_axis.isHidden() and dialog.plot_grid.indexOf(dialog.time_axis) == -1
    assert dialog.frequency_axis.isVisible()
    assert dialog.plot_grid.getItemPosition(dialog.plot_grid.indexOf(dialog.frequency_axis)) == (2, 0, 1, 2)

    for check in dialog.channel_checks.values():
        check.setChecked(False)
    settle_layout()
    assert not grid_positions(dialog)
    assert dialog.empty_state.isVisible()
    assert dialog.plot_grid.count() == 1
    assert dialog.plot_grid.itemAt(0).widget() is dialog.empty_state
    assert all(frame.isHidden() for frame in dialog.plot_frames.values())
    for axis in (dialog.time_axis, dialog.frequency_axis, dialog.temperature_time_axis, dialog.speed_time_axis):
        assert axis.isHidden() and dialog.plot_grid.indexOf(axis) == -1
    assert all(header.isHidden() for header in dialog.plot_headers.values())

    dialog.channel_checks["ntc1"].setChecked(True)
    settle_layout()
    assert grid_positions(dialog) == {"temperature": (0, 0, 1, 2)}
    assert dialog.plot_frames["temperature"].width() == dialog.plot_canvas.width()
    assert dialog.temperature_time_axis.geometry().top() > dialog.plot_frames["temperature"].geometry().bottom()
    assert dialog.temperature_window_select.isVisible()
    assert not dialog.speed_window_select.isVisible()

    dialog.waveform_check.setChecked(True)
    for check in dialog.channel_checks.values():
        check.setChecked(True)
    settle_layout()
    assert set(grid_positions(dialog)) == set(dialog.plot_frames)
    assert not dialog.empty_state.isVisible()


def test_narrow_window_stacks_plots_without_horizontal_overflow(page):
    dialog = open_monitor(page)
    dialog.resize(700, 700)
    settle_layout()

    assert dialog.plot_scroll.viewport().width() < 800
    positions = grid_positions(dialog)
    assert len(positions) == 8
    assert {position[0] for position in positions.values()} == {1, 2, 3, 6, 7, 8, 10, 12}
    assert all(position[1:] == (0, 1, 1) for position in positions.values())
    assert dialog.plot_grid.getItemPosition(dialog.plot_grid.indexOf(dialog.time_axis)) == (4, 0, 1, 1)
    assert dialog.plot_grid.getItemPosition(dialog.plot_grid.indexOf(dialog.frequency_axis)) == (9, 0, 1, 1)
    assert dialog.plot_grid.getItemPosition(dialog.plot_grid.indexOf(dialog.temperature_time_axis)) == (11, 0, 1, 1)
    assert dialog.plot_grid.getItemPosition(dialog.plot_grid.indexOf(dialog.speed_time_axis)) == (13, 0, 1, 1)
    assert dialog.plot_scroll.horizontalScrollBar().maximum() == 0
    assert dialog.plot_scroll.widget().width() <= dialog.plot_scroll.viewport().width()

    dialog.resize(1300, 800)
    settle_layout()
    assert dialog.plot_scroll.viewport().width() >= 800
    positions = grid_positions(dialog)
    for key in ("acc1", "acc2", "acc3"):
        waveform = positions[f"{key}_waveform"]
        spectrum = positions[f"{key}_spectrum"]
        assert waveform[0] == spectrum[0]
        assert waveform[1:] == (0, 1, 1)
        assert spectrum[1:] == (1, 1, 1)
    assert positions["temperature"][1:] == (0, 1, 2)
    assert positions["speed"][1:] == (0, 1, 2)
    assert dialog.plot_grid.getItemPosition(dialog.plot_grid.indexOf(dialog.time_axis)) == (4, 0, 1, 1)
    assert dialog.plot_grid.getItemPosition(dialog.plot_grid.indexOf(dialog.frequency_axis)) == (4, 1, 1, 1)
    assert dialog.plot_grid.getItemPosition(dialog.plot_grid.indexOf(dialog.temperature_time_axis)) == (6, 0, 1, 2)
    assert dialog.plot_grid.getItemPosition(dialog.plot_grid.indexOf(dialog.speed_time_axis)) == (8, 0, 1, 2)


def test_scale_changes_preserve_selection_and_restore_placeholder_sizes(page):
    dialog = open_monitor(page)
    dialog.channel_checks["acc2"].setChecked(False)
    dialog.channel_checks["ntc1"].setChecked(False)
    dialog.waveform_check.setChecked(False)
    dialog.temperature_window_select.setCurrentIndex(dialog.temperature_window_select.findData(300))
    dialog.speed_window_select.setCurrentIndex(dialog.speed_window_select.findData(10))
    original_heights = {key: frame.minimumHeight() for key, frame in dialog.plot_frames.items()}
    expected_selection = {key: check.isChecked() for key, check in dialog.channel_checks.items()}

    for scale in (0.75, 2.0, 1.0):
        dialog.sync_scale(scale)
        dialog.resize(round(700 * scale), round(700 * scale))
        settle_layout()

        assert {key: check.isChecked() for key, check in dialog.channel_checks.items()} == expected_selection
        assert not dialog.waveform_check.isChecked() and dialog.spectrum_check.isChecked()
        assert dialog.temperature_window_select.currentData() == 300
        assert dialog.speed_window_select.currentData() == 10
        assert dialog.time_axis.isHidden() and dialog.plot_grid.indexOf(dialog.time_axis) == -1
        positions = grid_positions(dialog)
        assert set(positions) == {"acc1_spectrum", "acc3_spectrum", "temperature", "speed"}
        assert all(position[1:] == (0, 1, 1) for position in positions.values())
        assert dialog.plot_scroll.horizontalScrollBar().maximum() == 0
        assert dialog.plot_scroll.widget().width() <= dialog.plot_scroll.viewport().width()
        assert {key: frame.minimumHeight() for key, frame in dialog.plot_frames.items()} == {
            key: round(height * scale) for key, height in original_heights.items()
        }
