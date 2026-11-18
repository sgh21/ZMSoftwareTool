"""人工曲线验证实时绘图擦除，不把测试曲线当作实测采集结果。"""

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QObject, QPointF, QRect
from PyQt6.QtGui import QRegion
from PyQt6.QtTest import QTest

from tests.test_realtime_vibration_ui import monitor as monitor


pytestmark = pytest.mark.usefixtures("styled_application")


class PaintRegions(QObject):
    def __init__(self, viewport):
        super().__init__(viewport)
        self.regions = []
        viewport.installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Paint:
            self.regions.append(event.region())
        return False


def screen_image(dialog):
    # QWidget.grab() 会主动重绘；屏幕抓取读取已经提交的 backing store。
    ratio = dialog.devicePixelRatioF()
    pixmap = dialog.screen().grabWindow(dialog.winId(), 0, 0,
                                        round(dialog.width() * ratio), round(dialog.height() * ratio))
    assert not pixmap.isNull()
    return pixmap.toImage(), pixmap.devicePixelRatioF()


def old_vertical_pixels(dialog, plot, color):
    image, ratio = screen_image(dialog)

    def position(x, y):
        scene_point = plot.getViewBox().mapViewToScene(QPointF(x, y))
        point = plot.viewport().mapTo(dialog, plot.mapFromScene(scene_point))
        return point * ratio

    region = QRect(position(.03, .72), position(.03, .12)).normalized().adjusted(-2, 0, 2, 0)
    assert image.rect().contains(region)
    target = (color.red(), color.green(), color.blue())
    count = 0
    for y in range(region.top(), region.bottom() + 1):
        for x in range(region.left(), region.right() + 1):
            pixel = image.pixelColor(x, y)
            actual = (pixel.red(), pixel.green(), pixel.blue())
            count += sum(abs(value - wanted) for value, wanted in zip(actual, target)) <= 30
    return count


def test_reused_curves_erase_old_pixels_and_repaint_full_viewports(monitor):
    _, dialog = monitor
    plots = [(wave.plot, wave.curves) for wave in dialog.wave_plots.values()]
    plots.extend((plot, [dialog.spectrum_curves[key]]) for key, plot in dialog.spectrum_plots.items())
    plots.extend((plot, [dialog.trend_curves[key] for key in (("ntc1", "rtd1") if group == "temperature"
                                                          else ("speed",))])
                 for group, plot in dialog.trend_plots.items())
    assert len(plots) == 8
    for message in dialog.plot_messages.values():
        message.hide()
    for wave in dialog.wave_plots.values():
        wave.show()
    for plot, curves in plots:
        plot.show()
        plot.setXRange(0, 1, padding=0)
        plot.setYRange(0, 1, padding=0)
        for curve in curves:
            curve.clear()
    QTest.qWait(40)
    layout = {key: frame.geometry() for key, frame in dialog.plot_frames.items()}

    for plot, curves in plots:
        viewport = plot.viewport()
        paints = PaintRegions(viewport)
        curve = curves[0]
        color = curve.opts["pen"].color()

        def draw_old_vertical(target=curve):
            target.setData([.03, .03, .3, .97], [.08, .82, .82, .82])
            QTest.qWait(30)
            assert old_vertical_pixels(dialog, plot, color) >= 10
            paints.regions.clear()

        def assert_clean_repaint():
            QTest.qWait(30)
            assert paints.regions
            assert any(QRegion(viewport.rect()).subtracted(region).isEmpty() for region in paints.regions), (
                "曲线包围框缩小后必须完整擦除视口", plot.objectName())
            assert old_vertical_pixels(dialog, plot, color) == 0

        draw_old_vertical()
        curve.setData([.03, .97], [.82, .82])
        assert_clean_repaint()
        draw_old_vertical()
        curve.setData([], [])
        assert_clean_repaint()
        if any(plot is wave.plot for wave in dialog.wave_plots.values()):
            # 环形数组回绕时：更新第一段并清空第二段，仍复用原有两条曲线。
            draw_old_vertical(curves[1])
            curve.setData([.03, .97], [.82, .82])
            curves[1].clear()
            assert_clean_repaint()
        if plot is dialog.trend_plots["speed"]:
            draw_old_vertical()
            curve.setData([.03, .97], [np.nan, np.nan])
            assert_clean_repaint()
        viewport.removeEventFilter(paints)
    assert {key: frame.geometry() for key, frame in dialog.plot_frames.items()} == layout
