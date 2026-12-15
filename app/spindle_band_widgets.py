"""主轴频带监测结果及故障评分的 Qt 小面板。"""

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView, QDialog, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QProgressBar,
    QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

from app.resources import DISPLAY, fit_dialog, make_note
from core.algorithms.spindle_band_diagnosis import FAULTS


ALARM_STATES = ("suspected", "untyped", "broadband")


def diagnosis_caption(result):
    if not result:
        return "—"
    if result["alarm_count"]:
        suffix = f"{result['alarm_count']} 条频带报警"
        if result.get("broadband"):
            suffix += " · 整体振动偏离"
        return suffix
    if result["status"] == "normal":
        return f"已监测 {result['coverage']}/30"
    return result["message"]


class BandTable(QWidget):
    selected = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self.rows = []
        self.visible_rows = []
        self.table = self._table()
        self.table.cellClicked.connect(lambda row, _: self.selected.emit(self.visible_rows[row]))
        self.table.cellActivated.connect(lambda row, _: self.selected.emit(self.visible_rows[row]))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.table, 1)
        footer = QHBoxLayout()
        self.summary = make_note("")
        self.summary.setWordWrap(True)
        footer.addWidget(self.summary, 1)
        self.all_button = QToolButton()
        self.all_button.setAutoRaise(True)
        self.all_button.setText("查看全部")
        self.all_button.clicked.connect(self._all_bands)
        footer.addWidget(self.all_button)
        layout.addLayout(footer)

    @staticmethod
    def _table():
        table = QTableWidget(0, 4)
        table.setProperty("robotTable", True)
        table.setHorizontalHeaderLabels(["频带 / Hz", "通道", "本次", "健康范围"])
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setAlternatingRowColors(True)
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(True)
        table.setToolTip("幅值单位 mm/s。健康范围已按本通道整体涨幅校正。点击定位到频谱。")
        return table

    @staticmethod
    def _fill(table, rows):
        table.setRowCount(len(rows))
        for index, band in enumerate(rows):
            values = (f"{band['low_hz']}–{band['high_hz']}", band["channel"], f"{band['amplitude']:.4g}",
                      f"{band['low']:.3g}–{band['high']:.3g}")
            note = f"扣除整体变化后 {band['change_db']:+.2f} dB"
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setToolTip(note)
                if band["alarm"]:
                    item.setForeground(QColor(DISPLAY["colors"]["error"]))
                    item.setBackground(QColor("#fce9e8"))
                table.setItem(index, column, item)

    def set_result(self, result):
        self.rows = sorted(result["bands"], key=lambda band: (band["alarm"],
                           band["alarm"] and band["fault"] == result["fault"], abs(band["z"])), reverse=True)
        alarm = [band for band in self.rows if band["alarm"]]
        self.visible_rows = (alarm or self.rows)[:3]
        self._fill(self.table, self.visible_rows)
        self.table.setVisible(bool(self.rows))
        self.all_button.setVisible(bool(self.rows))
        self.all_button.setText(f"查看全部 {len(self.rows)} 条")
        note = (f"{len(alarm)} 条报警 · 幅值 mm/s" if alarm else "最接近限值的 3 条 · 幅值 mm/s")
        self.summary.setText(note if self.rows else result["message"])

    def _all_bands(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("全部敏感频带")
        layout = QVBoxLayout(dialog)
        table = self._table()
        self._fill(table, self.rows)
        layout.addWidget(table)

        def focus(row, _):
            self.selected.emit(self.rows[row])
            dialog.accept()

        table.cellActivated.connect(focus)
        fit_dialog(dialog, 680, 600)
        dialog.exec()


class FaultPanel(QWidget):
    def __init__(self):
        super().__init__()
        layout = QGridLayout(self)
        layout.setContentsMargins(6, 0, 6, 0)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(4)
        layout.addWidget(make_note("匹配分 / 峰数"), 0, 2, alignment=Qt.AlignmentFlag.AlignRight)
        self.probability_heading = make_note("概率")
        layout.addWidget(self.probability_heading, 0, 3, alignment=Qt.AlignmentFlag.AlignRight)
        self.rows = {}
        for row, (kind, title) in enumerate({"normal": "正常", **FAULTS}.items(), 1):
            name, score, probability = QLabel(title), QLabel("—"), QLabel("—")
            bar = QProgressBar()
            bar.setTextVisible(False)
            bar.setFixedHeight(7)
            layout.addWidget(name, row, 0)
            layout.addWidget(bar, row, 1)
            layout.addWidget(score, row, 2, alignment=Qt.AlignmentFlag.AlignRight)
            layout.addWidget(probability, row, 3, alignment=Qt.AlignmentFlag.AlignRight)
            self.rows[kind] = name, score, probability, bar
        layout.setColumnStretch(1, 1)
        self.note = make_note("")
        self.note.setWordWrap(True)
        layout.addWidget(self.note, len(self.rows) + 1, 0, 1, 4)

    def set_result(self, result):
        probabilities = result["probabilities"]
        displayed = None
        if probabilities is not None:
            scaled = {kind: value * 10_000 for kind, value in probabilities.items()}
            displayed = {kind: int(value) for kind, value in scaled.items()}
            remainder = 10_000 - sum(displayed.values())
            by_fraction = sorted(scaled, key=lambda kind: scaled[kind] - displayed[kind], reverse=True)
            for kind in by_fraction[:remainder]:
                displayed[kind] += 1
        self.probability_heading.setText("合成概率" if result.get("probability_source") == "simulation" else "概率")
        for kind, (name, score, probability, bar) in self.rows.items():
            match = result["scores"].get(kind)
            value = match["score"] if match else 0
            active = result["fault"] == kind
            color = DISPLAY["colors"]["error" if active else "action"]
            name.setStyleSheet(f"color: {color}; font-weight: 600;" if active else "")
            score.setText(f"{value:.1f} / {match['support']}" if match else
                          "未触发" if kind != "normal" and result["status"] == "normal" else "—")
            score.setToolTip(f"{match['support']} 处独立谱峰支持 · 余弦 {match['similarity']:.3f}" if match else "")
            probability.setText(f"{displayed[kind] / 100:.2f}%" if displayed is not None else "—")
            bar.setVisible(bool(match))
            bar.setValue(round(value))
            bar.setStyleSheet(f"QProgressBar {{ border: 0; background: #dce5ec; }} QProgressBar::chunk {{ background: {color}; }}")
        self.note.setText("模拟数据校准 · 7000 r/min 空转" if probabilities is not None else
                          "7000 r/min 空转 · 概率待校准" if result["reference_id"] else "")
