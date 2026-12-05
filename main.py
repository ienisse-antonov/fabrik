import sys
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtWidgets, QtCore


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros(2)


STYLE = """
QWidget {
    background: #111;
    color: #eee;
    font-size: 13px;
}
QSlider::groove:horizontal {
    height: 4px;
    background: #444;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    width: 14px;
    margin: -6px 0;
    border-radius: 7px;
    background: #ccc;
}
QSlider::handle:horizontal:hover { background: #fff; }
"""


class Window(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FABRIK")
        self.resize(800, 600)
        self.setStyleSheet(STYLE)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # draw
        self.plot = pg.GraphicsLayoutWidget()
        self.plot.setBackground('#111')
        root.addWidget(self.plot, stretch=1)
        self.vb = self.plot.addViewBox()
        self.vb.setBackgroundColor('#111')
        self.vb.setAspectLocked(True)
        self.vb.setMouseEnabled(x=False, y=False)
        self.vb.setRange(xRange=(-100, 100), yRange=(-100, 100))

        self.l = 15
        self.n = 5
        self.center = np.zeros(2)
        self.chain = self._default_chain()
        self.max_len = self.l * (self.n - 1)

        pen = pg.mkPen('w', width=2)
        red = pg.mkBrush('#e33')
        self.line = pg.PlotCurveItem(pen=pen)
        self.joints = pg.ScatterPlotItem(size=9, brush=red, pen=pg.mkPen('#f66', width=1))
        self.vb.addItem(self.line)
        self.vb.addItem(self.joints)

        self._target = None
        self.vb.scene().sigMouseMoved.connect(self.on_move)

        footer = QtWidgets.QHBoxLayout()
        footer.setSpacing(8)

        footer.addWidget(QtWidgets.QLabel("Iterations:"))
        self.iter_label = QtWidgets.QLabel("5")
        self.iter_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.iter_slider.setRange(1, 10)
        self.iter_slider.setValue(5)
        self.iter_slider.setTickInterval(1)
        self.iter_slider.setTickPosition(QtWidgets.QSlider.TickPosition.TicksBelow)
        self.iter_slider.valueChanged.connect(self.on_iter_slider)
        footer.addWidget(self.iter_slider, stretch=1)
        footer.addWidget(self.iter_label)

        footer.addSpacing(24)

        footer.addWidget(QtWidgets.QLabel("Links:"))
        self.links_label = QtWidgets.QLabel("5")
        self.links_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.links_slider.setRange(2, 20)
        self.links_slider.setValue(5)
        self.links_slider.setTickInterval(1)
        self.links_slider.setTickPosition(QtWidgets.QSlider.TickPosition.TicksBelow)
        self.links_slider.valueChanged.connect(self.on_links_slider)
        footer.addWidget(self.links_slider, stretch=1)
        footer.addWidget(self.links_label)

        footer.addSpacing(24)
        self.error_label = QtWidgets.QLabel("Error: 0.0000")
        self.error_label.setMinimumWidth(140)
        footer.addWidget(self.error_label)

        root.addLayout(footer)

        self.on_iter_slider(self.iter_slider.value())
        self.on_links_slider(self.links_slider.value())

    # --- chain helpers ---
    def _default_chain(self):
        """Straight horizontal chain, avoids zero-length segments at startup."""
        return np.column_stack([np.arange(self.n) * self.l, np.zeros(self.n)]).astype(float)

    def rebuild_chain(self):
        self.chain = self._default_chain()
        self.max_len = self.l * (self.n - 1) 


    def on_iter_slider(self, v):
        self.iter_label.setText(str(v))
        if self._target is not None:
            self.solve(self._target)

    def on_links_slider(self, v):
        self.n = v
        self.links_label.setText(str(v))
        self.rebuild_chain()
        if self._target is not None:
            self.solve(self._target)
        else:
            self.redraw()

    def on_move(self, scene_pos):
        p = self.vb.mapSceneToView(scene_pos)
        self._target = np.array([p.x(), p.y()])
        self.solve(self._target)

    # --- FABRIK ---
    def solve(self, pos):
        if np.linalg.norm(pos - self.center) > self.max_len:
            d = unit(pos - self.center)
            for i in range(self.n):
                self.chain[i] = self.center + i * d * self.l
        else:
            for _ in range(self.iter_slider.value()):
                # backward pass
                self.chain[-1] = pos
                for i in range(self.n - 2, -1, -1):
                    self.chain[i] = self.chain[i + 1] - unit(self.chain[i + 1] - self.chain[i]) * self.l
                # forward pass
                self.chain[0] = self.center
                for i in range(1, self.n):
                    self.chain[i] = self.chain[i - 1] + unit(self.chain[i] - self.chain[i - 1]) * self.l

        self.redraw(error_pos=pos)

    def redraw(self, error_pos=None):
        self.line.setData(x=self.chain[:, 0], y=self.chain[:, 1])
        self.joints.setData(x=self.chain[:, 0], y=self.chain[:, 1])
        if error_pos is not None:
            self.error_label.setText(f"Error: {np.linalg.norm(error_pos - self.chain[-1]):.4f}")


app = QtWidgets.QApplication(sys.argv)
win = Window()
win.show()
sys.exit(app.exec())