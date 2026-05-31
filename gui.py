"""
gui.py  –  Interfata grafica PyQt6 pentru segmentare prin contur activ.

Instalare:
    pip install PyQt6 matplotlib numpy scipy opencv-python

Rulare:
    python gui.py

Flux de lucru:
    1. Deschide imagine
    2. Click stanga pe imagine = centrul cercului
    3. Click dreapta (sau al doilea click) = marginea cercului (raza)
    4. Alege algoritm + ajusteaza parametri
    5. Apasa Ruleaza
"""

import sys
import os
import numpy as np
from pathlib import Path

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QLabel, QPushButton, QComboBox, QSlider, QFileDialog,
    QGroupBox, QGridLayout, QProgressBar, QSizePolicy,
    QStatusBar, QCheckBox,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QObject
from PyQt6.QtGui import QFont

import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from io_utils import load_gray, load_color, find_marked_pair
from preprocessing import preprocess, edge_map, detect_modality
from init_contour import initial_circle
from snakes import kass_classic, balloon, bfgs_snake


# ─────────────────────────────────────────────
#  Metrici
# ─────────────────────────────────────────────

def contour_to_mask(contour, shape):
    import cv2
    mask = np.zeros(shape, dtype=np.uint8)
    pts = contour.astype(np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


def dice_score(mask_pred, mask_gt):
    if mask_gt is None or mask_pred is None:
        return None
    intersection = np.logical_and(mask_pred, mask_gt).sum()
    total = mask_pred.sum() + mask_gt.sum()
    if total == 0:
        return 1.0
    return 2 * intersection / total


def iou_score(mask_pred, mask_gt):
    if mask_gt is None or mask_pred is None:
        return None
    intersection = np.logical_and(mask_pred, mask_gt).sum()
    union = np.logical_or(mask_pred, mask_gt).sum()
    if union == 0:
        return 1.0
    return intersection / union


def hausdorff_distance(contour_pred, contour_gt):
    if contour_gt is None:
        return None
    from scipy.spatial.distance import directed_hausdorff
    d1 = directed_hausdorff(contour_pred, contour_gt)[0]
    d2 = directed_hausdorff(contour_gt, contour_pred)[0]
    return max(d1, d2)


# ─────────────────────────────────────────────
#  Worker thread
# ─────────────────────────────────────────────

class SnakeWorker(QObject):
    finished = pyqtSignal(object, object)
    error    = pyqtSignal(str)

    def __init__(self, algo_module, image, init_contour, edges, params):
        super().__init__()
        self.algo_module   = algo_module
        self.image         = image
        self.init_contour  = init_contour
        self.edges         = edges
        self.params        = params

    def run(self):
        try:
            contour, history = self.algo_module.run(
                self.image, self.init_contour,
                edge_image=self.edges,
                **self.params
            )
            self.finished.emit(contour, history)
        except Exception as e:
            self.error.emit(str(e))


# ─────────────────────────────────────────────
#  Canvas cu selectare manuala prin click
# ─────────────────────────────────────────────

class SegmentationCanvas(FigureCanvas):
    """
    Canvas cu 3 panouri.
    Panoul 0 (stanga) este interactiv:
      - Click 1  = centrul cercului  (marker galben +)
      - Click 2  = marginea cercului (se deseneaza cercul galben punctat)
    Dupa al doilea click se emite semnalul contour_ready cu conturul initial.
    """
    contour_ready = pyqtSignal(object, float, float, float)  # init_contour, cx, cy, r

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(14, 5), tight_layout=True)
        self.fig.patch.set_facecolor('#1e1e1e')
        super().__init__(self.fig)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.axes = [self.fig.add_subplot(1, 3, i + 1) for i in range(3)]
        self._style_axes()

        self._selecting    = False   # True intre click1 si click2
        self._center       = None    # (x, y) in coordonate imagine
        self._preview_line = None    # linia de preview centru->cursor
        self._circle_patch = None
        self._center_marker = None

        self.mpl_connect('button_press_event',  self._on_click)
        self.mpl_connect('motion_notify_event', self._on_motion)

    # ── Stilizare ───────────────────────────────────────────────────

    def _style_axes(self):
        titles = ['Imagine originala  (click pentru contur)',
                  'Ground truth (marcat)', 'Segmentare automata']
        for ax, title in zip(self.axes, titles):
            ax.set_facecolor('#2b2b2b')
            ax.set_title(title, color='#cccccc', fontsize=9, pad=6)
            ax.axis('off')

    # ── Afisare imagine de baza ──────────────────────────────────────

    def show_image(self, original, marked):
        """Afiseaza imaginile in panourile 0 si 1, fara contur."""
        self.axes[0].cla()
        self.axes[1].cla()
        self._style_axes()

        self.axes[0].imshow(original, cmap='gray', vmin=0, vmax=1)
        if marked is not None:
            self.axes[1].imshow(marked)
        else:
            self.axes[1].imshow(original, cmap='gray', vmin=0, vmax=1)
            self.axes[1].text(0.5, 0.5, 'fara pereche marcata',
                              transform=self.axes[1].transAxes,
                              ha='center', va='center',
                              color='#ff6b6b', fontsize=9)

        self._center        = None
        self._selecting     = False
        self._preview_line  = None
        self._circle_patch  = None
        self._center_marker = None
        self.draw()

    def update_result(self, original, contour, init_contour, algo_name=''):
        """Actualizeaza panoul 3 cu conturul final."""
        self.axes[2].cla()
        self.axes[2].set_facecolor('#2b2b2b')
        self.axes[2].axis('off')

        self.axes[2].imshow(original, cmap='gray', vmin=0, vmax=1)
        if init_contour is not None:
            x0 = np.append(init_contour[:, 0], init_contour[0, 0])
            y0 = np.append(init_contour[:, 1], init_contour[0, 1])
            self.axes[2].plot(x0, y0, '--', color='#ffd700',
                              lw=1.2, alpha=0.7, label='initial')
        if contour is not None:
            x = np.append(contour[:, 0], contour[0, 0])
            y = np.append(contour[:, 1], contour[0, 1])
            self.axes[2].plot(x, y, '-', color='#ff4444', lw=2, label='final')
            self.axes[2].legend(loc='lower right', fontsize=8,
                                facecolor='#333333', labelcolor='white',
                                framealpha=0.7)
        title = f'Segmentare — {algo_name}' if algo_name else 'Segmentare automata'
        self.axes[2].set_title(title, color='#cccccc', fontsize=9, pad=6)
        self.draw()

    # ── Interactivitate click ────────────────────────────────────────

    def enable_selection(self):
        """Activeaza modul de selectie (dupa incarcarea imaginii)."""
        self._selecting = False
        self._center    = None
        self._clear_overlays()

    def _clear_overlays(self):
        for attr in ('_preview_line', '_circle_patch', '_center_marker'):
            obj = getattr(self, attr)
            if obj is not None:
                try:
                    obj.remove()
                except Exception:
                    pass
            setattr(self, attr, None)

    def _on_click(self, event):
        # Acceptam click-uri doar pe panoul 0 (stanga)
        if event.inaxes is not self.axes[0]:
            return
        if event.xdata is None or event.ydata is None:
            return

        x, y = event.xdata, event.ydata

        if not self._selecting:
            # ── Click 1: centru ──────────────────────────────
            self._clear_overlays()
            self._center    = (x, y)
            self._selecting = True

            self._center_marker, = self.axes[0].plot(
                x, y, '+', color='#ffd700', ms=14, mew=2, zorder=5
            )
            self.draw()

        else:
            # ── Click 2: raza ────────────────────────────────
            cx, cy   = self._center
            radius   = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

            if radius < 3:
                # Prea aproape de centru — resetam
                self._selecting = False
                self._clear_overlays()
                self.draw()
                return

            self._selecting = False
            self._clear_overlays()

            # Deseneaza cercul final pe panoul 0
            circle = mpatches.Circle(
                (cx, cy), radius,
                fill=False, edgecolor='#ffd700',
                linestyle='--', linewidth=1.5, zorder=5
            )
            self.axes[0].add_patch(circle)
            self._circle_patch = circle

            self._center_marker, = self.axes[0].plot(
                cx, cy, '+', color='#ffd700', ms=14, mew=2, zorder=6
            )
            self.draw()

            # Genereaza conturul initial si notifica fereastra
            init = initial_circle((cx, cy), int(radius), num_points=200)
            self.contour_ready.emit(init, cx, cy, radius)

    def _on_motion(self, event):
        """Preview dinamic al razei in timp ce utilizatorul misca mouse-ul."""
        if not self._selecting:
            return
        if event.inaxes is not self.axes[0]:
            return
        if event.xdata is None or event.ydata is None:
            return

        cx, cy = self._center
        x, y   = event.xdata, event.ydata

        # Actualizeaza linia de preview
        if self._preview_line is not None:
            try:
                self._preview_line.remove()
            except Exception:
                pass

        self._preview_line, = self.axes[0].plot(
            [cx, x], [cy, y], '-', color='#ffd700',
            lw=1, alpha=0.5, zorder=4
        )
        self.draw_idle()


# ─────────────────────────────────────────────
#  Constante algoritmi
# ─────────────────────────────────────────────

ALGORITHMS = {
    'Kass clasic (1988)':         kass_classic,
    'Balloon snake (Cohen 1991)': balloon,
    'BFGS snake':                 bfgs_snake,
}

ALGO_PARAMS = {
    'Kass clasic (1988)': [
        ('Alpha (elasticitate)',  1,  50,   5, 0.001),
        ('Beta (rigiditate)',     1, 100,  50, 0.001),
        ('Force scale',         10, 300, 150, 1.0),
        ('Max iteratii',       100, 2000, 1200, 1.0),
    ],
    'Balloon snake (Cohen 1991)': [
        ('Alpha',                1,  50,   5, 0.001),
        ('Beta',                 1, 100,  50, 0.001),
        ('K balloon',            1,  30,  12, 0.1),
        ('Force scale',         10, 300, 150, 1.0),
    ],
    'BFGS snake': [
        ('Alpha',                1,  50,  15, 0.01),
        ('Beta',                 1,  50,   8, 0.01),
        ('Gamma area',           1,  50,  20, 0.1),
        ('Max iteratii',        50, 500, 300, 1.0),
    ],
}

PARAM_KEYS = {
    'Kass clasic (1988)':         ['alpha', 'beta', 'force_scale', 'max_iter'],
    'Balloon snake (Cohen 1991)': ['alpha', 'beta', 'k_balloon',   'force_scale'],
    'BFGS snake':                 ['alpha', 'beta', 'gamma_area',  'max_iter'],
}


# ─────────────────────────────────────────────
#  Fereastra principala
# ─────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Segmentare tumori — Contur activ')
        self.resize(1300, 780)
        self._apply_dark_theme()

        self.image_path   = None
        self.image        = None
        self.preprocessed = None
        self.edges        = None
        self.init_contour = None   # setat de canvas dupa cele 2 click-uri
        self.contour      = None
        self.marked_img   = None
        self._worker_thread = None

        self._build_ui()

    # ── Constructie UI ───────────────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        left = QWidget()
        left.setFixedWidth(270)
        ll = QVBoxLayout(left)
        ll.setSpacing(10)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(self._build_image_group())
        ll.addWidget(self._build_init_info())
        ll.addWidget(self._build_algo_group())
        ll.addWidget(self._build_params_group())
        ll.addWidget(self._build_metrics_group())
        ll.addStretch()
        ll.addWidget(self._build_run_button())

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.canvas = SegmentationCanvas()
        self.canvas.contour_ready.connect(self._on_contour_selected)
        rl.addWidget(self.canvas)

        root.addWidget(left)
        root.addWidget(right, stretch=1)

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(200)
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        self.status.addPermanentWidget(self.progress)
        self.status.showMessage('Incarca o imagine pentru a incepe.')

    def _build_image_group(self):
        grp = QGroupBox('Imagine')
        lay = QVBoxLayout(grp)
        lay.setSpacing(6)

        self.lbl_image = QLabel('Nicio imagine selectata')
        self.lbl_image.setWordWrap(True)
        self.lbl_image.setStyleSheet('color: #888888; font-size: 11px;')
        lay.addWidget(self.lbl_image)

        btn_open = QPushButton('Deschide imagine…')
        btn_open.clicked.connect(self._open_image)
        lay.addWidget(btn_open)

        self.lbl_pair = QLabel('Pereche marcata: —')
        self.lbl_pair.setWordWrap(True)
        self.lbl_pair.setStyleSheet('color: #888888; font-size: 10px;')
        lay.addWidget(self.lbl_pair)

        return grp

    def _build_init_info(self):
        grp = QGroupBox('Contur initial')
        lay = QVBoxLayout(grp)
        lay.setSpacing(6)

        self.lbl_init_status = QLabel('—')
        self.lbl_init_status.setWordWrap(True)
        self.lbl_init_status.setStyleSheet('color: #888888; font-size: 11px;')
        lay.addWidget(self.lbl_init_status)

        hint = QLabel('Click 1 pe imagine = centru\nClick 2 = marginea cercului')
        hint.setStyleSheet('color: #555555; font-size: 10px;')
        lay.addWidget(hint)

        btn_reset = QPushButton('Reseteaza selectia')
        btn_reset.clicked.connect(self._reset_selection)
        lay.addWidget(btn_reset)

        return grp

    def _build_algo_group(self):
        grp = QGroupBox('Algoritm')
        lay = QVBoxLayout(grp)

        self.combo_algo = QComboBox()
        for name in ALGORITHMS:
            self.combo_algo.addItem(name)
        self.combo_algo.currentTextChanged.connect(self._on_algo_changed)
        lay.addWidget(self.combo_algo)

        self.chk_gvf = QCheckBox('Foloseste GVF')
        self.chk_gvf.setChecked(True)
        lay.addWidget(self.chk_gvf)

        return grp

    def _build_params_group(self):
        self.grp_params = QGroupBox('Parametri')
        self.params_layout = QGridLayout(self.grp_params)
        self.params_layout.setVerticalSpacing(6)
        self.params_layout.setHorizontalSpacing(8)
        self.sliders = []
        self.slider_labels = []
        self._rebuild_sliders(self.combo_algo.currentText())
        return self.grp_params

    def _rebuild_sliders(self, algo_name):
        while self.params_layout.count():
            item = self.params_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.sliders.clear()
        self.slider_labels.clear()

        for row, (label, lo, hi, default, scale) in enumerate(ALGO_PARAMS.get(algo_name, [])):
            lbl_name = QLabel(label)
            lbl_name.setStyleSheet('font-size: 11px;')

            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(lo, hi)
            slider.setValue(default)
            slider.setFixedHeight(20)

            val_display = QLabel(f'{default * scale:.3g}')
            val_display.setFixedWidth(46)
            val_display.setAlignment(Qt.AlignmentFlag.AlignRight)
            val_display.setStyleSheet('font-size: 11px; color: #aaaaaa;')

            def make_updater(vd, sc):
                def upd(v): vd.setText(f'{v * sc:.3g}')
                return upd

            slider.valueChanged.connect(make_updater(val_display, scale))

            self.params_layout.addWidget(lbl_name,    row * 2,     0, 1, 2)
            self.params_layout.addWidget(slider,      row * 2 + 1, 0)
            self.params_layout.addWidget(val_display, row * 2 + 1, 1)
            self.sliders.append((slider, scale))
            self.slider_labels.append(val_display)

    def _build_metrics_group(self):
        grp = QGroupBox('Metrici (vs ground truth)')
        lay = QGridLayout(grp)
        lay.setSpacing(6)

        sv = 'font-size: 14px; font-weight: bold; color: #4ec9b0;'
        sl = 'font-size: 11px; color: #888888;'

        lay.addWidget(self._lbl('Dice score',    sl), 0, 0)
        self.lbl_dice = self._lbl('—', sv);  lay.addWidget(self.lbl_dice, 0, 1)
        lay.addWidget(self._lbl('IoU',           sl), 1, 0)
        self.lbl_iou  = self._lbl('—', sv);  lay.addWidget(self.lbl_iou,  1, 1)
        lay.addWidget(self._lbl('Hausdorff (px)',sl), 2, 0)
        self.lbl_haus = self._lbl('—', sv);  lay.addWidget(self.lbl_haus, 2, 1)

        return grp

    def _build_run_button(self):
        self.btn_run = QPushButton('▶  Ruleaza segmentarea')
        self.btn_run.setFixedHeight(44)
        self.btn_run.setStyleSheet('''
            QPushButton {
                background-color: #0e639c; color: white;
                font-size: 13px; font-weight: bold;
                border-radius: 6px; border: none;
            }
            QPushButton:hover   { background-color: #1177bb; }
            QPushButton:pressed { background-color: #0a4f7e; }
            QPushButton:disabled { background-color: #444444; color: #888888; }
        ''')
        self.btn_run.clicked.connect(self._run_segmentation)
        self.btn_run.setEnabled(False)
        return self.btn_run

    @staticmethod
    def _lbl(text, style=''):
        l = QLabel(text)
        if style:
            l.setStyleSheet(style)
        return l

    # ── Logica ───────────────────────────────────────────────────────

    def _on_algo_changed(self, name):
        self._rebuild_sliders(name)
        self.chk_gvf.setEnabled(name != 'BFGS snake')

    def _open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Alege imagine', str(Path.home()),
            'Imagini (*.jpg *.jpeg *.png *.bmp *.tif *.tiff);;Toate (*.*)'
        )
        if not path:
            return

        self.image_path = path
        self.lbl_image.setText(os.path.basename(path))
        self.lbl_image.setStyleSheet('color: #cccccc; font-size: 11px;')
        self.status.showMessage(f'Se incarca…')
        QApplication.processEvents()

        modality          = detect_modality(path)
        self.image        = load_gray(path)
        self.preprocessed = preprocess(self.image, modality)
        self.edges        = edge_map(self.preprocessed, modality=modality)

        # Cauta perechea marcata
        pair_path = find_marked_pair(path)
        if pair_path:
            self.marked_img = load_color(pair_path)
            self.lbl_pair.setText(f'✓ {os.path.basename(pair_path)}')
            self.lbl_pair.setStyleSheet('color: #4ec9b0; font-size: 10px;')
        else:
            self.marked_img = None
            self.lbl_pair.setText('Pereche marcata: negasita')
            self.lbl_pair.setStyleSheet('color: #888888; font-size: 10px;')

        # Reseteaza selectia si afiseaza imaginile
        self.init_contour = None
        self.contour      = None
        self.btn_run.setEnabled(False)
        self._reset_metrics()
        self.canvas.show_image(self.image, self.marked_img)
        self.canvas.enable_selection()

        self.lbl_init_status.setText('Asteapta selectie…')
        self.lbl_init_status.setStyleSheet('color: #f0ad4e; font-size: 11px;')
        self.status.showMessage(
            f'Imaginea incarcata ({modality}). '
            'Click 1 pe imagine = centru  |  Click 2 = raza'
        )

    def _on_contour_selected(self, init_contour, cx, cy, radius):
        """Callback dupa cele doua click-uri."""
        self.init_contour = init_contour
        self.lbl_init_status.setText(
            f'Centru: ({int(cx)}, {int(cy)})\nRaza: {int(radius)} px'
        )
        self.lbl_init_status.setStyleSheet('color: #4ec9b0; font-size: 11px;')
        self.btn_run.setEnabled(True)
        self.status.showMessage(
            f'Contur initial setat — centru ({int(cx)}, {int(cy)}), '
            f'raza {int(radius)} px. Apasa Ruleaza.'
        )

    def _reset_selection(self):
        if self.image is None:
            return
        self.init_contour = None
        self.contour      = None
        self.btn_run.setEnabled(False)
        self._reset_metrics()
        self.canvas.show_image(self.image, self.marked_img)
        self.canvas.enable_selection()
        self.lbl_init_status.setText('Asteapta selectie…')
        self.lbl_init_status.setStyleSheet('color: #f0ad4e; font-size: 11px;')
        self.status.showMessage('Selectie resetata. Click pe imagine pentru a pune conturul initial.')

    def _get_params(self):
        algo_name = self.combo_algo.currentText()
        keys      = PARAM_KEYS[algo_name]
        int_keys  = {'max_iter', 'n_points'}
        params    = {}
        for (slider, scale), key in zip(self.sliders, keys):
            val = slider.value() * scale
            params[key] = int(round(val)) if key in int_keys else val
        if algo_name != 'BFGS snake':
            params['use_gvf'] = self.chk_gvf.isChecked()
        return params

    def _run_segmentation(self):
        if self.image is None or self.init_contour is None:
            return

        self.btn_run.setEnabled(False)
        self.progress.setVisible(True)
        self.status.showMessage('Rulare algoritm…')
        self._reset_metrics()

        algo_name   = self.combo_algo.currentText()
        algo_module = ALGORITHMS[algo_name]
        params      = self._get_params()

        self._worker = SnakeWorker(
            algo_module, self.preprocessed,
            self.init_contour, self.edges, params
        )
        self._worker_thread = QThread()
        self._worker.moveToThread(self._worker_thread)
        self._worker_thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.finished.connect(self._worker_thread.quit)
        self._worker.error.connect(self._worker_thread.quit)
        self._worker_thread.start()

    def _on_finished(self, contour, history):
        self.contour    = contour
        algo_name       = self.combo_algo.currentText()
        self.canvas.update_result(self.image, contour, self.init_contour, algo_name)
        self._compute_metrics(contour)
        self.progress.setVisible(False)
        self.btn_run.setEnabled(True)
        self.status.showMessage(f'Gata. Contur final: {len(contour)} puncte.')

    def _on_error(self, msg):
        self.progress.setVisible(False)
        self.btn_run.setEnabled(True)
        self.status.showMessage(f'Eroare: {msg}')

    def _compute_metrics(self, contour):
        if self.marked_img is None:
            return

        import cv2
        shape    = self.image.shape
        mask_pred = contour_to_mask(contour, shape)

        gt_gray = cv2.cvtColor(
            (self.marked_img * 255).astype(np.uint8)
            if self.marked_img.max() <= 1.0
            else self.marked_img.astype(np.uint8),
            cv2.COLOR_RGB2GRAY
        )
        _, mask_gt = cv2.threshold(gt_gray, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if mask_gt.shape != shape:
            mask_gt = cv2.resize(mask_gt.astype(np.uint8), (shape[1], shape[0]),
                                 interpolation=cv2.INTER_NEAREST)
        mask_gt = mask_gt.astype(bool)

        dice = dice_score(mask_pred, mask_gt)
        iou  = iou_score(mask_pred, mask_gt)

        contours_gt, _ = cv2.findContours(
            mask_gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        haus = None
        if contours_gt:
            gt_pts = contours_gt[0].reshape(-1, 2).astype(float)
            haus   = hausdorff_distance(contour, gt_pts)

        self.lbl_dice.setText(f'{dice:.4f}' if dice is not None else '—')
        self.lbl_iou.setText(f'{iou:.4f}'   if iou  is not None else '—')
        self.lbl_haus.setText(f'{haus:.1f}'  if haus is not None else '—')

        if dice is not None:
            c = '#4ec9b0' if dice > 0.7 else ('#f0ad4e' if dice > 0.5 else '#e06c75')
            self.lbl_dice.setStyleSheet(f'font-size:14px;font-weight:bold;color:{c};')
        if iou is not None:
            c = '#4ec9b0' if iou > 0.5 else ('#f0ad4e' if iou > 0.35 else '#e06c75')
            self.lbl_iou.setStyleSheet(f'font-size:14px;font-weight:bold;color:{c};')

    def _reset_metrics(self):
        s = 'font-size: 14px; font-weight: bold; color: #4ec9b0;'
        for lbl in (self.lbl_dice, self.lbl_iou, self.lbl_haus):
            lbl.setText('—')
            lbl.setStyleSheet(s)

    # ── Tema ─────────────────────────────────────────────────────────

    def _apply_dark_theme(self):
        self.setStyleSheet('''
            QMainWindow, QWidget { background-color: #1e1e1e; color: #cccccc; }
            QGroupBox {
                border: 1px solid #3c3c3c; border-radius: 6px;
                margin-top: 8px; padding-top: 8px;
                font-size: 11px; color: #888888;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
            QComboBox, QPushButton {
                background-color: #2d2d2d; border: 1px solid #3c3c3c;
                border-radius: 4px; padding: 4px 8px;
                color: #cccccc; font-size: 12px;
            }
            QComboBox:hover, QPushButton:hover { border-color: #555555; }
            QComboBox QAbstractItemView {
                background-color: #2d2d2d;
                selection-background-color: #0e639c;
            }
            QSlider::groove:horizontal {
                height: 4px; background: #3c3c3c; border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #0e639c; width: 14px; height: 14px;
                margin: -5px 0; border-radius: 7px;
            }
            QSlider::sub-page:horizontal { background: #0e639c; border-radius: 2px; }
            QCheckBox { color: #cccccc; font-size: 12px; }
            QCheckBox::indicator { width: 14px; height: 14px; }
            QStatusBar { color: #888888; font-size: 11px; }
            QProgressBar {
                border: 1px solid #3c3c3c; border-radius: 3px;
                text-align: center; background: #2d2d2d;
            }
            QProgressBar::chunk { background-color: #0e639c; }
        ''')


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────

def main():
    app = QApplication(sys.argv)
    app.setFont(QFont('Segoe UI', 10))
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()