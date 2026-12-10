from PySide6.QtCore import QSettings
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from viewer.skybox import discover_skyboxes
from viewer.ui_style import dialog_stylesheet


class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.resize(520, 420)
        self.settings = QSettings("SourceModelViewer", "Settings")
        theme = self.settings.value("window/theme", 0, type=int)
        self.setStyleSheet(dialog_stylesheet(theme))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        tabs = QTabWidget()

        # Tab 1: Materials & Textures
        mat_tab = QWidget()
        mat_layout = QVBoxLayout(mat_tab)

        mat_group = QGroupBox("Material Resolution")
        mat_form = QFormLayout(mat_group)

        self.auto_mount_check = QCheckBox("Auto-mount materials folder from model path")
        self.auto_mount_check.setChecked(
            self.settings.value("materials/auto_mount", True, type=bool)
        )
        mat_form.addRow(self.auto_mount_check)

        self.default_mat_edit = QLineEdit()
        self.default_mat_edit.setText(
            self.settings.value("materials/default_dir", "", type=str)
        )
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._browse_default_mat)

        mat_path_row = QHBoxLayout()
        mat_path_row.addWidget(self.default_mat_edit, 1)
        mat_path_row.addWidget(browse_btn, 0)
        mat_form.addRow("Default Materials Folder:", mat_path_row)

        self.filter_combo = QComboBox()
        self.filter_combo.addItems(["Trilinear (Smooth)", "Bilinear", "Nearest / Point (Pixelated)"])
        self.filter_combo.setCurrentIndex(
            max(0, min(self.settings.value("materials/filter_mode", 0, type=int), 2))
        )
        mat_form.addRow("Texture Filtering:", self.filter_combo)

        mat_layout.addWidget(mat_group)
        mat_layout.addStretch()
        tabs.addTab(mat_tab, "Materials")

        # Tab 2: Viewport & Appearance
        view_tab = QWidget()
        view_layout = QVBoxLayout(view_tab)

        view_group = QGroupBox("Viewport Display")
        view_form = QFormLayout(view_group)

        self.show_grid_check = QCheckBox("Show Ground Grid")
        self.show_grid_check.setChecked(
            self.settings.value("viewport/show_grid", True, type=bool)
        )
        view_form.addRow(self.show_grid_check)

        self.show_axes_check = QCheckBox("Show 3D Axes")
        self.show_axes_check.setChecked(
            self.settings.value("viewport/show_axes", True, type=bool)
        )
        view_form.addRow(self.show_axes_check)

        self.bg_color_btn = QPushButton()
        self.bg_color = QColor(
            self.settings.value("viewport/bg_color", "#1a1a1c", type=str)
        )
        self._update_color_btn()
        self.bg_color_btn.clicked.connect(self._pick_bg_color)
        view_form.addRow("Background Color:", self.bg_color_btn)

        self.skybox_combo = QComboBox()
        self.skybox_combo.addItem("(None - solid color)", "")
        skybox_entries = discover_skyboxes()
        for entry in skybox_entries:
            self.skybox_combo.addItem(entry.label(), entry.name)
        default_skybox = skybox_entries[0].name if skybox_entries else ""
        saved_skybox = self.settings.value(
            "viewport/skybox", default_skybox, type=str
        )
        skybox_index = self.skybox_combo.findData(saved_skybox)
        self.skybox_combo.setCurrentIndex(max(0, skybox_index))
        self.skybox_combo.setToolTip(
            "Skybox folders live in viewer/assets/skybox/. "
            "Drop a new folder there and it will show up here."
        )
        self.skybox_combo.currentIndexChanged.connect(self._preview_skybox)
        view_form.addRow("Skybox:", self.skybox_combo)

        self.fov_spin = QSpinBox()
        self.fov_spin.setRange(10, 120)
        self.fov_spin.setValue(self.settings.value("viewport/fov", 45, type=int))
        self.fov_spin.setSuffix("°")
        view_form.addRow("Camera FOV:", self.fov_spin)

        view_layout.addWidget(view_group)
        view_layout.addStretch()
        tabs.addTab(view_tab, "Viewport")

        # Tab 3: Defaults & Behavior
        anim_tab = QWidget()
        anim_layout = QVBoxLayout(anim_tab)

        anim_group = QGroupBox("Defaults on Model Load")
        anim_form = QFormLayout(anim_group)

        self.default_fps_spin = QSpinBox()
        self.default_fps_spin.setRange(1, 120)
        self.default_fps_spin.setValue(
            self.settings.value("defaults/fps", 30, type=int)
        )
        self.default_fps_spin.setSuffix(" FPS")
        anim_form.addRow("Default FPS:", self.default_fps_spin)

        self.culling_default_check = QCheckBox("Enable Backface Culling by default")
        self.culling_default_check.setChecked(
            self.settings.value("defaults/culling", False, type=bool)
        )
        anim_form.addRow(self.culling_default_check)

        self.proximity_default_check = QCheckBox("Enable Proximity Skinning by default")
        self.proximity_default_check.setChecked(
            self.settings.value("defaults/proximity_skin", False, type=bool)
        )
        anim_form.addRow(self.proximity_default_check)

        playback_group = QGroupBox("Playback Defaults")
        playback_form = QFormLayout(playback_group)

        self.autoplay_check = QCheckBox("Autoplay when a model or clip loads")
        self.autoplay_check.setChecked(
            self.settings.value("defaults/autoplay", False, type=bool)
        )
        playback_form.addRow(self.autoplay_check)

        self.loop_default_check = QCheckBox("Loop playback by default")
        self.loop_default_check.setChecked(
            self.settings.value("defaults/loop", True, type=bool)
        )
        playback_form.addRow(self.loop_default_check)

        self.shape_mode_default_check = QCheckBox("Start in Shape Key Mode by default")
        self.shape_mode_default_check.setChecked(
            self.settings.value("defaults/shape_key_mode", True, type=bool)
        )
        playback_form.addRow(self.shape_mode_default_check)

        anim_layout.addWidget(anim_group)
        anim_layout.addWidget(playback_group)
        anim_layout.addStretch()
        tabs.addTab(anim_tab, "Defaults")

        # Tab 4: Model display
        model_tab = QWidget()
        model_layout = QVBoxLayout(model_tab)

        model_group = QGroupBox("Model Display")
        model_form = QFormLayout(model_group)

        self.view_mode_combo = QComboBox()
        self.view_mode_combo.addItems(["Textured", "Solid Color", "UV Checker"])
        view_mode_raw = self.settings.value("model/view_mode", "textured", type=str)
        view_mode_index = {"textured": 0, "solid": 1, "uv_checker": 2}.get(
            str(view_mode_raw), 0
        )
        self.view_mode_combo.setCurrentIndex(view_mode_index)
        model_form.addRow("Material View:", self.view_mode_combo)

        self.wireframe_check = QCheckBox("Wireframe Overlay")
        self.wireframe_check.setChecked(
            self.settings.value("model/wireframe", False, type=bool)
        )
        model_form.addRow(self.wireframe_check)

        self.skeleton_check = QCheckBox("Show Skeleton")
        self.skeleton_check.setChecked(
            self.settings.value("model/show_skeleton", False, type=bool)
        )
        model_form.addRow(self.skeleton_check)

        self.root_motion_check = QCheckBox("Apply sequence movement (root motion)")
        self.root_motion_check.setChecked(
            self.settings.value("model/root_motion", False, type=bool)
        )
        self.root_motion_check.setToolTip(
            "Use the sequence movement table so walk and run cycles travel"
        )
        model_form.addRow(self.root_motion_check)

        model_layout.addWidget(model_group)
        model_layout.addStretch()
        tabs.addTab(model_tab, "Model")

        # Tab 5: Window and appearance
        window_tab = QWidget()
        window_layout = QVBoxLayout(window_tab)

        window_group = QGroupBox("Window and Appearance")
        window_form = QFormLayout(window_group)

        self.theme_combo = QComboBox()
        self.theme_combo.addItems(["Dark", "Light"])
        theme_index = self.settings.value("window/theme", 0, type=int)
        self.theme_combo.setCurrentIndex(1 if theme_index == 1 else 0)
        window_form.addRow("Dialog Theme:", self.theme_combo)

        self.show_controls_check = QCheckBox("Show playback controls")
        self.show_controls_check.setChecked(
            self.settings.value("window/show_controls", True, type=bool)
        )
        window_form.addRow(self.show_controls_check)

        note = QLabel("Window size and position are saved on exit and restored on startup.")
        note.setWordWrap(True)
        window_form.addRow(note)

        window_layout.addWidget(window_group)
        window_layout.addStretch()
        tabs.addTab(window_tab, "Window")

        layout.addWidget(tabs, 1)

        # Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton("Save Settings")
        save_btn.clicked.connect(self._save_and_accept)

        btn_layout.addWidget(cancel_btn)
        btn_layout.addWidget(save_btn)
        layout.addLayout(btn_layout)

    def _preview_skybox(self, _index):
        # Live preview behind the dialog. Cancelling restores the
        # saved skybox (see open_settings in main_window).
        parent = self.parent()
        viewport = getattr(parent, "viewport", None)
        if viewport is not None:
            viewport.set_skybox(self.skybox_combo.currentData() or "")

    def _browse_default_mat(self):
        dir_path = QFileDialog.getExistingDirectory(
            self, "Select Default Materials Folder", self.default_mat_edit.text()
        )
        if dir_path:
            self.default_mat_edit.setText(dir_path)

    def _pick_bg_color(self):
        color = QColorDialog.getColor(self.bg_color, self, "Select Background Color")
        if color.isValid():
            self.bg_color = color
            self._update_color_btn()

    def _update_color_btn(self):
        self.bg_color_btn.setText(self.bg_color.name())
        self.bg_color_btn.setStyleSheet(
            f"background-color: {self.bg_color.name()}; color: {'#000000' if self.bg_color.lightness() > 128 else '#ffffff'};"
        )

    def _save_and_accept(self):
        self.settings.setValue("materials/auto_mount", self.auto_mount_check.isChecked())
        self.settings.setValue("materials/default_dir", self.default_mat_edit.text())
        self.settings.setValue("materials/filter_mode", self.filter_combo.currentIndex())

        self.settings.setValue("viewport/show_grid", self.show_grid_check.isChecked())
        self.settings.setValue("viewport/show_axes", self.show_axes_check.isChecked())
        self.settings.setValue("viewport/bg_color", self.bg_color.name())
        self.settings.setValue(
            "viewport/skybox", self.skybox_combo.currentData() or ""
        )
        self.settings.setValue("viewport/fov", self.fov_spin.value())

        self.settings.setValue("defaults/fps", self.default_fps_spin.value())
        self.settings.setValue("defaults/culling", self.culling_default_check.isChecked())
        self.settings.setValue("defaults/proximity_skin", self.proximity_default_check.isChecked())
        self.settings.setValue("defaults/autoplay", self.autoplay_check.isChecked())
        self.settings.setValue("defaults/loop", self.loop_default_check.isChecked())
        self.settings.setValue("defaults/shape_key_mode", self.shape_mode_default_check.isChecked())

        view_modes = ["textured", "solid", "uv_checker"]
        view_index = max(0, min(self.view_mode_combo.currentIndex(), 2))
        self.settings.setValue("model/view_mode", view_modes[view_index])
        self.settings.setValue("model/wireframe", self.wireframe_check.isChecked())
        self.settings.setValue("model/show_skeleton", self.skeleton_check.isChecked())
        self.settings.setValue("model/root_motion", self.root_motion_check.isChecked())

        self.settings.setValue("window/theme", self.theme_combo.currentIndex())
        self.settings.setValue("window/show_controls", self.show_controls_check.isChecked())

        self.settings.sync()
        self.setStyleSheet(dialog_stylesheet(self.theme_combo.currentIndex()))
        self.accept()