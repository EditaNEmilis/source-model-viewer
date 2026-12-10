from PySide6.QtCore import Qt, QSettings
from PySide6.QtWidgets import QDialog, QPushButton, QTextBrowser, QVBoxLayout

from viewer import __version__
from viewer.ui_style import DARK_THEME, LIGHT_THEME, dialog_stylesheet


_PAGE_STYLE = (
    "body { font-family: 'Segoe UI', 'Noto Sans', sans-serif; "
    "font-size: 13px; color: #d6d8de; line-height: 150%; }"
    "h1 { font-size: 20px; color: #f2f3f7; margin: 0 0 4px 0; }"
    "h2 { font-size: 12px; color: #a9b1e8; margin: 18px 0 6px 0; "
    "text-transform: uppercase; letter-spacing: 1.5px; }"
    "p { margin: 4px 0 10px 0; }"
    "code { font-family: 'Cascadia Mono', 'Consolas', monospace; "
    "font-size: 12px; color: #8fd0ff; background: #23252d; padding: 1px 5px; }"
    "table { border-collapse: collapse; margin: 6px 0 12px 0; }"
    "td { padding: 3px 16px 3px 0; vertical-align: top; }"
    "td.k { color: #f0c674; font-family: 'Cascadia Mono', 'Consolas', monospace; "
    "font-size: 12px; white-space: nowrap; }"
)

_PAGE_STYLE_LIGHT = (
    "body { font-family: 'Segoe UI', 'Noto Sans', sans-serif; "
    "font-size: 13px; color: #20222a; line-height: 150%; }"
    "h1 { font-size: 20px; color: #10121a; margin: 0 0 4px 0; }"
    "h2 { font-size: 12px; color: #3f4ea8; margin: 18px 0 6px 0; "
    "text-transform: uppercase; letter-spacing: 1.5px; }"
    "p { margin: 4px 0 10px 0; }"
    "code { font-family: 'Cascadia Mono', 'Consolas', monospace; "
    "font-size: 12px; color: #1a5fb4; background: #e2e5ec; padding: 1px 5px; }"
    "table { border-collapse: collapse; margin: 6px 0 12px 0; }"
    "td { padding: 3px 16px 3px 0; vertical-align: top; }"
    "td.k { color: #8a5a00; font-family: 'Cascadia Mono', 'Consolas', monospace; "
    "font-size: 12px; white-space: nowrap; }"
)


def _page(title, body, theme=DARK_THEME):
    style = _PAGE_STYLE_LIGHT if theme == LIGHT_THEME else _PAGE_STYLE
    return (
        "<html><head><style>" + style + "</style></head>"
        "<body><h1>" + title + "</h1>" + body + "</body></html>"
    )


def show_help_dialog(parent, title, html, width=560, height=540):
    theme = QSettings("SourceModelViewer", "Settings").value(
        "window/theme", DARK_THEME, type=int)
    if theme == LIGHT_THEME and _PAGE_STYLE in html:
        # Callers build pages with the default dark style. Swap the
        # embedded page style so the text stays legible in light theme.
        html = html.replace(_PAGE_STYLE, _PAGE_STYLE_LIGHT, 1)

    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    dialog.setAttribute(Qt.WA_DeleteOnClose)
    dialog.resize(width, height)
    dialog.setStyleSheet(dialog_stylesheet(theme))

    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(16, 16, 16, 14)
    layout.setSpacing(10)

    browser = QTextBrowser()
    browser.setReadOnly(True)
    browser.setOpenExternalLinks(False)
    browser.setHtml(html)

    close_button = QPushButton("Close")
    close_button.clicked.connect(dialog.accept)

    layout.addWidget(browser)
    layout.addWidget(close_button, 0, Qt.AlignRight)

    dialog.exec()


def controls_html(theme=DARK_THEME):
    rows = [
        ("Left drag", "Rotate camera"),
        ("Middle drag", "Pan camera"),
        ("Right drag", "Zoom in and out"),
        ("Wheel", "Zoom"),
        ("Shift + drag", "Pan camera"),
        ("Ctrl + Left drag", "Move model"),
        ("M", "Toggle model move mode, then Left drag"),
        ("Ctrl + O", "Open model (SMD, VTA, DMX, MDL, VMDL_C)"),
        ("Drag and drop", "Drop one of those model files onto the window"),
        ("Ctrl + ,", "Open Settings dialog"),
        ("Ctrl + Shift + M", "Set materials folder manually"),
        ("Ctrl + R", "Reset camera"),
        ("Ctrl + M", "Reset model position"),
        ("Ctrl + Shift + R", "Reset camera and model"),
        ("F1", "Open this dialog"),
        ("Space", "Play / Pause"),
        ("Left / Right", "Step one frame"),
        ("Home / End", "Jump to first / last frame"),
        ("Step buttons (\"|&lt;\", \"&lt;\", \"&gt;\", \"&gt;|\")",
         "First / previous / next / last frame"),
        ("Loop checkbox", "Wrap playback at the end (on by default)"),
        ("Clip info label",
         "Frames / fps / duration / looping of the selected clip"),
        ("Model info label",
         "Triangles, bones, materials and clip count of the loaded model"),
        ("Clip dropdown", "Switch between animation clips (DMX, SMD, MDL, GoldSrc, HL2 beta)"),
        ("Pose parameter sliders",
         "Blend a multi-blend sequence in one or two dimensions (walk/run directions, aim grids)"),
        ("Sequence slider", "Scrub through skeletal animation (SMD, DMX, MDL, GoldSrc, beta clips)"),
        ("Driver checkbox", "Let a driver bone control Intensity and Progress"),
        ("Bodygroup selectors",
         "View > Bodygroups... picks a variant for each bodypart"),
        ("Root Motion",
         "View > Root Motion moves the model with the sequence movement data"),
        ("View > Materials...",
         "List materials, their texture paths and any missing textures"),
    ]

    table = "<table>"
    for key, action in rows:
        table += (
            "<tr><td class=\"k\">" + key + "</td><td>" + action + "</td></tr>"
        )
    table += "</table>"

    body = (
        "<h2>Mouse and keyboard</h2>" + table +
        "<h2>Playback bar</h2>"
        "<p><code>Play</code> starts or pauses the active animation "
        "(<code>Space</code>). "
        "<code>Progress</code> scrubs frames or shape keys. "
        "<code>Intensity</code> blends from the basis shape toward the selected shape. "
        "<code>FPS</code> sets playback speed.</p>"
        "<p>The step buttons (<code>|&lt;</code>, <code>&lt;</code>, <code>&gt;</code>, "
        "<code>&gt;|</code>) jump to the first, previous, next or last frame. "
        "<code>Left</code> / <code>Right</code> step one frame and "
        "<code>Home</code> / <code>End</code> jump to the first / last frame. "
        "<code>Loop</code> wraps playback at the end (on by default), and the "
        "clip info label reports the selected clip's frames, fps, duration and "
        "looping flag.</p>"
        "<p><code>Shape Key Mode</code> shows each target as an independent shape. "
        "Turn it off to blend targets as a sequence. "
        "<code>Skel</code> applies skeletal deformation. "
        "<code>Driver</code> lets a driver bone control intensity and progress.</p>"
        "<p><code>Clip</code> selects an animation clip (DMX, SMD sequence, "
        "compiled MDL sequence, HL1 alpha sequence, or retail GoldSrc sequence). "
        "<code>Sequence</code> scrubs through the current skeletal animation.</p>"
        "<p>Sequences with several blends (retail MDL and retail GoldSrc) show "
        "<code>Pose</code> sliders instead of a direction list. One slider covers "
        "1D direction grids such as <code>walk_all</code>. Two sliders cover 2D "
        "grids such as <code>Aim_all</code>. The neighbouring blend cells are "
        "interpolated continuously.</p>"
        "<p><code>View &gt; Root Motion</code> applies the sequence movement "
        "table, so walk and run cycles travel instead of running in place. "
        "<code>View &gt; Bodygroups...</code> switches each bodypart variant "
        "without leaving the model.</p>"
        "<h2>Viewport and Model</h2>"
        "<p>Use <code>View</code> to toggle the ground grid, 3D axes, "
        "material view (Textured, Solid Color, UV Checker), wireframe overlay, "
        "and skeleton overlay. The same options live in "
        "<code>File &gt; Settings...</code> (Ctrl+,) under Viewport and Model.</p>"
        "<p>The background can be a skybox instead of a solid color. Skyboxes "
        "live in <code>viewer/assets/skybox/</code>: each subfolder is one "
        "skybox, either a six face cubemap set or a single panorama image. "
        "Pick one in <code>Settings &gt; Viewport</code> with live preview. "
        "the bundled <code>sky_day01</code> cubemap ships with the app.</p>"
        "<h2>Materials and Textures</h2>"
        "<p>Compiled MDL models auto-mount their workshop or game materials directory. "
        "You can also manually set a directory via <code>File &gt; Set Materials Folder...</code> "
        "or configure default search directories in <code>File &gt; Settings...</code> (Ctrl+,).</p>"
    )

    return _page("Viewer Controls", body, theme)


def animation_html(theme=DARK_THEME):
    body = (
        "<h2>Shape keys</h2>"
        "<p>Each target is one static shape. In <code>Shape Key Mode</code> the viewer "
        "shows targets one at a time, and <code>Intensity</code> blends from the basis "
        "mesh to the selected shape. This matches how VTA and DMX store flex shapes.</p>"
        "<h2>Sequences</h2>"
        "<p>With <code>Shape Key Mode</code> off, targets are treated as keyframes and "
        "blended in order. Use this for true vertex animation frames.</p>"
        "<h2>VTA notes</h2>"
        "<p>The first target is treated as the basis and should contain every vertex in "
        "its reference position. Later targets are sparse and only list changed vertices. "
        "Vertex IDs refer to the order of vertices in the reference SMD triangles block.</p>"
        "<h2>DMX notes</h2>"
        "<p>DMX delta states store offsets from the mesh, so the parser adds them onto "
        "the base positions. A synthetic basis target is inserted so the shapes line up "
        "with the VTA model.</p>"
        "<p>DMX files can contain multiple animation clips. Use the <code>Clip</code> "
        "dropdown to select one. The <code>Sequence</code> slider lets you scrub through "
        "the clip.</p>"
        "<h2>MDL skeletal clips</h2>"
        "<p>Compiled Source MDL sequences decode to clips with fps, looping flag, "
        "and duration. External <code>.ani</code> blocks and <code>$includemodel</code> "
        "chains merge into the same dropdown. Animation-only MDLs (no "
        "<code>.vvd</code>/<code>.vtx</code>) still load bones and clips.</p>"
        "<p>Multi-blend sequences interpolate across their blend grid using the "
        "model's pose parameters. A 9x1 <code>walk_all</code> becomes one "
        "direction slider. A 3x3 <code>Aim_all</code> becomes two sliders. The "
        "surrounding cells (up to four on a 2D grid) are sampled and blended "
        "per bone, with rotations interpolated in quaternion space.</p>"
        "<p><code>Root Motion</code> reads <code>mstudiomovement_t</code> blocks "
        "for the active blend cells and moves the model by the blended movement "
        "vector. It is off by default. Enable it in the View menu or the Model "
        "settings tab.</p>"
        "<p>Retail MDL bodygroups decode every bodypart variant. Use "
        "<code>View &gt; Bodygroups...</code> to switch variants. The current "
        "clip and frame are preserved.</p>"
        "<h2>HL1 alpha notes</h2>"
        "<p>Version 6 alpha sequences decode per-bone position/rotation tracks. "
        "Event and pivot blocks are skipped via the track-base pointer, and sparse "
        "tracks hold by frame number. Walk clips carry root motion, so the model "
        "may jump from the bind pose on frame 0, use <code>Ctrl+M</code> to "
        "recenter. <code>View &gt; Root Motion</code> applies the stored "
        "linearmovement over the clip. Bodypart variants are selectable in the "
        "Bodygroups dialog.</p>"
        "<p>Version 4 alpha models open with their skeleton, bone hierarchy and "
        "sequence names. Geometry, textures and animation tracks use an "
        "undocumented layout. Those clips hold the bind pose and the status bar "
        "reports the limitation.</p>"
        "<h2>GoldSrc retail notes</h2>"
        "<p>Version 10 local sequences decode from compressed values with the "
        "bone table base and scale. One clip per sequence. Sequences with several "
        "blends get sliders named from their motion type (for example "
        "<code>XR</code>) and the controller table, and the neighbouring blends "
        "are interpolated. Walk cycles use the sequence's linearmovement for "
        "optional root motion. Missing tracks hold the bind pose.</p>"
        "<h2>HL2 beta notes</h2>"
        "<p>Beta v37 clips decode per-bone rotation streams into playable clips. "
        "Some single-frame poses are intentionally static. Movement blocks in "
        "the animation records feed <code>View &gt; Root Motion</code>, so walk "
        "and run cycles can travel with the right direction and turn angle.</p>"
        "<h2>Driver bone</h2>"
        "<p>A bone such as <code>vertexAnimDriver</code> can drive a vertex animation. "
        "Its X position sets intensity from 0 to 1, and its Y position sets progress "
        "from 0 to 1.</p>"
    )

    return _page("Animation Guide", body, theme)


def formats_html(theme=DARK_THEME):
    body = (
        "<h2>MDL / VVD / VTX</h2>"
        "<p>Compiled Source engine models. The viewer parses the main <code>.mdl</code> header, "
        "reconstructs LOD 0 vertex pools from <code>.vvd</code> files, and reads optimized "
        "hardware triangle strips and lists from <code>.vtx</code> files (including dx90, dx80, "
        "and generic vtx formats). Bones and skin-family tables are loaded directly. "
        "Retail bodyparts keep every model variant for the Bodygroups dialog, and "
        "multi-blend sequences interpolate through their pose parameters. "
        "Demand-loaded <code>.ani</code> blocks and <code>$includemodel</code> chains "
        "are resolved too.</p>"
        "<h2>GoldSrc MDL (HLMDL)</h2>"
        "<p>Half-Life 1 compiled models (IDST version 10). Loads bodyparts, "
        "bone hierarchy, bind pose, skin family 0 translation, and embedded "
        "8-bit palettized textures, including external <code>T.mdl</code> "
        "texture companion files (case-insensitive). Masked textures use binary "
        "transparency. Each bodypart exposes its model variants through the "
        "bodygroup dialog, and only the selected variant is drawn. Switching "
        "variants keeps the current clip, frame and blend position. "
        "Local sequence group 0 decodes to playable clips with interpolated "
        "blends and optional linearmovement root motion. "
        "External <code>IDSQ</code> animation libraries "
        "explain themselves instead of failing to load.</p>"
        "<h2>HL1 alpha MDL (v4, v6)</h2>"
        "<p>Half-Life 1 alpha models: 60-byte bones, shared texture entries, flat "
        "triangle lists, bind pose from the first sequence, every sequence as "
        "a playable clip, optional root motion and selectable bodypart variants. "
        "Version 4 files expose their bone hierarchy and sequence names, but "
        "their geometry and animation tracks are not decoded.</p>"
        "<h2>HL2 beta MDL (v37)</h2>"
        "<p>2001-2003 era builds: 64-byte vertices, 196-byte bones, 68-byte meshes, "
        "and version 6 VTX strips. Geometry loads, including multi-bodypart "
        "models, and the bodygroup dialog switches each bodypart variant. "
        "Sequences decode into playable per-bone rotation clips with fps "
        "and looping flags. Movement blocks give those clips optional root "
        "motion, including turn angle.</p>"
        "<h2>Source 2 VMDL_C</h2>"
        "<p>Compiled Source 2 models: LZ4 + KV3 draw calls with VBIB-layout vertex/index "
        "buffers, positions, normals, UVs, and material names. The m_skeleton bone "
        "hierarchy, inverse bind poses and per-vertex blend indices/weights drive "
        "bind-pose skinning. MRPH morph sets become shape keys, and vmat_c / vtex_c "
        "materials resolve base color textures. Truncated trailing scene data loads "
        "the complete draw calls with a status-bar note.</p>"
        "<h2>SMD</h2>"
        "<p>ASCII StudioModel Data. Reference files contain nodes, skeleton, and "
        "triangles. Animation files contain nodes and skeleton only.</p>"
        "<h2>VTA</h2>"
        "<p>Vertex animation library. Never has a triangles block and needs a matching "
        "reference SMD.</p>"
        "<h2>DMX</h2>"
        "<p>Data Model eXchange. Supports <code>keyvalues2</code> ASCII and <code>binary</code> "
        "versions 1 through 5 and 9, plus the <code>binary_seqids</code> variant. Version 9 is "
        "the Source 2 encoding: a prefix element block, 32-bit string indices and array type "
        "ids 33-48. Model format 22 is covered too, including its "
        "<code>position$0</code> / <code>normal$0</code> / <code>texcoord$0</code> "
        "vertex streams. Shape keys and multiple animation clips load on every "
        "supported version.</p>"
        "<h2>VTF & VMT</h2>"
        "<p>Valve Texture Format (versions 7.0 to 7.5) and Valve Material templates. "
        "Supported VMT parameters include <code>$basetexture</code>, <code>$iris</code>, "
        "<code>$nocull</code>, <code>$no_draw</code>, <code>$selfillum</code>, <code>$color</code>, "
        "<code>$translucent</code>, and <code>$alphatest</code>.</p>"
    )

    return _page("Supported Formats", body, theme)


def about_html(theme=DARK_THEME):
    body = (
        "<h2>Version " + __version__ + "</h2>"
        "<h2>What it reads</h2>"
        "<p>Compiled Source models (.mdl, .vvd, .vtx) with skeletal clips, "
        "retail bodygroups, interpolated multi-blend sequences and optional "
        "sequence movement (root motion), GoldSrc "
        "Half-Life models (.mdl) with bodygroups, blend sliders and root motion, "
        "HL1 alpha (v4/v6) and HL2 beta (v37) models with "
        "playable clips, Source 2 models (.vmdl_c) with m_skeleton skeletons, "
        "morph sets / shape keys and vmat_c / vtex_c materials, "
        "SMD reference meshes, SMD skeletal sequences, "
        "VTA vertex animation, DMX models in KeyValues2 and binary (1-5, 9), "
        "DMX shape keys, and VTF/VMT materials.</p>"
        "<h2>DMX coverage</h2>"
        "<p>Binary 9 (Source 2) and <code>model</code> format 22 load with geometry, UVs, "
        "shape keys and animation clips. That includes the prefix element block, the "
        "32 + scalar array ids and the <code>position$0</code> / "
        "<code>normal$0</code> / <code>texcoord$0</code> vertex streams.</p>"
        "<h2>Built with</h2>"
        "<p>PySide6, PyOpenGL, and numpy.</p>"
    )

    return _page("Source Model Viewer", body, theme)
