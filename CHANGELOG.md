# Changelog

Changelog of each versions.

## [1.0.0] | Finally, a polished version!

*Took a while to make a Python alternative program of HLMV, huh?..*

### Fixed
- Truncated or corrupt files now fail with the documented parse errors instead of raw `struct.error`/`IndexError` escaping the GUI: retail MDL header, skin and bone tables. GoldSrc retail counts and offsets. VTF header length guard. VMDL MBUF and draw-call bounds. DMX empty data-start list and the profile-loop catch-all now only retries format errors. MRPH flex controller `max=0.0` no longer becomes `1.0`. VMT/VMAT magic checks aligned so `materialcheck` reports the real reason. Source 2 KV1 double string-table layout fallback fixed (reader construction was outside the try, leaking `_Truncated` past callers).
- Renderer: material props load before the first draw of each material (first frame used to draw with empty nodraw/blend/alphatest/tint and self-heal on the next paint). GL state in the model and skeleton passes is restored in `finally` blocks so a mid-batch exception cannot leave the matrix pushed or color mask altered. Skeleton sampling failures are recorded instead of silently swallowed. The blend-cell cache is cleared unconditionally on model switch. GL uploads outside paint run with the viewport context explicitly current.
- UI: passive clip sync in `update_animation_ui` no longer re-enters `clip_changed` and can autoplay mid-sync. Cancelling Settings restores the saved skybox instead of leaving the live preview behind. Materials, Bodygroups, Settings, and help dialogs delete on close instead of leaking as hidden children. Menu toggles (grid, axes, culling, wireframe, skeleton, view mode, proximity skin) persist like show-controls and root motion already did. The `materials/auto_mount` setting now gates compiled models too and DMX auto-mounts. Frame step keys no longer swallow events when nothing is loaded.
- Tools: zero counts print again in text reports (0 was dropped because `0 == False`). Unknown extensions report as unsupported instead of fall-through parsing. `materialcheck` actually probes `materials/`-prefixed refs and plain `$basetexture "name"` refs, with consistent missing-shader severity.
- VTX strip indices are bounds-checked against the group index buffer. A bogus strip is skipped instead of raising `IndexError`. HL2 beta clip-name dedup no longer burns a suffix on records skipped for bad frame counts.
- DMX skeletons now build their bone hierarchy: `_build_bones` used the model's `jointTransforms` list (pure `DmeTransform` entries, no `children`), so every bone had parent -1 and the skeleton overlay collapsed toward the origin. The `DmeJoint` elements are used first now, with `jointTransforms` only as a fallback.
- Vertex animation targets are no longer reused blindly on the next reference model: DMX and SMD exports of the same model share vertex counts and links but not vertex order, so applying DMX shape keys to an SMD tore the mesh. Reuse now verifies sampled vertex positions match. Mismatches drop the targets and say so in the status bar.
- Materials and Bodygroups dialogs are readable in both themes: nested containers (`QScrollArea`, form body, table) fell back to the system light palette while labels used dark-theme text. The stylesheet now themes `QWidget`, scroll areas, table headers, and selection colors.
- `is_vmat_c_file` scans the resource block table for REDI/DATA instead of fixed offsets (block order varies per resource. Fixed offsets rejected every real `.vmat_c`).

### Changed
- Help dialogs document skyboxes, GoldSrc and retail MDL blend sliders uniformly, and drop stale claims ("beta probe", retail-only pose sliders, pre-MDL status tips).

### Removed (dead code, grep-verified no callers)
- `read_vmdl_c_info`, `BETA_ANIMDESC_SIZE`, `is_gldsrc_version`, `is_goldsrc_anim_lib`, `STUDIO_NF_ADDITIVE`, VTF `_block_size`, DMX `_get_time_array`, renderer `reset_view`/`set_skybox_faces`/`clip_metadata`/`current_clip_name`, viewport wrappers, `app_icon_path`, help `DIALOG_STYLE` alias, tools `_common.main` stub, the unused `animblock` parameter plumbing in `mdl_anim`, and unused params/locals in the MDL and GoldSrc parsers.

### Internal cleanup
- Leaf dedupes with no behavior change: shared normalizer (pose/skinning), shared cstring and quaternion helpers (mdl_anim), GoldSrc `_bone_world_matrices`/`_read_skin_table`/`_append_corner`/`_decode_embedded_texture`, shared text-line reader (flex_info), `_normalize_normal` reuse in DMX, `_make_slider`/`_load_error`/`_mount_materials_dir`/`_bodygroup_groups` in the main window, renderer `_push_model_transform` and `_draw_model_batches`, identical VVD fixup branches collapsed.

## [0.9.0] | Controls and UIs, other works

### Added
- Playback bar frame step buttons (`|<`, `<`, `>`, `>|`) and a Loop toggle (on by default).
- Keyboard shortcuts: `Space` to play/pause, `Left` / `Right` to step one frame, `Home` / `End` to jump to the first / last frame.
- Clip info readout showing the selected clip's frames, fps, duration and looping flag.
- Settings Playback Defaults: autoplay on load, default loop state and default shape key mode.
- Settings Window tab: remember window geometry, show/hide playback controls, and a dark/light dialog theme.
- Live texture filtering: Trilinear / Bilinear / Nearest is now applied to Source 1 RGBA and Source 2 compressed texture uploads.
- Control panel rework: playback, clip and readout rows are grouped with a separator, the clip dropdown and sequence slider are wider, and a persistent model info readout shows triangles, bones, materials and clip count.

### Fixed
- Clip info text is no longer clipped at the right edge of the control panel. It gets its own full-width readout row.
- HL2 beta clips whose bones froze because per-frame int16 streams were decoded as a single held RLE value.
- HL2 beta clips with small zero-base motion blocks that produced no bone attribution and stayed static.
- The existing `materials/filter_mode` setting was saved but never applied.
- Stale help dialog text for beta, Source 2 and GoldSrc.
- Version, help, About and format docs refreshed for 0.9.0.
- On the local samples the static clips were widespread before the fix: Alyx had 121 of 341, Antlion 7 of 69 and Assassin 1 of 17. The decoder now animates those clips instead of holding the bind pose. Exact remaining counts vary per model.

### [0.9.1]

#### Added
- DMX `binary` encoding version 9 (Source 2): the prefix element block before the string table, int32 string count, array type ids 33-48 and the `uint64` / `uint8` scalar types. All four Binary9 samples parse, with documents identical to the same models in binary 3/4/5.
- DMX `model` format version 22: `position$0` / `normal$0` / `texcoord$0` vertex streams and their index arrays, so Source 2 model sources load geometry, UVs and shape keys instead of an empty mesh.
- `binary_seqids` files are routed through the binary parser alongside `binary`.

#### Fixed
- DMX files without `flipVCoordinates` no longer raise `UnboundLocalError` while building the reference model, so animation-only files such as `VertexAnim.dmx` load.
- Supported Formats and About help pages refreshed for 0.9.1.

### [0.9.2]

#### Added
- Headless check tooling in `viewer/tools/`: `modelcheck.py` (SMD/VTA/MDL/VMDL_C/DMX sanity checks), `texturecheck.py` (VTF/VTEX), `materialcheck.py` (VMT/VMAT_C) and `run_testfiles.py` (smoke test over the bundled test files). They reuse the viewer parsers without importing the GUI, and support `-r`, `-q`, `--strict` and `--json`.
- Application icons wired in from `viewer/assets/icos/`: colored and black silhouette sets with 32/64px variants, applied to the app and main window and refreshed when the dialog theme changes.
- Viewport skyboxes from `viewer/assets/skybox/`: each subfolder is one skybox, either a six-face cubemap set (VTF or common image files, with or without an underscore before the face suffix) or a single panorama image converted to cube faces. Settings Viewport tab picks the skybox with live preview behind the dialog, defaulting to the first discovered skybox. No skybox keeps the solid background color. A bundled `sky_day01` cubemap ships with the app, and the face axis mapping was verified by exact shared-edge matching between adjacent faces.

#### Fixed
- VTF `UVWQ8888` and `UVLX8888` were sized as 8 bytes per pixel instead of 4, so those files failed with an image data overrun error.
- VTF `RGBA16161616` / `RGBA16161616F` and the float formats `R32F`, `RGB323232F` and `RGBA32323232F` had byte counts but no decoders and now decode to RGBA.
- VTEX uncompressed 16/32-bit formats (`R16`, `RG1616`, `RGBA16161616`, `R16F`, `RG1616F`, `RGBA16161616F`, `R32F`, `RG3232F`, `RGB323232F`, `RGBA32323232F`) now decode. Their mip byte counts were missing, so mip chains sliced at the wrong size.
- Skybox faces were built without the forward offset, so every quad plane passed through the camera eye and rasterized to nothing. Skyboxes now render behind the grid and model.

### [0.9.3]

#### Added
- Drag and drop: dropping an SMD, VTA, DMX, MDL or VMDL_C file on the window
  loads it through the normal open path. Extra files in one drop are ignored.
- `View > Materials...`: lists every material with its resolved VTF or VTEX
  path, flags missing textures, and can mount a materials folder without
  leaving the dialog.
- GoldSrc bodygroup selectors: one dropdown per bodypart in the control panel.
  Switching rebuilds the mesh in place and keeps the camera and the current
  animation frame.
- HL2 beta (v37) bodygroup selectors: every bodypart variant that carries
  geometry is decoded and selectable.
- Retail MDL clips now come from the sequence table, so the dropdown lists
  sequence names (`walk_all`, `idle_subtle`) instead of raw animation names.
  The first blend is the default.
- A Blend selector appears for multi-blend sequences such as `walk_all` and
  `run_all`, letting each blend direction be played without adding nine entries
  to the clip list. Switching a blend keeps the current frame.

#### Fixed
- Retail (v44+) MDL models reported zero materials even though their meshes
  rendered. The material set is now filled while triangles are decoded.
- Retail MDL animation descriptions were read with the wrong struct size and
  field offsets, and bone entries used the HL2 beta flag layout. Version 44+
  files now use the 100 byte description, the Source 2013 flag bits, value
  pointers for animated rotations and positions, and the linked bone entry
  chain. The HL2 models in `viewer/temp/models/humans/group01` now expose their
  clips with the right bone counts instead of one static bone.
- `$includemodel` animation paths now resolve from the game's `models` root
  and parent directories, so shared animation models are found when they sit
  beside the model tree.
- HL2 beta (v37) models loaded their skeleton and clips but rendered no
  geometry. Beta VTX version 6 files use 9-byte mesh headers and a different
  LOD layout, so the retail chain locator found nothing. A new locator matches
  the MDL mesh counts against the VTX LOD blocks, and every bodypart variant
  decodes into the shared bodygroup pool.
- GoldSrc models with several variants in a bodypart rendered every variant
  stacked together. Only the selected variant per bodypart is drawn now, and
  the variant pools stay available for switching.
- Switching a bodygroup no longer moves the ground grid and axes. The renderer
  keeps the model center from the initial fit instead of recomputing it from
  the new variant's bounds.
- Switching a bodygroup no longer restarts the skeletal animation at frame 0.
  The current frame is restored after the mesh rebuild.

### [0.9.4]

#### Added
- True multi-blend interpolation for retail MDL sequences. Sequences with a
  `groupsize` grid now expose one pose parameter slider per active axis, and
  the renderer bilinearly blends the surrounding blend cells instead of
  snapping to a single direction. This covers 1D direction grids such as
  `walk_all` (9x1) and 2D grids such as `Aim_all` (3x3).
- Pose parameter sliders use the model's `mstudioposeparamdesc_t` names,
  ranges and direction, so `move_yaw` runs -180..180 and `aim_pitch` uses
  the values baked into the sequence.
- `View > Root Motion` and a Settings Model option: walk and run cycles now
  travel using the sequence movement table (`mstudiomovement_t`). The frame
  label reports the current travel distance, and the offset follows the
  active blend weights.
- Retail MDL bodygroups: every bodypart model variant is decoded into the
  shared bodygroup pool, so HL2 models with alternate hands, weapons,
  briefcases, propellers and similar parts can switch variants.
- `View > Bodygroups...`: one selector per bodypart, live preview, and a
  reset to the model's default selection. The old bottom control-panel row
  is gone.

#### Fixed
- Demand-loaded animation blocks were read from the wrong base. Version 44+
  headers store `numanimblocks` / `animblockindex` at 0x160/0x164 and the
  table is an array of 8 byte `mstudioanimblock_t` entries. The old lookup
  searched `studiohdr2_t` and indexed it as 4 byte offsets. Clips whose
  animation lived in an `.ani` block now decode the real per-bone tracks.
- `animindex` for an animation in a demand-loaded block is relative to the
  block start, not the animation description. Pelvis and other position
  tracks from such blocks previously read unrelated MDL bytes.
- Quaternion64 and Quaternion48 rotation tracks used the wrong component bit
  widths. They now match `compressed_vector.h` (21/21/21 and 16/16/15 bits
  plus the sign bit), fixing collapsed, over-rotated HL2 poses.
- RLE rotation and position tracks are decoded with each bone's
  `rotscale` / `posscale` from `mstudiobone_t` instead of fixed
  `2*pi/65536` and `1/64` constants.
- The pose parameter table is read from the local header, so sequence
  `paramindex` entries resolve to their real names and ranges.
- Bodygroup swaps keep the current clip and frame, including on models whose
  skeleton is rebuilt for the new variant.

### [0.9.5]

#### Added
- GoldSrc retail sequences with several blends now form one clip with blend
  sliders instead of one identically named clip per blend. Axis names come
  from the STUDIO_* motion type and the model's bone controller table, and
  ranges come from the sequence's blend start/end values. Neighbouring blends
  are interpolated by the existing multi-blend renderer path.
- GoldSrc walk and run sequences feed `linearmovement` into the shared Root
  Motion system, so the toggle in the View menu and Model settings moves the
  model. HL1 alpha clips carry their linearmovement too.
- GoldSrc bodygroup switches now explicitly preserve the blend slider
  position, root motion setting and selected clip, in addition to the camera
  and current frame.
- HL1 alpha (v6) bodyparts are exposed through the Bodygroups dialog. The
  parser records each variant's vertex and triangle range and draws one
  option per bodypart, while clips and embedded textures stay shared when
  switching.
- HL1 alpha v4 files now open. Their bone hierarchy, bone positions, sequence
  names, frame counts and loop flags are decoded into a bind-pose skeleton.
  The status bar reports which parts of the file are still undecoded.
- HL2 beta (v37) movement blocks are decoded. 1778 clips across the bundled
  beta samples now carry displacement and turn angle for the shared Root
  Motion toggle, including walk directions that point the right way.
- Headless model checks report animation clip, bodygroup, blend cell and
  root motion counts for compiled MDLs, and warn on inconsistent blend grids.

#### Fixed
- Removed an unused duplicate of the GoldSrc bodygroup composer. All formats
  now use the single shared composition helper, which also pads empty
  bodypart groups correctly.
- Quake IDPO files now report that they are a different model format instead
  of failing a Source MDL magic check.
- Headless model checks no longer reject an MDL before the parser can give a
  format-specific explanation.
- Bodygroup variants with different bounds are now shifted so their center
  lands on the existing grid center instead of drifting off-axis. The camera
  re-fits its distance to the new bounds without changing the view angle.

#### Notes
- GoldSrc blend sliders have no textual pose parameter names in the file
  format. Labels are derived from motion flags such as `X`, `YR` or `XR` and
  the controller index where one matches.
- GoldSrc root motion applies the sequence's single linearmovement vector
  linearly over the clip. Engine auto-move driven by motiontype/motionbone is
  not decoded.
- Alpha v4 geometry, textures and animation tracks use an undocumented
  layout. v4 samples show the skeleton and clip list but no mesh.

## [0.8.0] | Source 2 update

### Added
- `.vtex_c` import: texture header, extra-data table and full mip chain, including LZ4-compressed mips. DXT1, DXT5, BC4, BC5 and BC7 upload as compressed GL textures. RGBA8888, BGRA8888, I8, IA88, A8 and R8 decode to RGBA.
- `.vmat_c` import: shader name and parameter arrays, so each Source 2 draw call resolves its base color map through `g_tColor` / `TextureColor`.
- VMDL draws record their full material resource paths, and the renderer resolves `.vmat_c` then `.vtex_c` from the mounted materials folder.
- VMDL vertex layouts are read from the MBUF attribute table (format and offset per attribute), so half-float TEXCOORD streams decode correctly.
- Source 2 surfaces are shaded by a small GLSL program: diffuse lighting, normal maps from `g_tNormal` (BC5 or BC7) and ambient occlusion from `g_tAmbientOcclusion` or the green channel of `g_tCombinedMasks`. Fixed-function rendering remains the fallback when the shader cannot compile.
- VTEX clamp flags now drive texture wrap modes, so UVs that leave 0..1 wrap instead of clamping.

### Fixed
- KV3 v1 decoding now handles both string-table placements found in compiled resources. VMAT payloads previously failed with an unsupported node type.
- Resource block offsets are resolved from the offset field address instead of the block table start.
- LZ4 block decompression copies literals and matches in slices instead of byte loops.
- Source 2 materials no longer inherit Source 1 alpha test and blending, which discarded or washed out surfaces whose alpha channel is a mask. Opaque Source 2 materials also leave the framebuffer alpha untouched.
- VMDL vertex normals are rebuilt from the triangle geometry. The NORMAL stream in these files does not decode into a usable surface normal, which produced blotchy lighting and an unusable tangent frame.

### [0.8.1]

#### Added
- VMDL skeletons: the `m_skeleton` bone hierarchy, inverse bind poses and per-vertex blend indices/weights feed the existing rig, skeleton overlay and skinning pipeline. Bind-pose skinning reproduces the original vertex positions.
- VMDL morph sets: `MRPH` parsing, atlas delta decoding and 98 shape keys in the existing Shape Key Mode
- VMDL models accept external SMD sequences through the existing rig

## [0.7.0] | Improvement works

### Added
- Viewport toggles for ground grid and 3D axes, available in the View menu and the Viewport settings tab with persistence.
- Model settings tab with material view modes (Textured, Solid Color, UV Checker), wireframe overlay, and skeleton overlay.
- Skeleton overlay draws bones and joints from the current clip pose with bind pose fallback, on top of the mesh with depth testing off.
- Retail GoldSrc v10 sequence decoding: local seqgroup 0 blends decode to playable clips with fps and looping flags. External seqgroup clips report a status note and hold the bind pose.
- HL2 beta v37 rotation decoding: 92 byte animation records off the 0xB4 header slot decode per-bone RLE rotation tracks (entry-relative offsets, bind pose plus raw times bone rot scale).
- HL2 beta clip names: single-animation sequences from the 0xCC table name their animation explicitly, and the file's a_ name pool is used positionally for its leading run once it validates against those sequence names (Alyx 280/341, c17 187/187). Anything unnamed stays anim_N.

### Fixed
- Removed the dead duplicate paint path so background color and grid toggles apply reliably.
- Fixed the File menu duplicate materials entry and double separator.
- Split grid and axis drawing so each toggle controls one pass.
- Applying Settings no longer snaps a posed model back to its rest shape. Weight rebuilds keep the current skeletal frame, so playback resumes where it was.
- HL2 beta multi-bodypart models load every part. The bodypart table base and the VTX topology now come from the real model slots, and strip matching retries while dropping one unmatched part so a missing variant cannot hide the rest. c17 citizen bodies load with the head again.
- Beta animation search requires plausible bone data before trusting a table, so stray text matches no longer surface as bogus clips.
- Materials auto-mount now also walks up from the model's folder, so a materials/ dir next to it or a few levels above is found (temp/materials for a model in temp/model). Beta texture lookup previously mounted nothing and models rendered untextured.
- Beta era VTFs (version 7.0/7.1 with the sized header) decode through the standard header layout instead of the legacy minimal one, which misread dimensions and the image format. All 35 Alyx VTFs decode.
- Beta models now report their used material names instead of an empty set.
- Internal cleanup: the 850 line beta animation decoder is now a short orchestration pass over focused helpers (naming, bind pose, enumeration, grouping, pairing, collection, attribution, decode), verified byte identical on all four models. Also removed a dead run predicate and the unused slot bookkeeping.

### [0.7.1]

#### Added
- Retail GoldSrc clips now expose every declared animation blend as a separate selectable clip, with blend and sequence-group metadata.
- External GoldSrc `IDSQ` sequence groups are resolved beside the base model, validated, and decoded into the same clip format as local animations. Missing or invalid companions remain available as bind-pose clips with a status note.

#### Fixed
- Corrected the retail `mstudioseqdesc_t` sequence-group and blend-field offsets.
- Opening a replacement primary model now clears skeletal clips owned by the previous model. Empty clip input resets renderer state, and duplicate clip names retain independent metadata.
- Internal cleanup resolved unused imports and locals, initialized the beta multi-run fallback state, and removed stale explicit boolean comparisons.

## [0.6.0] | MDL and Preferences

### Added
- Compiled Source engine model support (`.mdl`).
- Binary vertex buffer decoder (`.vvd`) supporting LOD 0 vertex reconstruction and fixup tables.
- Hardware strip and index decoder (`.vtx`) supporting triangle lists (TRILIST) and strips (TRISTRIP) across dx90, dx80, and generic vtx formats.
- Bone hierarchy and bind pose extraction directly from `mstudiobone_t` binary structures.
- Automatic material folder detection: scans up from `models/...` paths to automatically mount the game or workshop `materials` directory.
- Model `cdmaterials` search path resolution for automatic texture locating.
- Settings dialog (`File > Settings...`, `Ctrl+,`) with persistent storage (`QSettings`).
- Configurable preferences: Auto-mount materials toggle, default materials folder, background color picker, grid display, default FOV, default FPS, and default backface culling.
- VMT shader parameter support: `$nocull`, `$no_draw`, `$selfillum`, `$color` / `$color2`, `$translucent`, and `$alphatest`.
- Eye shader texture resolution: prioritizes `$iris` for character eyes to prevent blank scleras.
- Skin replacement table translation via `skinreference_index`.

### [0.6.1]

#### Fixed
- Compiled MDL textures rendered vertically mirrored. VVD texture coordinates
  are stored in the render-ready V convention, the parser now flags them
  pre-flipped instead of letting the renderer flip them a second time.
- Bodyparts after the first silently produced zero triangles. 
  `mstudiomodel_t.vertexindex` is a byte offset into the VVD vertex pool
  (48 bytes per vertex), not a vertex index. Multi-bodypart models now load
  all their bodygroups.
- VVD fixup reconstruction now only concatenates LOD 0 fixup runs instead of
  appending every LOD's vertices into the reconstructed pool.

### [0.6.2]

#### Added
- GoldSrc MDL (HLMDL) support: Half-Life 1 models (IDST version 10) load
  through a version dispatch in the compiled model parser, sharing the
  existing SmdModel pipeline, skinning, and validation tooling.
- Embedded texture decoding: 8-bit palettized textures are converted to
  RGBA at parse time and uploaded directly, with per-texture palette and
  no filesystem lookup.
- External texture companion files: models storing textures in a
  `<name>T.mdl` side file resolve automatically.
- Skin family 0 translation for mesh-to-texture assignment.
- STUDIO_NF_MASKED binary transparency (palette entry 255) via the
  existing alpha test path.
- STUDIO_NF_FULLBRIGHT mapped to the unlit render path.

#### Changed
- Renderer texture upload unified into a shared RGBA helper used by both
  the VTF and embedded texture paths.

#### Notes
- Chrome (sphere map) textures sample flat. Runtime sphere-mapped
  coordinates are not computed.
- Sequence animation data (compressed animvalues) is not loaded yet
  for retail GoldSrc models. Those show their bind pose. HL1 alpha
  sequences and Source skeletal clips already load as playable clips.

### [0.6.3]

#### Added
- HL2 beta model support (MDL version 37, 2001-2003 era builds): vertices
  load directly from the MDL as 64-byte records (blend weights, position,
  normal, UV), bones from the 196-byte struct including the poseToBone
  matrix, meshes from 68-byte entries, and triangles decode from the
  companion version 6 VTX strips. Bodyparts use the 16-byte entry layout
  with sequential 280-byte model slots.
- Compiled MDL skeletal animation loading: parses local `mstudioanimdesc_t` sequences and
  decodes per-bone RLE data (quaternion64/quaternion48 rotations, half-float positions,
  delta rotation/position channels) into playable clips.
- External `.ani` animation block container support, including animblock table discovery.
- `$includemodel` chain merging: opening a model now also loads animation clips from its
  included models when they sit next to it, with cycle protection.
- Animation-only MDL loads: missing `.vvd` / `.vtx` companions no longer abort parsing,
  bones and sequences still load.

#### Fixed
- Compiled models built with extended VTX headers rendered corrupted meshes:
  strip group, strip, and mesh header strides were guessed from the MDL
  version instead of read from the data. All three are now located by scoring
  candidate chains against the MDL topology, trying relative and absolute
  offset variants at every level of the bodypart/model/LOD hierarchy.
- VVD vertex pools built from interleaved fixup tables came out truncated.
  Newer compilers emit fixup runs of every LOD in file order. When those runs
  cover the LOD vertex count the pool is rebuilt by concatenating them in
  file order, otherwise vertices fall back to original pool order. Fixes
  missing body geometry on such models.
- Multi-bodygroup models derailed VTX chain discovery when a bodypart variant
  slot contained no geometry. Empty variants are now skipped while locating
  the strip chain.
- Strip group vertex ids are decoded through version-aware record layouts
  (9 bytes with id at +4 on current files, 15 bytes with id at +12 on beta
  ones), fixing scrambled vertex references.

### [0.6.4]

#### Added
- Half-Life 1 alpha MDL support (IDST version 6): shorter studiohdr,
  60-byte bones, shared 80-byte texture entries, flat triangle lists.
  The barney, polyrobo and prdroid samples load with bones, skinning,
  materials and embedded textures.
- External GoldSrc animation libraries (IDSQ, e.g. HD pack *01.mdl
  files) are detected and explain themselves instead of failing with
  a generic parse error.
- Source 2 compiled model inventory (`read_vmdl_c_info`): resource
  block table, material paths, source refs and mesh/drawcall
  estimates for `.vmdl_c` files.
- Source 2 mesh import (`viewer/vmdl_parser.py`): LZ4 + KV3 v1 MDAT
  draw-call reader plus MBUF (VBIB-layout) vertex/index buffers.
  `.vmdl_c` files open in the GUI with positions, normals, UVs and
  material names. Blend weights and the real skeleton still open
  (single dummy root bone for now). Files whose MDAT tail is
  truncated load their complete draw calls with a status-bar note.
- HL1 alpha sequence animation: every sequence decodes its per-bone
  position/rotation tracks into playable clips (fps, looping flag,
  frame-aware hold sampling for sparse tracks), wired to the clip dropdown.

#### Fixed
- Half-Life 1 alpha sequence table: the bone-track base is the +92
  `animindex` pointer, not the +44 `eventindex`. Sequences with events
  or pivots (polyrobo walk: 4 events + 4 pivots, dance: 24 events,
  barney shootgun: 1 event) previously decoded event bytes as bone
  headers and froze at the bind pose. Walk and shootgun now animate.
  sparse rot tracks sample by frame number instead of record index.
- Half-Life 1 alpha skeletons: bind positions and rotations are now
  read from the first sequence's track block (float pos quads,
  centidegree euler rot quads) instead of the zeroed bone-table
  fields. All sample skeletons validate with clean parent chains and
  joints inside the mesh bounds.
- External texture companion (`<name>T.mdl`, used by split Half-Life
  HD models) lookup is now case-insensitive.
- Missing tracks hold the bind pose instead of collapsing to the
  origin, so one bad track never breaks the whole model.

#### Changed
- Completely removed runtime recursive filesystem scanning in texture resolution to eliminate loading freezes.
- File open dialog now accepts `.mdl` and `.vmdl_c` alongside `.smd`, `.vta`, and `.dmx`. Compiled Source 1 and Source 2 models share one display path (materials mount, clip dropdown, status-bar report with animation errors and partial-tail notes).
- Alpha channel masking: textures with Phong specular masks are rendered opaque unless `$translucent` or `$alphatest` is explicitly enabled.
- Help dialogs updated with MDL pipeline details, Settings documentation, and 0.6.4 version info (alpha/beta/Source 2 coverage, clip playback).

#### Fixed
- `parse_mdl` now rejects Source 2 containers (`MRPH`) and GoldSrc animation libraries (`IDSQ`) with actionable messages instead of generic parse errors. `is_mdl_file`/`is_vmdl_c_file` route each kind to the right loader.
- Stacking sub-models: bodyparts now pick visible meshes rather than rendering all alternate options on top of each other.
- VTX `MeshHeader_t` struct stride aligned to 12 bytes to prevent index and material corruption across multi-mesh models.
- Prevented double `materials/materials/` path nesting when resolving VMT relative texture paths.
- Background color now applies immediately and persists across application restarts.

## [0.5.0] | VTF Support

### Added
- VTF (Valve Texture Format) texture loading from a user-selected materials directory.
- Supports DXT1, DXT3, DXT5, BGRA8888, BGRX8888, BGR888, RGB888,
BGR565, BGRA4444, BGRA5551, RGBA8888, ABGR8888, ARGB8888, I8, IA88,
A8, and UV88 formats.
- Per-material texture binding with automatic VTF file resolution
  (direct path, materials/prefix, and recursive filename search).
- Proper mipmap generation via `glGenerateMipmap` for trilinear filtering.
- White vertex color for textured draws to prevent hash-color tinting.
- Materials folder selector (File > Set Materials Folder, Ctrl+Shift+M).

### Changed
- MeshBuffers extended with texcoord buffer and per-range drawing
  for material-batched rendering.
- Renderer splits draw calls by material group for correct texture binding.
- UV coordinates passed through the full pipeline from SMD/DMX parsers
  to the GPU.

### Fixed
- Texture cache poisoning when materials folder is set after initial render
  (cache cleared on directory add).
- VTF format enum alignment with Source SDK *imageformat.h*.
  (ATI1N/ATI2N corrected to slots 38/37) ([i](https://github.com/ValveSoftware/source-sdk-2013/blob/88fa198fba3fb85d46d4c95018254693fdc3af0a/src/public/bitmap/imageformat.h)).

### [0.5.1]

#### Added
- VMT (Valve Material) fallback. When a material has no .vtf of its own, the viewer reads the
  matching .vmt and follows its `$basetexture` reference (or `$iris` for Eye shader
  materials, `$maintexture` as a last resort) to the real texture.
- New vmt_parser.py module with a small KeyValues tokenizer that skips nested blocks
  like Proxies and lowercases parameter names.

#### Fixed
- Out-of-range triangle indices could reach the GL index buffer on the textured draw
  path. `_build_material_batches` now validates indices the same way `_build_indices` does.
- DMX models with flipVCoordinates set had their V coordinate flipped twice. The model
  now carries a `uv_pre_flipped` flag and the renderer skips its own flip in that case.
- VTF 7.3+ files with a thumbnail decoded from a shifted offset. The low-res skip now
  only applies to 7.2 and older, since 7.3+ stores the thumbnail as its own resource
  and the high-res offset already points past it.
- Replaced the fragile *locals()* check in `open_dmx_model` with an explicit message
  variable initialized to *None*.
- The clip dropdown now syncs with the renderer's current clip by matching user data,
  so decorated labels like "ref (30 frames, 1.00s)" resolve correctly. `open_sequence`
  stores the clip name as user data too for consistency.

## [0.4.0] | DMX, Clips and Metadata

### Added
- DMX multi-clip animation support with clip selector and metadata (duration, frame count, FPS).
- Sequence scrub bar for skeletal animations (works for SMD and DMX sequences).
- Driver bone support for vertex animation (X position = intensity, Y/Z = progress).
- Backface Culling toggle (View menu) for faster rendering on closed meshes.
- Proximity Skin Fallback toggle (View menu) for meshes with degenerate skin weights.
- Styled Help dialogs (Viewer Controls, Animation Guide, Supported Formats, About) with a dark theme.
- Animation Validation dialog now shows bone mapping and vertex weight statistics.

### Changed
- Renderer split into `pose.py`, `skinning.py`, `mesh_buffers.py` and orchestration in `renderer.py`.
- VBO draw pass replaces per-triangle immediate mode. Much faster on dense meshes.
- Skeletal skinning now uses the reference rig inverse bind (fixes tearing with DMX + SMD sequences).
- Flex info TXT parser now also reads `driverbone` and `progressaxis`.
- Controls: improved model move mode with `M` key, consistent pan/rotate/zoom.

### Fixed
- Skeletal animation tearing caused by mismatched inverse bind (now using reference bind).
- Backface culling crash due to missing `set_backface_culling` method.
- DMX binary v3 loading (null byte after header, byte-length string tables).
- DMX attribute arrays with type codes starting at 15 (children, jointList, etc.).
- UnboundLocalError in `validate_animation` due to indentation issues.
- Model move mode now works reliably with `Alt`/`Ctrl` modifiers and `M` toggle.

### Removed
- Dead code from the old renderer (inline posing, skinning).

### [0.4.1]

#### Fixed
- Removed duplicate `_build_vertex_weights` method in renderer.py that silently
  overrode the proximity skin degenerate check.
- Moved `self.skinning.set_rig()` call inside the `if model and model.bones:`
  block in `set_model` to avoid calling it with None rig.

#### Changed
- SMD `NODE_PATTERN` regex now captures full bone names with `(.*)` instead of
  single character `(.)`.

## [0.3.0] | Lotta features and more

### Added
- VTA vertex animation support with shape-key and sequence modes.
- Intensity and Progress sliders for flex shape control (tx/ty simulation).
- Flex info TXT loading (target names, FPS, default intensity/progress).
- Skeletal animation from SMD sequences (Skel checkbox).
- Driver bone detection and control (vertexAnimDriver).
- Auto Match VTA IDs (View menu) to map VTA vertices by position.
- Skeleton rig and skinning (linear blend skinning with numpy).
- DMX (Data Model eXchange) parser for KeyValues2 and binary (versions 1-5).
- DMX mesh loading with shape keys (delta states).
- DMX animation list (first clip only at this stage).
- Validate Animation dialog to inspect VTA and skeletal mapping.
- numpy dependency for vectorized posing and skinning math.

### Changed
- Posed skeleton now uses proper AngleMatrix convention and reference inverse bind.
- VTA basis is taken from the first target, allowing sparse later targets.
- SMD parser now handles UTF-8/UTF-16 and Crowbar-style comments.

### Fixed
- VTA vertex ID matching on split vertices (grouping by position).
- SMD parsing of vertex links and optional weights.
- DMX binary parsing for version 4 (short/int index mix).
- DMX reference model building (jointList, baseStates, transforms).
- DMX vertex data extraction (positions, normals, textureCoords, joint weights).

## [0.2.0] | A fine prototype

### Added
- SMD (StudioModel Data) parsing of nodes, skeleton, triangles, and vertexanimation blocks.
- Triangle rendering with per-material colours (CRC32 hash to HSV).
- Camera with orbit (left drag), pan (middle drag), and zoom (wheel/right drag).
- Grid with coloured axes.
- Model offset (Ctrl+drag, Alt+drag, or M toggle for model move mode).
- Reset functions: camera (Ctrl+R), model position (Ctrl+M), all (Ctrl+Shift+R).
- Controls help dialog.

### Changed
- Camera controls reworked (left=rotate, middle=pan, right=zoom, shift/ctrl modifiers).
- Viewport now handles mouse events, keyboard shortcuts, and device pixel ratio.
- Renderer uses fixed-function pipeline with lighting and material colours.

### Fixed
- Duplicate toolbar buttons (removed, kept menu bar).
- Mouse right-click context menu disabled.
- Window focus for keyboard shortcuts.

## [0.1.0] | If it works, it works

### Added
- Initial project scaffolding (`main.py`, `viewer/__init__.py`, `viewer/main_window.py`, `viewer/viewport.py`, and `viewer/renderer.py`).
- Basic OpenGL widget with clear colour and depth test.
- Menu bar with File (Open, Exit), View (Reset View), Help (About).
- Open file dialog (placeholder).
- Status bar.
- Requirements file (`PySide6`, `PyOpenGL`).