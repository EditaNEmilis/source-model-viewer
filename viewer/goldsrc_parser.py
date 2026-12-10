### GoldSrc MDL (HLMDL) ###

import math
import ntpath
import os
import struct

import numpy as np

from viewer.smd_parser import (
    SmdBone,
    SmdFrame,
    SmdModel,
    SmdTriangle,
    SmdVertex,
)

from viewer.skeleton import (
    identity_matrix,
    local_transform_matrix,
    multiply_matrices,
    transform_point,
    transform_vector,
)

STUDIO_NF_FULLBRIGHT = 4
STUDIO_NF_ADDITIVE = 32
STUDIO_NF_MASKED = 64

TRANSPARENT_INDEX = 255

RETAIL_SEQUENCE_SIZE = 176
RETAIL_SEQUENCE_GROUP_SIZE = 104
RETAIL_SEQUENCE_HEADER_SIZE = 76
RETAIL_BONE_CONTROLLER_SIZE = 24

# STUDIO_* motion flags from the GoldSrc SDK's studio.h, used to label
# sequence blend axes when a model has no textual pose parameter names.
STUDIO_MOTION_TYPES = (
    (0x0001, "X"),
    (0x0002, "Y"),
    (0x0004, "Z"),
    (0x0008, "XR"),
    (0x0010, "YR"),
    (0x0020, "ZR"),
    (0x0040, "LX"),
    (0x0080, "LY"),
    (0x0100, "LZ"),
    (0x0200, "AX"),
    (0x0400, "AY"),
    (0x0800, "AZ"),
    (0x1000, "AXR"),
    (0x2000, "AYR"),
    (0x4000, "AZR"),
)


def _read_name(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("latin-1", errors="ignore").strip()


def _parse_bone_controllers(data: bytes, count: int, offset: int) -> dict:
    """Read mstudiobonecontroller_t records, keyed by controller index.

    GoldSrc controllers have no name string. ``index`` is the user-facing
    0-3 controller number (4 is the mouth), and ``type`` carries the
    STUDIO_* motion flags that a sequence blend axis refers to.
    """
    controllers = {}
    if count <= 0 or offset <= 0:
        return controllers
    for i in range(min(int(count), 64)):
        record = offset + i * RETAIL_BONE_CONTROLLER_SIZE
        if record + RETAIL_BONE_CONTROLLER_SIZE > len(data):
            break
        try:
            bone, ctrl_type, start, end, rest, index = struct.unpack_from(
                "<2i2f2i", data, record
            )
        except struct.error:
            break
        controllers[index] = {
            "bone": bone,
            "type": ctrl_type,
            "start": float(start),
            "end": float(end),
            "rest": rest,
            "index": index,
        }
    return controllers


def _blend_axis_label(blend_type, axis, controllers) -> str:
    """Name a GoldSrc blend axis from its STUDIO_* motion flags."""
    flags = int(blend_type or 0) & 0x7FFF
    suffixes = [name for bit, name in STUDIO_MOTION_TYPES if flags & bit]
    suffix = "/".join(suffixes)

    label = suffix or f"Blend {axis + 1}"
    if flags:
        for controller in (controllers or {}).values():
            if (int(controller.get("type", 0)) & 0x7FFF) != flags:
                continue
            index = int(controller.get("index", -1))
            if 0 <= index <= 3:
                label = f"Controller {index + 1}"
            elif index == 4:
                label = "Mouth"
            break

    if suffix and label != suffix:
        return f"{label} ({suffix})"
    return label


def _blend_groupsize(desc) -> tuple:
    """Infer the blend grid from a GoldSrc sequence description.

    Flagged for verification: the 2x2 inference below applies to any
    even blend count >= 4 with both blend types set, so a 6-blend
    sequence would place blends 5-6 at y=2 outside a 2x2 grid.
    Constraining this to count == 4 needs a confirming sample first.
    """
    count = max(1, int(desc.get("numblends", 1) or 1))
    blend_type = desc.get("blend_type") or (0, 0)
    if count >= 4 and blend_type[0] and blend_type[1] and count % 2 == 0:
        return (2, 2)
    return (count, 1)


def _gold_movements(desc) -> list:
    """Turn a GoldSrc sequence's linearmovement into renderer movement blocks."""
    raw = desc.get("linearmovement") or (0.0, 0.0, 0.0)
    try:
        position = tuple(float(value) for value in raw)
    except (TypeError, ValueError):
        return []
    if len(position) != 3 or not all(math.isfinite(value) for value in position):
        return []
    if not any(abs(value) > 1e-6 for value in position):
        return []
    return [{
        "endframe": max(0, int(desc.get("numframes", 1)) - 1),
        "position": position,
        "angle": 0.0,
    }]


def _find_texture_mdl(mdl_path: str):
    root, ext = os.path.splitext(mdl_path)
    candidate = root + "T" + ext
    if os.path.isfile(candidate):
        return candidate

    # Companion texture models (e.g. Half-Life HD *_t.mdl packs) often
    # differ in case. Fall back to a case-insensitive directory scan.
    directory = os.path.dirname(mdl_path) or "."
    wanted = os.path.basename(candidate).lower()
    try:
        for entry in os.listdir(directory):
            if entry.lower() == wanted:
                found = os.path.join(directory, entry)
                if os.path.isfile(found):
                    return found
    except OSError:
        pass

    return None


def _is_alpha_mdl(data: bytes, version: int) -> bool:
    # Half-Life 1 alpha MDLs (version 6) use a shorter studiohdr: the
    # bone table always starts at 188 and the file length is stored at
    # offset 72. Retail GoldSrc (version 10) stores numbones at 140.
    if not 0 < version < 10:
        return False
    if len(data) < 132:
        return False
    try:
        (length, numbones, boneindex) = struct.unpack_from("<3i", data, 72)
    except struct.error:
        return False
    if not 0 < numbones <= 512:
        return False
    if boneindex != 188:
        return False
    if length <= 0 or abs(len(data) - length) > 1024:
        return False
    return True


def _alpha_seq_descs(data: bytes, numseq: int, seqindex: int) -> list:
    # Sequence entries are 104 bytes. Reverse engineered from the HL1
    # alpha samples (barney, polyrobo, prdroid):
    #   +32 fps (float), +36 flags,
    #   +40 numevents, +44 eventindex,
    #   +48 numframes, +52 ?, +56 numpivots, +60 pivotindex,
    #   +64 motiontype, +68 ?, +72 ?,
    #   +76/+80/+84 linearmovement[3] (float, +76 is distance for walks),
    #   +88 numblends, +92 animindex (true bone-track base),
    #   +96 ?, +100 ?
    # The old code read animindex from +44 (eventindex). That works when
    # a sequence has no events/pivots (A==B==C) but misaligns by 4 bytes
    # (barney shootgun: 1 event) or 96 bytes (polyrobo walk: 4 events +
    # 4 pivots; dance: 24 events) when they are present, decoding event
    # bytes as bone headers and freezing the clip at the bind pose.
    # Always use +92, falling back to +60/+44 only if +92 is insane.
    descs = []
    if numseq < 1 or seqindex <= 0:
        return descs
    for s in range(min(numseq, 1024)):
        entry = seqindex + s * 104
        if entry + 104 > len(data):
            break
        raw_name = data[entry:entry + 32].split(b"\x00")[0]
        try:
            fps = struct.unpack_from("<f", data, entry + 32)[0]
            (flags, numevents, eventindex, numframes, _u52,
             numpivots, pivotindex, motiontype, _u68, _u72) = struct.unpack_from(
                "<10i", data, entry + 36
            )
            linmove = struct.unpack_from("<3f", data, entry + 76)
            numblends, animindex_c, _u96, _u100 = struct.unpack_from(
                "<4i", data, entry + 88
            )
            animindex_a = eventindex
            animindex_b = pivotindex
        except struct.error:
            break
        name = _read_name(raw_name) or f"seq_{s}"
        if not 0 < numframes <= 4096:
            continue
        animindex = animindex_c
        if not 0 < animindex < len(data):
            animindex = animindex_b
        if not 0 < animindex < len(data):
            animindex = animindex_a
        if not 0 < animindex < len(data):
            continue
        descs.append({
            "name": name,
            "fps": fps if fps > 0.0 else 15.0,
            "flags": flags,
            "numframes": numframes,
            "animindex": animindex,
            "eventindex": eventindex,
            "numevents": numevents,
            "pivotindex": pivotindex,
            "numpivots": numpivots,
            "motiontype": motiontype,
            "linearmovement": linmove,
            "numblends": numblends,
        })
    return descs


def _alpha_track_quad_ok(data: bytes, quad_at: int, numframes: int) -> bool:
    # Structural check only: counts in range, offsets inside the file,
    # first record frame sane. Deliberately NOT bind-anchored: walk and
    # shootgun frame0 legitimately differ from the seq0 bind pose (root
    # motion / recoil), so requiring an exact bind match rejects the true
    # base (polyrobo walk C, barney shootgun C) and freezes the clip.
    try:
        pos_count, pos_offset, rot_count, rot_offset = struct.unpack_from(
            "<4i", data, quad_at
        )
    except struct.error:
        return False
    if pos_count < 0 or rot_count < 0:
        return False
    if pos_count == 0 and rot_count == 0:
        return False
    if pos_count > 4096 or rot_count > 4096:
        return False
    if pos_count > 0:
        if not 0 < pos_offset < len(data):
            return False
        if pos_offset + 16 > len(data):
            return False
        try:
            frame, x, y, z = struct.unpack_from("<i3f", data, pos_offset)
        except struct.error:
            return False
        if not 0 <= frame < numframes + 16:
            return False
        if not all(math.isfinite(v) for v in (x, y, z)):
            return False
        if any(abs(v) > 100000.0 for v in (x, y, z)):
            return False
    if rot_count > 0:
        if not 0 < rot_offset < len(data):
            return False
        if rot_offset + 8 > len(data):
            return False
        try:
            frame, rx, ry, rz = struct.unpack_from("<4h", data, rot_offset)
        except struct.error:
            return False
        if not 0 <= frame < numframes + 16:
            return False
        if any(abs(v) > 72000 for v in (rx, ry, rz)):
            return False
    return True


def _alpha_track_block(data: bytes, animindex: int, numbones: int,
                       numframes: int):
    # Returns per-bone ((frame, pos) list, (frame, rot-radians) list).
    # animindex is the +92 track base (event/pivot blocks live at +44 /
    # +60 and must not be decoded as bone headers). Frame numbers are
    # kept: sparse tracks (e.g. polyrobo walk rot: 19 keys over 85
    # frames) hold by frame, not by record index.
    tracks = [([], []) for _ in range(numbones)]
    base = animindex
    if base <= 0 or base >= len(data):
        return tracks
    # Safety net: if the base looks structurally wrong (truncated file),
    # try nearby 16-byte alignments instead of freezing at the origin.
    if not _alpha_track_quad_ok(data, base, numframes):
        for shift in (16, 32, 48, 64, 80, 96, 4, -4):
            cand = animindex + shift
            if 0 < cand < len(data) and _alpha_track_quad_ok(
                    data, cand, numframes):
                base = cand
                break
    if base <= 0 or base >= len(data):
        return tracks
    for i in range(numbones):
        try:
            pos_count, pos_offset, rot_count, rot_offset = struct.unpack_from(
                "<4i", data, base + i * 16
            )
        except struct.error:
            break
        pos_recs = []
        if 0 < pos_count <= 4096 and 0 < pos_offset < len(data):
            available = (len(data) - pos_offset) // 16
            for r in range(min(pos_count, available)):
                try:
                    frame, x, y, z = struct.unpack_from(
                        "<i3f", data, pos_offset + r * 16
                    )
                except struct.error:
                    break
                if all(math.isfinite(v) for v in (x, y, z)):
                    if abs(x) > 100000.0 or abs(y) > 100000.0 or abs(z) > 100000.0:
                        continue
                    pos_recs.append((int(frame), (x, y, z)))
        rot_recs = []
        if 0 < rot_count <= 4096 and 0 < rot_offset < len(data):
            available = (len(data) - rot_offset) // 8
            for r in range(min(rot_count, available)):
                try:
                    frame, rx, ry, rz = struct.unpack_from(
                        "<4h", data, rot_offset + r * 8
                    )
                except struct.error:
                    break
                degs = (rx / 100.0, ry / 100.0, rz / 100.0)
                if all(abs(v) <= 720.0 for v in degs):
                    rot_recs.append(
                        (int(frame),
                         tuple(v * math.pi / 180.0 for v in degs))
                    )
        tracks[i] = (pos_recs, rot_recs)
    return tracks


def _sample_alpha_track(recs, frame, fallback):
    # recs: list of (rec_frame, value) sorted by rec_frame. Hold the
    # last key <= frame. Before the first key hold the first value.
    # past the last key hold the last value. Sparse rot tracks (19 keys
    # over 85 frames) therefore spread correctly instead of playing in
    # the first N frames and freezing.
    if not recs:
        return fallback
    best = recs[0][1]
    for rec_frame, value in recs:
        if rec_frame <= frame:
            best = value
        else:
            break
    return best


def _alpha_animation(data: bytes, numbones: int, numseq: int, seqindex: int):
    # Returns (bind_pose, clips) where clips are (name, SmdModel)
    # pairs following the renderer.set_animation_clips convention.
    # Missing tracks hold the seq0 bind pose (never the origin), so
    # one bad track never breaks the whole model.
    identity = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    bind_pose: dict = {}
    clips = []
    descs = _alpha_seq_descs(data, numseq, seqindex)
    if descs:
        first_tracks = _alpha_track_block(
            data, descs[0]["animindex"], numbones, descs[0]["numframes"],
        )
        for i in range(numbones):
            pos_recs, rot_recs = first_tracks[i]
            bind_pose[i] = (
                pos_recs[0][1] if pos_recs else identity[0],
                rot_recs[0][1] if rot_recs else identity[1],
            )
    for desc in descs:
        tracks = _alpha_track_block(
            data, desc["animindex"], numbones, desc["numframes"]
        )
        frames = []
        for f in range(desc["numframes"]):
            transforms = {}
            for i in range(numbones):
                pos_recs, rot_recs = tracks[i]
                fallback = bind_pose.get(i, identity)
                pos = _sample_alpha_track(pos_recs, f, fallback[0])
                rot = _sample_alpha_track(rot_recs, f, fallback[1])
                transforms[i] = (pos, rot)
            frames.append(SmdFrame(time=f, transforms=transforms))
        if not frames:
            continue
        clip = SmdModel(version=6)
        clip.frames = frames
        clip.metadata.update({
            "frame_rate": desc["fps"],
            "duration": desc["numframes"] / desc["fps"],
            "name": desc["name"],
            "looping": bool(desc["flags"] & 0x1),
        })
        movements = _gold_movements(desc)
        if movements:
            clip.metadata["movements"] = movements
        clips.append((desc["name"], clip))
    return bind_pose, clips


def _parse_v4_alpha_mdl(data: bytes) -> SmdModel:
    """Decode the parts of the HL1 alpha v4 layout that are understood.

    The nine v4 samples in the alpha folder share a reliable bone table and
    sequence table. Geometry, textures and animation tracks use an
    undocumented layout, so the returned model carries the skeleton and
    bind-pose clips with the real names and frame counts, and reports the
    limitation instead of failing to open.
    """
    raw_bones = struct.unpack_from("<i", data, 12)[0] - 2
    numseq = struct.unpack_from("<i", data, 24)[0]
    if not 0 < raw_bones <= 512:
        raise ValueError(f"Alpha v4 MDL bone count out of range: {raw_bones}")
    boneindex = 64
    seqindex = boneindex + raw_bones * 20 + 12
    numseq = max(0, min(numseq, 1024))
    if seqindex + numseq * 40 > len(data):
        raise ValueError("Alpha v4 MDL sequence table out of range")

    bones = []
    bind_transforms = {}
    for i in range(raw_bones):
        offset = boneindex + i * 20
        position = struct.unpack_from("<3f", data, offset)
        # The stored value is a two-biased parent index; 0/1 means root.
        raw_parent = struct.unpack_from("<i", data, offset + 12)[0]
        parent = -1 if raw_parent <= 1 else raw_parent - 2
        if not 0 <= parent < raw_bones:
            parent = -1
        bones.append(SmdBone(
            bone_id=i, name=f"bone_{i}", parent_id=parent
        ))
        bind_transforms[i] = (position, (0.0, 0.0, 0.0))

    clips = []
    for i in range(numseq):
        offset = seqindex + i * 40
        name = _read_name(data[offset:offset + 32]) or f"seq_{i}"
        numframes, flags = struct.unpack_from("<2i", data, offset + 32)
        if not 0 < numframes <= 4096:
            continue
        frames = [
            SmdFrame(time=frame, transforms=dict(bind_transforms))
            for frame in range(numframes)
        ]
        clip = SmdModel(version=4, bones=list(bones), frames=frames)
        clip.metadata.update({
            "frame_rate": 30.0,
            "duration": numframes / 30.0,
            "name": name,
            "looping": bool(flags & 0x1),
            "v4_partial": True,
        })
        clips.append((name, clip))

    model = SmdModel(version=4, bones=bones)
    if clips:
        model.frames = clips[0][1].frames
        model.frame_names = {0: clips[0][0]}
        model.metadata["animation_clips"] = clips
        model.has_animation = any(len(clip.frames) > 1 for _name, clip in clips)
    else:
        model.frames = [SmdFrame(time=0, transforms=dict(bind_transforms))]

    model.metadata["alpha_mdl"] = True
    model.metadata["v4_partial"] = True
    model.metadata["animation_error"] = (
        "Alpha v4 MDL: skeleton and sequence names decoded. "
        "Geometry, textures and animation tracks are not supported."
    )
    return model


def _parse_alpha_mdl(data: bytes) -> SmdModel:
    # Header map reverse engineered from the HL1 alpha samples
    # (barney, polyrobo, prdroid, all version 6):
    # 72:length 76:numbones 80:boneindex 84:numseqgroups 88:seqgroupindex
    # 92:numseq 96:seqindex 100:numtextures 104:textureindex
    # 108:texturedataindex 112:numskinref 116:numskinfamilies
    # 120:skinindex 124:numbodyparts 128:bodypartindex
    # Bone entries are 60 bytes (name[32] + parent + padding). Only the
    # hierarchy is stored there; bind positions/rotations come from the
    # first sequence's track block: 2 entries per bone (pos, rot) of
    # (count, offset). Pos records are (frame i32, 3xf32); rot records
    # are 4xi16 (frame, euler x/y/z in centidegrees). Sequence entries
    # are 104 bytes: name[32], fps, flags, numevents, eventindex,
    # numframes, ?, numpivots, pivotindex, motiontype, ?, ?,
    # linearmovement[3], numblends, animindex (+92, the true track base),
    # ?, ?. Event/pivot blocks at +44/+60 must not be decoded as bones.
    try:
        (
            _length, numbones, boneindex,
            _numseqgroups, _seqgroupindex,
            numseq, seqindex,
            numtextures, textureindex,
            _texturedataindex,
            numskinref, numskinfamilies, skinindex,
            numbodyparts, bodypartindex,
        ) = struct.unpack_from("<15i", data, 72)
    except struct.error as error:
        raise ValueError(f"Alpha MDL header too small: {error}")

    if not 0 < numbones <= 512:
        raise ValueError(f"Alpha MDL bone count out of range: {numbones}")
    if not 0 <= boneindex < len(data):
        raise ValueError("Alpha MDL bone table out of range")
    if not 0 < numtextures <= 512:
        raise ValueError(f"Alpha MDL texture count out of range: {numtextures}")
    if not 0 <= textureindex < len(data):
        raise ValueError("Alpha MDL texture table out of range")
    if not 0 < numbodyparts <= 32:
        raise ValueError(f"Alpha MDL bodypart count out of range: {numbodyparts}")
    if not 0 <= bodypartindex < len(data):
        raise ValueError("Alpha MDL bodypart table out of range")
    numseq = max(0, min(numseq, 1024))

    texture_entries = _load_textures(data, numtextures, textureindex)

    bind_transforms, alpha_clips = _alpha_animation(
        data, numbones, numseq, seqindex,
    )

    bones = []

    for i in range(numbones):
        b_offset = boneindex + i * 60
        if b_offset + 60 > len(data):
            break
        raw_name, parent = struct.unpack_from("<32si", data, b_offset)
        name = _read_name(raw_name) or f"bone_{i}"
        bones.append(SmdBone(bone_id=i, name=name, parent_id=parent))
        bind_transforms.setdefault(i, ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))

    if not bones:
        raise ValueError("Alpha MDL has no bones")

    world_matrices = _bone_world_matrices(bones, bind_transforms)

    skin_table = _read_skin_table(data, numskinref, numskinfamilies, skinindex)

    model = SmdModel(version=6, bones=bones)
    if alpha_clips:
        for _clip_name, clip in alpha_clips:
            clip.bones = bones
        model.frames = alpha_clips[0][1].frames
        model.frame_names = {0: alpha_clips[0][0]}
        model.metadata["animation_clips"] = alpha_clips
        if any(len(clip.frames) > 1 for _name, clip in alpha_clips):
            model.has_animation = True
    else:
        model.frames = [SmdFrame(time=0, transforms=dict(bind_transforms))]

    vertices = []
    triangles = []
    bodygroups = []
    embedded_textures = {}
    texture_flags = {}

    for bp_i in range(numbodyparts):
        bp_offset = bodypartindex + bp_i * 76
        if bp_offset + 76 > len(data):
            break
        raw_bp_name, nummodels, _base, modelindex = struct.unpack_from(
            "<64s3i", data, bp_offset
        )
        bp_name = _read_name(raw_bp_name) or f"bodypart_{bp_i}"
        nummodels = max(0, min(nummodels, 128))
        options = []

        for m_i in range(nummodels):
            vertex_start = len(vertices)
            triangle_start = len(triangles)
            m_offset = modelindex + m_i * 112
            option_name = (
                _read_name(data[m_offset:m_offset + 64])
                if 0 <= m_offset < len(data) else ""
            ) or f"option_{m_i}"

            def add_option():
                options.append({
                    "name": option_name,
                    "vertex_start": vertex_start,
                    "vertex_end": len(vertices),
                    "triangle_start": triangle_start,
                    "triangle_end": len(triangles),
                })

            if m_offset + 112 > len(data):
                add_option()
                break
            fields = struct.unpack_from("<12i", data, m_offset + 64)
            nummesh = max(0, min(fields[3], 1024))
            meshindex = fields[4]
            numverts = max(0, min(fields[5], 100000))
            vertinfoindex = fields[6]
            numnorms = max(0, min(fields[7], 100000))
            norminfoindex = fields[8]
            frameindex = fields[10]

            if nummesh <= 0 or numverts <= 0:
                add_option()
                continue
            if not 0 <= meshindex < len(data):
                add_option()
                continue
            if not 0 <= vertinfoindex < len(data):
                add_option()
                continue
            if not 0 <= norminfoindex < len(data):
                add_option()
                continue
            if vertinfoindex + numverts > len(data):
                add_option()
                continue
            if norminfoindex + numnorms > len(data):
                add_option()
                continue

            # Per-sequence frame headers (28 bytes each) hold the actual
            # vertex/normal pools. Every frame reuses the same pools for
            # these static alpha models, so the first valid one wins.
            vertindex = None
            normindex = None
            if numseq > 0 and 0 <= frameindex < len(data):
                for f_i in range(min(numseq, 64)):
                    f_offset = frameindex + f_i * 28
                    if f_offset + 28 > len(data):
                        break
                    f_fields = struct.unpack_from("<7i", data, f_offset)
                    f_numverts, f_vertindex = f_fields[3], f_fields[4]
                    f_numnorms, f_normindex = f_fields[5], f_fields[6]
                    if (
                        f_numverts == numverts
                        and f_numnorms == numnorms
                        and 0 <= f_vertindex < len(data)
                        and 0 <= f_normindex < len(data)
                        and f_vertindex + numverts * 12 <= len(data)
                        and f_normindex + numnorms * 12 <= len(data)
                    ):
                        vertindex = f_vertindex
                        normindex = f_normindex
                        break

            if vertindex is None or normindex is None:
                add_option()
                continue

            vert_bones = data[vertinfoindex : vertinfoindex + numverts]
            norm_bones = data[norminfoindex : norminfoindex + numnorms]

            positions = np.frombuffer(
                data, np.float32, numverts * 3, vertindex
            ).reshape(numverts, 3)
            normals = np.frombuffer(
                data, np.float32, numnorms * 3, normindex
            ).reshape(numnorms, 3)

            model_positions = [
                transform_point(
                    world_matrices[vb] if vb < len(world_matrices) else identity_matrix(),
                    positions[vi],
                )
                for vi, vb in enumerate(vert_bones)
            ]
            model_normals = [
                transform_vector(
                    world_matrices[nb] if nb < len(world_matrices) else identity_matrix(),
                    normals[ni],
                )
                for ni, nb in enumerate(norm_bones)
            ]

            for mesh_i in range(nummesh):
                mesh_offset = meshindex + mesh_i * 20
                if mesh_offset + 20 > len(data):
                    break
                numtris, triindex, skinref = struct.unpack_from(
                    "<3i", data, mesh_offset
                )
                numtris = max(0, min(numtris, 200000))
                if numtris <= 0 or not 0 <= triindex < len(data):
                    continue
                if triindex + numtris * 24 > len(data):
                    continue

                texture_id = skinref
                if skin_table and 0 <= skinref < len(skin_table):
                    texture_id = skin_table[skinref]
                if not 0 <= texture_id < len(texture_entries):
                    continue

                tex_name, tex_flags, tex_w, tex_h, tex_pix = texture_entries[
                    texture_id
                ]

                _decode_embedded_texture(
                    data, tex_name, tex_flags, tex_w, tex_h, tex_pix,
                    embedded_textures, texture_flags,
                )

                for t_i in range(numtris):
                    t_offset = triindex + t_i * 24
                    smd_indices = []
                    valid = True
                    # One tri is 3 corners x (vert H, norm H, s H, t H).
                    for c in range(3):
                        base = t_offset + c * 8
                        vert_i, norm_i, s, t = struct.unpack_from("<4H", data, base)
                        smd_idx = _append_corner(
                            vertices, vert_bones, model_positions, model_normals,
                            vert_i, norm_i, s, t, tex_w, tex_h, numverts, numnorms,
                        )
                        if smd_idx is None:
                            valid = False
                            break
                        smd_indices.append(smd_idx)

                    if valid and len(smd_indices) == 3:
                        triangles.append(
                            SmdTriangle(
                                material=tex_name,
                                indices=tuple(smd_indices),
                            )
                        )

            add_option()

        bodygroups.append({"name": bp_name, "options": options})

    # The engine draws one option per bodypart. Compose the default (first
    # variant with geometry) so stacked alpha submodels no longer overlap.
    selections = []
    model_vertices = []
    model_triangles = []
    materials = set()

    for group in bodygroups:
        group_options = group["options"]
        if not group_options:
            selections.append(0)
            continue

        choice = 0
        for candidate_index, candidate in enumerate(group_options):
            if candidate["triangle_end"] > candidate["triangle_start"]:
                choice = candidate_index
                break
        selections.append(choice)

        option = group_options[choice]
        base = len(model_vertices)
        model_vertices.extend(
            vertices[option["vertex_start"]:option["vertex_end"]]
        )
        for triangle in triangles[option["triangle_start"]:option["triangle_end"]]:
            i0, i1, i2 = triangle.indices
            offset = base - option["vertex_start"]
            model_triangles.append(
                SmdTriangle(
                    material=triangle.material,
                    indices=(i0 + offset, i1 + offset, i2 + offset),
                )
            )
            materials.add(triangle.material)

    model.vertices = model_vertices
    model.triangles = model_triangles
    model.materials = materials
    model.metadata["bodygroups"] = [
        {
            "name": group["name"],
            "options": [option["name"] for option in group["options"]],
        }
        for group in bodygroups
    ]
    model.metadata["bodygroup_geometry"] = bodygroups
    model.metadata["bodygroup_selection"] = selections
    model.metadata["bodygroup_pool"] = {
        "vertices": vertices,
        "triangles": triangles,
    }
    model.uv_pre_flipped = False
    model.embedded_textures = embedded_textures
    model.metadata["texture_flags"] = texture_flags
    model.metadata["alpha_mdl"] = True

    if model_triangles:
        model.has_geometry = True
        min_bound = [math.inf] * 3
        max_bound = [-math.inf] * 3
        for vertex in model_vertices:
            for axis in range(3):
                min_bound[axis] = min(min_bound[axis], vertex.position[axis])
                max_bound[axis] = max(max_bound[axis], vertex.position[axis])
        model.min_bound = tuple(min_bound)
        model.max_bound = tuple(max_bound)

    return model


def _decode_animvalue_channel(data: bytes, pos: int, numframes: int):
    # GoldSrc mstudioanimvalue_t RLE chain covering numframes.
    # Each span is two bytes (valid, total) followed by valid signed shorts.
    # Return None when a non-zero channel pointer does not contain a complete,
    # structurally valid chain so callers can hold the bone's bind value.
    if numframes <= 0 or pos <= 0 or pos + 2 > len(data):
        return None

    out = []
    used = 0
    while len(out) < numframes:
        if pos + used + 2 > len(data):
            return None
        valid, total = data[pos + used:pos + used + 2]
        used += 2
        if total == 0 or valid > total:
            return None
        span_bytes = valid * 2
        if pos + used + span_bytes > len(data):
            return None
        if valid:
            values = struct.unpack_from(f"<{valid}h", data, pos + used)
            used += span_bytes
        else:
            values = ()
        for frame_in_span in range(total):
            if frame_in_span < valid:
                out.append(values[frame_in_span])
            elif values:
                out.append(values[-1])
            else:
                return None
            if len(out) >= numframes:
                break

    return out[:numframes]


def _retail_seq_descs(data: bytes, numseq: int, seqindex: int):
    # Retail v10 mstudioseqdesc_t is 176 bytes. Sequence descriptor
    # pointers are absolute offsets in the base IDST file.
    descs = []
    if numseq < 1 or seqindex <= 0:
        return descs
    for sequence_index in range(max(0, min(numseq, 1024))):
        entry = seqindex + sequence_index * RETAIL_SEQUENCE_SIZE
        if entry + RETAIL_SEQUENCE_SIZE > len(data):
            break
        try:
            raw_label = data[entry:entry + 32]
            (fps,) = struct.unpack_from("<f", data, entry + 32)
            (flags,) = struct.unpack_from("<i", data, entry + 36)
            (numframes,) = struct.unpack_from("<i", data, entry + 56)
            linearmovement = struct.unpack_from("<3f", data, entry + 76)
            (numblends,) = struct.unpack_from("<i", data, entry + 120)
            (animindex,) = struct.unpack_from("<i", data, entry + 124)
            blend_type = struct.unpack_from("<2i", data, entry + 128)
            blend_start = struct.unpack_from("<2f", data, entry + 136)
            blend_end = struct.unpack_from("<2f", data, entry + 144)
            (blendparent,) = struct.unpack_from("<i", data, entry + 152)
            (seqgroup,) = struct.unpack_from("<i", data, entry + 156)
        except struct.error:
            break

        name = _read_name(raw_label) or f"seq_{sequence_index}"
        if not 0 < numframes <= 4096:
            continue
        descs.append({
            "name": name,
            "fps": fps if fps > 0.0 else 30.0,
            "flags": flags,
            "numframes": numframes,
            "linearmovement": linearmovement,
            "numblends": max(1, numblends),
            "animindex": animindex,
            "blend_type": blend_type,
            "blend_start": blend_start,
            "blend_end": blend_end,
            "blendparent": blendparent,
            "seqgroup": seqgroup,
        })
    return descs


def _retail_seq_groups(data: bytes, numseqgroups: int, seqgroupindex: int):
    # mstudioseqgroup_t is 104 bytes. The name field points at an IDSQ
    # companion. The two trailing integers are legacy cache fields.
    groups = {}
    if numseqgroups < 1 or seqgroupindex <= 0:
        return groups
    for group_index in range(max(0, min(numseqgroups, 1024))):
        entry = seqgroupindex + group_index * RETAIL_SEQUENCE_GROUP_SIZE
        if entry + RETAIL_SEQUENCE_GROUP_SIZE > len(data):
            break
        groups[group_index] = {
            "label": _read_name(data[entry:entry + 32]),
            "name": _read_name(data[entry + 32:entry + 96]),
        }
    return groups


def _find_case_insensitive_relative(base_dir, parts):
    current = os.path.realpath(base_dir)
    for index, part in enumerate(parts):
        candidate = os.path.join(current, part)
        if os.path.exists(candidate):
            current = os.path.realpath(candidate)
        else:
            try:
                names = os.listdir(current)
            except OSError:
                return None
            matches = [name for name in names if name.casefold() == part.casefold()]
            if len(matches) != 1:
                return None
            current = os.path.realpath(os.path.join(current, matches[0]))

        if index < len(parts) - 1 and not os.path.isdir(current):
            return None
    return current if os.path.isfile(current) else None


def _resolve_retail_group_path(mdl_path: str, group_name: str, group_index: int):
    base_dir = os.path.dirname(os.path.abspath(mdl_path)) or "."
    root, ext = os.path.splitext(os.path.abspath(mdl_path))
    conventional = f"{os.path.basename(root)}{group_index:02d}{ext or '.mdl'}"

    raw_name = (group_name or "").strip().replace("\\", "/")
    drive, _ = ntpath.splitdrive(raw_name)
    if drive or raw_name.startswith("/"):
        return None, "unsafe absolute path"

    parts = [part for part in raw_name.split("/") if part not in ("", ".")]
    if parts and parts[0].casefold() == "models":
        parts = parts[1:]
    base_name = os.path.basename(os.path.realpath(base_dir))
    if len(parts) > 1 and parts[0].casefold() == base_name.casefold():
        parts = parts[1:]
    if not parts:
        parts = [conventional]
    elif any(part == ".." for part in parts):
        return None, "unsafe parent path"

    candidate = _find_case_insensitive_relative(base_dir, parts)
    if candidate is None:
        return None, "not found"
    try:
        real_base = os.path.normcase(os.path.realpath(base_dir))
        real_candidate = os.path.normcase(os.path.realpath(candidate))
        if os.path.commonpath((real_base, real_candidate)) != real_base:
            return None, "outside the model directory"
    except ValueError:
        return None, "outside the model directory"
    return os.path.realpath(candidate), ""


def _load_retail_seq_group(mdl_path, group_index, group_table, cache):
    if group_index in cache:
        return cache[group_index]

    group = group_table.get(group_index, {})
    group_name = group.get("name", "")
    path, path_error = _resolve_retail_group_path(
        mdl_path, group_name, group_index
    )
    if path is None:
        shown_name = group_name or f"group {group_index}"
        result = (
            None,
            None,
            f"sequence group {group_index} companion {path_error}: {shown_name}",
        )
        cache[group_index] = result
        return result

    try:
        with open(path, "rb") as handle:
            raw = handle.read()
    except OSError as error:
        result = (None, path, f"could not read {path}: {error}")
        cache[group_index] = result
        return result

    if len(raw) < RETAIL_SEQUENCE_HEADER_SIZE:
        result = (None, path, f"sequence group {group_index} header is truncated: {path}")
        cache[group_index] = result
        return result

    magic, version = struct.unpack_from("<4si", raw, 0)
    (declared_length,) = struct.unpack_from("<i", raw, 72)
    if magic != b"IDSQ":
        result = (None, path, f"sequence group {group_index} is not IDSQ: {path}")
    elif version != 10:
        result = (
            None,
            path,
            f"sequence group {group_index} has unsupported version {version}: {path}",
        )
    elif not RETAIL_SEQUENCE_HEADER_SIZE <= declared_length <= len(raw):
        result = (
            None,
            path,
            f"sequence group {group_index} has invalid length {declared_length}: {path}",
        )
    else:
        result = (raw[:declared_length], path, "")

    cache[group_index] = result
    return result


def _retail_clip_metadata(desc, blend_index, source_file, fallback,
                          fallback_reason="", malformed_channels=0):
    blend_count = 1 if fallback else desc["numblends"]
    metadata = {
        "frame_rate": desc["fps"],
        "duration": desc["numframes"] / desc["fps"] if desc["fps"] > 0 else 0.0,
        "name": desc["name"],
        "looping": bool(desc["flags"] & 0x1),
        "blend_index": blend_index,
        "blend_count": blend_count,
        "declared_blend_count": desc["numblends"],
        "sequence_group": desc["seqgroup"],
        "source_file": source_file or "",
        "blend_type": desc["blend_type"],
        "blend_start": desc["blend_start"],
        "blend_end": desc["blend_end"],
        "blend_parent": desc["blendparent"],
        "fallback": bool(fallback),
        "malformed_channels": int(malformed_channels),
    }
    if fallback_reason:
        metadata["fallback_reason"] = fallback_reason
    return metadata


def _retail_fallback_clip(bones, bind_transforms, desc, source_file, reason):
    frames = [
        SmdFrame(time=frame, transforms=dict(bind_transforms))
        for frame in range(desc["numframes"])
    ]
    clip = SmdModel(version=1, bones=list(bones), frames=frames)
    clip.metadata.update(
        _retail_clip_metadata(
            desc, 0, source_file, True, fallback_reason=reason
        )
    )
    return clip


def _retail_blend_clip(data, bones, bind_transforms, bone_scales, desc,
                       blend_index, source_file):
    identity_pos = (0.0, 0.0, 0.0)
    identity_rot = (0.0, 0.0, 0.0)
    anim_base = desc["animindex"]
    per_bone_channels = []
    malformed_channels = 0

    for bone_index in range(len(bones)):
        entry = anim_base + (blend_index * len(bones) + bone_index) * 12
        if entry < 0 or entry + 12 > len(data):
            return None, malformed_channels
        try:
            offsets = struct.unpack_from("<6H", data, entry)
        except struct.error:
            return None, malformed_channels

        bind_pos, bind_rot = bind_transforms.get(
            bone_index, (identity_pos, identity_rot)
        )
        base_values = (
            bind_pos[0], bind_pos[1], bind_pos[2],
            bind_rot[0], bind_rot[1], bind_rot[2],
        )
        scales = bone_scales.get(bone_index, (1.0,) * 6)
        if len(scales) != 6:
            scales = (1.0,) * 6
        channels = []
        for channel, relative_offset in enumerate(offsets):
            if relative_offset == 0:
                channels.append(None)
                continue
            values = _decode_animvalue_channel(
                data, entry + relative_offset, desc["numframes"]
            )
            if values is None:
                malformed_channels += 1
            channels.append(values)
        per_bone_channels.append((base_values, scales, channels))

    frames = []
    for frame_index in range(desc["numframes"]):
        transforms = {}
        for bone_index, (base_values, scales, channels) in enumerate(per_bone_channels):
            values = list(base_values)
            for channel, channel_values in enumerate(channels):
                if channel_values is None:
                    continue
                try:
                    raw_value = channel_values[frame_index]
                    scale = float(scales[channel])
                    values[channel] = base_values[channel] + float(raw_value) * scale
                except (IndexError, TypeError, ValueError, OverflowError):
                    malformed_channels += 1
                    continue

            position = (float(values[0]), float(values[1]), float(values[2]))
            rotation = (float(values[3]), float(values[4]), float(values[5]))
            if all(math.isfinite(value) for value in position + rotation):
                transforms[bone_index] = (position, rotation)
            else:
                transforms[bone_index] = bind_transforms.get(
                    bone_index, (identity_pos, identity_rot)
                )
        frames.append(SmdFrame(time=frame_index, transforms=transforms))

    if not frames:
        return None, malformed_channels
    clip = SmdModel(version=1, bones=list(bones), frames=frames)
    clip.metadata.update(
        _retail_clip_metadata(
            desc,
            blend_index,
            source_file,
            False,
            malformed_channels=malformed_channels,
        )
    )
    return clip, malformed_channels


def _retail_animation_clips(mdl_path, data, bones, bind_transforms, bone_scales,
                            numseq, seqindex, numseqgroups, seqgroupindex,
                            controllers=None):
    # Returns (clips, error). One clip per sequence, following the
    # renderer's (name, SmdModel) convention. Blended sequences carry
    # every decoded blend as a cell in metadata["blend_cells"], the same
    # shape retail Source sequences use for interpolated multi-blend clips.
    clips = []
    errors = []
    malformed_sequences = []

    def add_error(message):
        if message and message not in errors:
            errors.append(message)

    descs = _retail_seq_descs(data, numseq, seqindex)
    if not descs:
        return clips, ""

    group_table = _retail_seq_groups(data, numseqgroups, seqgroupindex)
    group_cache = {}
    model_path = os.path.abspath(mdl_path)

    for desc in descs:
        group_index = desc["seqgroup"]
        if group_index == 0:
            group_data = data
            source_file = model_path
            group_error = ""
        elif group_index not in group_table:
            group_data = None
            source_file = None
            group_error = (
                f"sequence group {group_index} is outside the model group table"
            )
        else:
            group_data, source_file, group_error = _load_retail_seq_group(
                mdl_path, group_index, group_table, group_cache
            )

        if group_error:
            fallback = _retail_fallback_clip(
                bones, bind_transforms, desc, source_file, group_error
            )
            clips.append((desc["name"], fallback))
            add_error(f"{desc['name']}: {group_error}")
            continue

        if not bones:
            reason = "sequence has no bones"
            fallback = _retail_fallback_clip(
                bones, bind_transforms, desc, source_file, reason
            )
            clips.append((desc["name"], fallback))
            add_error(f"{desc['name']}: {reason}")
            continue

        record_size = len(bones) * 12
        record_end = desc["animindex"] + desc["numblends"] * record_size
        if desc["animindex"] <= 0 or record_end > len(group_data):
            reason = "animation record table is missing or truncated"
            fallback = _retail_fallback_clip(
                bones, bind_transforms, desc, source_file, reason
            )
            clips.append((desc["name"], fallback))
            add_error(f"{desc['name']}: {reason}")
            continue

        cells = []
        malformed_channels = 0
        for blend_index in range(desc["numblends"]):
            cell, malformed = _retail_blend_clip(
                group_data,
                bones,
                bind_transforms,
                bone_scales,
                desc,
                blend_index,
                source_file,
            )
            if cell is None:
                cells = []
                add_error(
                    f"{desc['name']}: blend {blend_index + 1} is truncated"
                )
                break
            cells.append(cell)
            malformed_channels += malformed
            if malformed and desc["name"] not in malformed_sequences:
                malformed_sequences.append(desc["name"])

        if not cells:
            fallback = _retail_fallback_clip(
                bones,
                bind_transforms,
                desc,
                source_file,
                "animation record table is invalid",
            )
            clips.append((desc["name"], fallback))
            continue

        groupsize = _blend_groupsize(desc)
        movements = _gold_movements(desc)
        blend_cells = []
        for blend_index, cell in enumerate(cells):
            if movements:
                cell.metadata["movements"] = movements
            blend_cells.append({
                "model": cell,
                "x": blend_index % groupsize[0],
                "y": blend_index // groupsize[0],
                "index": blend_index,
            })

        primary = cells[0]
        primary.metadata.update(
            _retail_clip_metadata(
                desc, 0, source_file, False,
                malformed_channels=malformed_channels,
            )
        )
        # The primary model stands for the whole sequence, not one cell.
        # Individual cell models keep their own blend_index metadata.
        primary.metadata["blend_count"] = 1
        primary.metadata["groupsize"] = groupsize
        primary.metadata["blend_cells"] = blend_cells
        primary.metadata["sequence_blends"] = blend_cells
        if groupsize[0] > 1 or groupsize[1] > 1:
            names = []
            starts = []
            ends = []
            for axis, size in enumerate(groupsize):
                if size <= 1:
                    continue
                names.append(
                    _blend_axis_label(desc["blend_type"][axis], axis, controllers)
                )
                starts.append(desc["blend_start"][axis])
                ends.append(desc["blend_end"][axis])
            primary.metadata["pose_param_names"] = tuple(names)
            primary.metadata["paramstart"] = tuple(starts)
            primary.metadata["paramend"] = tuple(ends)
        clips.append((desc["name"], primary))

    if malformed_sequences:
        add_error(
            f"{len(malformed_sequences)} sequence(s) contain malformed channels. "
            "Affected channels use the bind pose"
        )

    return clips, ". ".join(errors)


def _load_textures(texture_data: bytes, numtextures: int, textureindex: int):
    entries = []

    for i in range(numtextures):
        offset = textureindex + i * 80
        if offset < 0 or offset + 80 > len(texture_data):
            raise ValueError("GoldSrc texture table overruns the file")
        raw_name, flags, width, height, pix = struct.unpack_from(
            "<64s4i", texture_data, offset
        )
        name = _read_name(raw_name) or f"texture_{i}"
        entries.append((name, flags, width, height, pix))

    return entries


def _decode_texture(texture_data: bytes, width, height, pix, masked):
    if width <= 0 or height <= 0 or pix < 0:
        raise ValueError("GoldSrc texture has bad dimensions")
    count = width * height
    if pix + count + 768 > len(texture_data):
        raise ValueError("GoldSrc texture data overruns the file")

    indices = np.frombuffer(texture_data, np.uint8, count, pix).reshape(height, width)
    palette = np.frombuffer(texture_data, np.uint8, 768, pix + count).reshape(256, 3)

    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[:, :, :3] = palette[indices]
    rgba[:, :, 3] = 255

    if masked:
        rgba[indices == TRANSPARENT_INDEX, 3] = 0

    return rgba


def _bone_world_matrices(bones, bind_transforms):
    """World matrices for a GoldSrc bind pose, with cycle protection.

    Parent cycles in corrupt data fall back to identity for the
    cycle instead of recursing forever.
    """
    world_matrices = {}
    visiting = set()

    def compute(bone_id):
        if bone_id in world_matrices:
            return world_matrices[bone_id]
        if bone_id in visiting:
            return identity_matrix()
        visiting.add(bone_id)
        parent_id = bones[bone_id].parent_id
        if 0 <= parent_id < len(bones) and parent_id != bone_id:
            parent_matrix = compute(parent_id)
        else:
            parent_matrix = identity_matrix()
        matrix = multiply_matrices(
            parent_matrix, local_transform_matrix(bind_transforms[bone_id])
        )
        world_matrices[bone_id] = matrix
        visiting.discard(bone_id)
        return matrix

    for i in range(len(bones)):
        compute(i)
    return world_matrices


def _read_skin_table(data, numskinref, numskinfamilies, skinindex):
    """Family-0 skin replacement table, capped and bounds-checked."""
    total = max(0, min(int(numskinref), 4096)) * max(0, min(int(numskinfamilies), 4096))
    if total <= 0 or total > 4096:
        return []
    if not (0 < skinindex and skinindex + total * 2 <= len(data)):
        return []
    return list(struct.unpack_from(f"<{total}h", data, skinindex)[:numskinref])


def _decode_embedded_texture(texture_data, tex_name, tex_flags, tex_w, tex_h, tex_pix,
                               embedded_textures, texture_flags):
    """Decode one embedded texture into the shared caches, once per name.

    Failures are swallowed on purpose: a corrupt embedded texture
    must not abort the whole model load.
    """
    if tex_name in embedded_textures or tex_w <= 0 or tex_h <= 0:
        return
    try:
        embedded_textures[tex_name] = _decode_texture(
            texture_data,
            tex_w,
            tex_h,
            tex_pix,
            bool(tex_flags & STUDIO_NF_MASKED),
        )
        texture_flags[tex_name] = tex_flags
    except (ValueError, struct.error):
        pass


def _append_corner(vertices, vert_bones, model_positions, model_normals,
                   vert_i, norm_i, s, t, tex_w, tex_h, numverts, numnorms):
    """Append one GoldSrc corner as an SmdVertex; return its index or None."""
    if vert_i >= numverts or norm_i >= numnorms:
        return None
    bone_id = vert_bones[vert_i]
    position = (
        float(model_positions[vert_i][0]),
        float(model_positions[vert_i][1]),
        float(model_positions[vert_i][2]),
    )
    normal = (
        float(model_normals[norm_i][0]),
        float(model_normals[norm_i][1]),
        float(model_normals[norm_i][2]),
    )
    uv = (
        s / tex_w if tex_w else 0.0,
        t / tex_h if tex_h else 0.0,
    )
    smd_idx = len(vertices)
    vertices.append(
        SmdVertex(
            parent_bone=bone_id,
            position=position,
            normal=normal,
            uv=uv,
            links=[(bone_id, 1.0)],
        )
    )
    return smd_idx


def parse_hlmdl(mdl_path: str) -> SmdModel:
    with open(mdl_path, "rb") as handle:
        data = handle.read()

    if len(data) < 244:
        raise ValueError("GoldSrc MDL header too small")

    magic, version = struct.unpack_from("<4si", data, 0)
    if magic == b"IDSQ":
        raise ValueError(
            "This is an external GoldSrc animation library (IDSQ), not a "
            "renderable model. Open the base model instead. Its sequence "
            "groups reference this file."
        )
    if magic != b"IDST":
        raise ValueError("Not a GoldSrc MDL file")

    if version == 4:
        return _parse_v4_alpha_mdl(data)

    if _is_alpha_mdl(data, version):
        return _parse_alpha_mdl(data)

    (
        numbones, boneindex,
        numbonecontrollers, bonecontrollerindex,
        numhitboxes, hitboxindex,
        numseq, seqindex,
        numseqgroups, seqgroupindex,
    ) = struct.unpack_from("<10i", data, 140)

    # Clamp header counts like the alpha path does, so a corrupt or
    # truncated file fails as ValueError instead of struct.error.
    numbones = max(0, min(int(numbones), 4096))
    numbonecontrollers = max(0, min(int(numbonecontrollers), 4096))
    numseq = max(0, min(int(numseq), 4096))
    numseqgroups = max(0, min(int(numseqgroups), 4096))

    numtextures, textureindex, texturedataindex = struct.unpack_from("<3i", data, 180)
    numskinref, numskinfamilies, skinindex = struct.unpack_from("<3i", data, 192)
    numbodyparts, bodypartindex = struct.unpack_from("<2i", data, 204)
    numtextures = max(0, min(int(numtextures), 4096))
    numskinref = max(0, min(int(numskinref), 4096))
    numskinfamilies = max(0, min(int(numskinfamilies), 4096))
    numbodyparts = max(0, min(int(numbodyparts), 256))

    texture_data = data
    if numtextures == 0 or textureindex == 0:
        companion = _find_texture_mdl(mdl_path)
        if companion is None:
            raise ValueError("MDL has no embedded textures and no companion T.mdl")
        with open(companion, "rb") as handle:
            texture_data = handle.read()
        numtextures, textureindex, _ = struct.unpack_from("<3i", texture_data, 180)
        numtextures = max(0, min(int(numtextures), 4096))

    texture_entries = _load_textures(texture_data, numtextures, textureindex)
    controllers = _parse_bone_controllers(
        data, numbonecontrollers, bonecontrollerindex
    )

    bones = []
    bind_transforms = {}
    bone_scales = {}

    for i in range(numbones):
        b_offset = boneindex + i * 112
        if b_offset < 0 or b_offset + 112 > len(data):
            raise ValueError("GoldSrc bone table overruns the file")
        raw_name, parent = struct.unpack_from("<32si", data, b_offset)
        pos = struct.unpack_from("<3f", data, b_offset + 64)
        rot = struct.unpack_from("<3f", data, b_offset + 76)
        try:
            scales = struct.unpack_from("<6f", data, b_offset + 88)
        except struct.error:
            scales = (1.0,) * 6

        name = _read_name(raw_name) or f"bone_{i}"
        bones.append(SmdBone(bone_id=i, name=name, parent_id=parent))
        bind_transforms[i] = (pos, rot)
        bone_scales[i] = tuple(float(s) for s in scales)

    # GoldSrc stores vertices and normals in bone-local space. The engine
    # transforms each by its bone matrix at render time. Bake the bind pose
    # world matrices in so the mesh renders as-is.
    world_matrices = _bone_world_matrices(bones, bind_transforms)

    skin_table = _read_skin_table(data, numskinref, numskinfamilies, skinindex)

    model = SmdModel(version=1, bones=bones)
    model.frames = [SmdFrame(time=0, transforms=bind_transforms)]

    vertices = []
    triangles = []
    embedded_textures = {}
    texture_flags = {}

    bodygroups = []

    for bp_i in range(numbodyparts):
        bp_offset = bodypartindex + bp_i * 76
        if bp_offset < 0 or bp_offset + 76 > len(data):
            raise ValueError("GoldSrc bodypart table overruns the file")
        raw_bp_name, nummodels, _base, modelindex = struct.unpack_from(
            "<64s3i", data, bp_offset
        )
        nummodels = max(0, min(int(nummodels), 256))
        bp_name = _read_name(raw_bp_name) or f"bodypart_{bp_i}"
        options = []

        for m_i in range(nummodels):
            m_offset = modelindex + m_i * 112
            if m_offset < 0 or m_offset + 112 > len(data):
                raise ValueError("GoldSrc model table overruns the file")
            (
                raw_m_name,
                _type,
                _boundingradius,
                nummesh,
                meshindex,
                numverts,
                vertinfoindex,
                vertindex,
                numnorms,
                norminfoindex,
                normindex,
            ) = struct.unpack_from("<64sif8i", data, m_offset)
            nummesh = max(0, min(int(nummesh), 4096))
            numverts = max(0, min(int(numverts), 1_000_000))
            numnorms = max(0, min(int(numnorms), 1_000_000))

            m_name = _read_name(raw_m_name) or f"option_{m_i}"
            vertex_start = len(vertices)
            triangle_start = len(triangles)

            if nummesh <= 0 or numverts <= 0:
                options.append(
                    {
                        "name": m_name,
                        "vertex_start": vertex_start,
                        "vertex_end": vertex_start,
                        "triangle_start": triangle_start,
                        "triangle_end": triangle_start,
                    }
                )
                continue

            if vertindex < 0 or vertindex + numverts * 12 > len(data):
                raise ValueError("GoldSrc vertex data overruns the file")
            if numnorms > 0 and (normindex < 0 or normindex + numnorms * 12 > len(data)):
                raise ValueError("GoldSrc normal data overruns the file")

            vert_bones = data[vertinfoindex : vertinfoindex + numverts]
            norm_bones = data[norminfoindex : norminfoindex + numnorms]

            positions = np.frombuffer(
                data, np.float32, numverts * 3, vertindex
            ).reshape(numverts, 3)
            normals = np.frombuffer(
                data, np.float32, numnorms * 3, normindex
            ).reshape(numnorms, 3)

            _identity = identity_matrix()

            def _safe_world(bone_byte):
                if 0 <= bone_byte < numbones:
                    return world_matrices[bone_byte]
                return _identity

            model_positions = [
                transform_point(_safe_world(vert_bones[vi]), positions[vi])
                for vi in range(numverts)
            ]
            model_normals = [
                transform_vector(
                    _safe_world(norm_bones[ni] if ni < len(norm_bones) else 0),
                    normals[ni],
                )
                for ni in range(numnorms)
            ]

            for mesh_i in range(nummesh):
                mesh_offset = meshindex + mesh_i * 20
                if mesh_offset < 0 or mesh_offset + 20 > len(data):
                    break
                numtris, triindex, skinref = struct.unpack_from(
                    "<3i", data, mesh_offset
                )
                numtris = max(0, min(int(numtris), 1_000_000))

                texture_id = skinref
                if skin_table and 0 <= skinref < len(skin_table):
                    texture_id = skin_table[skinref]

                if not (0 <= texture_id < len(texture_entries)):
                    continue

                tex_name, tex_flags, tex_w, tex_h, tex_pix = texture_entries[
                    texture_id
                ]

                _decode_embedded_texture(
                    texture_data, tex_name, tex_flags, tex_w, tex_h, tex_pix,
                    embedded_textures, texture_flags,
                )

                pos = triindex
                tris_made = 0

                # numtris is the mesh's triangle count. The stream holds
                # strip/fan sequences until that many triangles are produced.
                while tris_made < numtris:
                    if pos < 0 or pos + 2 > len(data):
                        break
                    (count_raw,) = struct.unpack_from("<h", data, pos)
                    pos += 2

                    count = abs(count_raw)
                    if count < 3:
                        break

                    if pos + count * 8 > len(data):
                        break
                    tv = struct.unpack_from(f"<{count * 4}H", data, pos)
                    pos += count * 8

                    corners = [
                        (tv[k * 4], tv[k * 4 + 1], tv[k * 4 + 2], tv[k * 4 + 3])
                        for k in range(count)
                    ]

                    if count_raw > 0:
                        groups = [
                            (corners[k], corners[k + 1], corners[k + 2])
                            if k % 2 == 0
                            else (corners[k + 1], corners[k], corners[k + 2])
                            for k in range(count - 2)
                        ]
                    else:
                        groups = [
                            (corners[0], corners[k + 1], corners[k + 2])
                            for k in range(count - 2)
                        ]

                    for tri in groups:
                        if tris_made >= numtris:
                            break

                        smd_indices = []

                        for vert_i, norm_i, s, t in tri:
                            smd_idx = _append_corner(
                                vertices, vert_bones, model_positions, model_normals,
                                vert_i, norm_i, s, t, tex_w, tex_h, numverts, numnorms,
                            )
                            if smd_idx is not None:
                                smd_indices.append(smd_idx)

                        if len(smd_indices) == 3:
                            triangles.append(
                                SmdTriangle(
                                    material=tex_name,
                                    indices=tuple(smd_indices),
                                )
                            )
                            tris_made += 1


            options.append(
                {
                    "name": m_name,
                    "vertex_start": vertex_start,
                    "vertex_end": len(vertices),
                    "triangle_start": triangle_start,
                    "triangle_end": len(triangles),
                }
            )

        bodygroups.append({"name": bp_name, "options": options})

    # Compose the default selection: the first variant with geometry in
    # each bodypart, which is what the engine draws for bodygroup 0.
    selections = []
    model_vertices = []
    model_triangles = []
    model_materials = set()

    for group in bodygroups:
        group_options = group["options"]
        if not group_options:
            selections.append(0)
            continue

        choice = 0
        for candidate_index, candidate in enumerate(group_options):
            if candidate["triangle_end"] > candidate["triangle_start"]:
                choice = candidate_index
                break
        selections.append(choice)

        option = group_options[choice]
        base = len(model_vertices)
        model_vertices.extend(
            vertices[option["vertex_start"] : option["vertex_end"]]
        )

        for triangle in triangles[option["triangle_start"] : option["triangle_end"]]:
            i0, i1, i2 = triangle.indices
            model_triangles.append(
                SmdTriangle(
                    material=triangle.material,
                    indices=(
                        i0 - option["vertex_start"] + base,
                        i1 - option["vertex_start"] + base,
                        i2 - option["vertex_start"] + base,
                    ),
                )
            )
            model_materials.add(triangle.material)

    model.vertices = model_vertices
    model.triangles = model_triangles
    model.materials = model_materials
    model.metadata["bodygroups"] = [
        {
            "name": group["name"],
            "options": [option["name"] for option in group["options"]],
        }
        for group in bodygroups
    ]
    model.metadata["bodygroup_geometry"] = bodygroups
    model.metadata["bodygroup_selection"] = selections
    model.metadata["bodygroup_pool"] = {
        "vertices": vertices,
        "triangles": triangles,
    }

    model.uv_pre_flipped = False
    model.embedded_textures = embedded_textures
    model.metadata["texture_flags"] = texture_flags
    model.metadata["bone_controllers"] = list(controllers.values())

    if model_triangles:
        model.has_geometry = True
        min_bound = [math.inf, math.inf, math.inf]
        max_bound = [-math.inf, -math.inf, -math.inf]
        for vertex in model_vertices:
            for axis in range(3):
                min_bound[axis] = min(min_bound[axis], vertex.position[axis])
                max_bound[axis] = max(max_bound[axis], vertex.position[axis])
        model.min_bound = tuple(min_bound)
        model.max_bound = tuple(max_bound)

    try:
        clips, anim_error = _retail_animation_clips(
            mdl_path,
            data,
            bones,
            bind_transforms,
            bone_scales,
            numseq,
            seqindex,
            numseqgroups,
            seqgroupindex,
            controllers,
        )
        if clips:
            model.metadata["animation_clips"] = clips
            model.has_animation = True
        if anim_error:
            prev = model.metadata.get("animation_error", "")
            model.metadata["animation_error"] = (
                f"{prev}. {anim_error}" if prev else anim_error
            )
    except Exception as error:
        model.metadata["animation_error"] = str(error)

    return model
