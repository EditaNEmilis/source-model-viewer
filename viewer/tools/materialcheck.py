"""Check Source material files headlessly (no GUI).

  .vmt      -> parse_vmt (shader + key/value params)
  .vmat_c   -> parse_vmat_c (Source 2; shader + texture/int/float/vector params)

Warns on common mistakes: missing $basetexture-like param, texture refs
that are empty, texture params pointing at files not found next to the
material (only checked when the ref looks like a plain relative name).

Usage:
  python viewer/tools/materialcheck.py path/to/mat.vmt
  python viewer/tools/materialcheck.py materials/ -r
  python -m viewer.tools.materialcheck path/to/mat.vmat_c

Exit code: 0 ok, 1 check failed, 2 no files matched.
"""
import argparse
import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from viewer.tools._common import add_common_args, run_checks

EXTENSIONS = ("vmt", "vmat_c")


def _check_texture_refs(base_dir, texture_params, warnings):
    for name, ref in sorted(texture_params.items()):
        if not ref or not isinstance(ref, str):
            warnings.append(f"texture param {name!r} has empty value")
            continue
        # Engine refs are materials-root relative (often written with a
        # leading materials/ prefix). Probe relative to the material's
        # folder, its parent, and stripping the prefix, so the common
        # form is actually checked.
        if ref.startswith(("#", "$", "!")):
            continue
        rel = ref.replace("\\", "/")
        probes = []
        for root in (base_dir, os.path.dirname(base_dir)):
            probes.append(os.path.join(root, rel))
            probes.append(os.path.join(root, "materials", rel))
        if rel.lower().startswith("materials/"):
            stripped = rel[len("materials/"):]
            probes.append(os.path.join(base_dir, stripped))
            probes.append(os.path.join(os.path.dirname(base_dir), stripped))
            probes.append(os.path.join(os.path.dirname(base_dir), "materials", stripped))
        candidates = []
        for probe in probes:
            candidates.extend([probe, probe + ".vtf", probe + ".vtex_c"])
        if not any(os.path.isfile(c) for c in candidates):
            warnings.append(f"texture param {name!r} points at missing file {ref!r} (looked next to material)")


def check_one(path):
    lower = path.lower()
    base_dir = os.path.dirname(os.path.abspath(path))
    warnings = []
    errors = []

    if lower.endswith(".vmat_c"):
        from viewer.vmat_parser import is_vmat_c_file, parse_vmat_c
        if not is_vmat_c_file(path):
            return {"stats": {}, "warnings": [], "errors": ["not a .vmat_c file (version check failed)"]}, "vmat_c"
        mat = parse_vmat_c(path)
        if not mat.shader:
            warnings.append("no shader name")
        if not mat.texture_params:
            warnings.append("no texture params")
        _check_texture_refs(base_dir, mat.texture_params, warnings)
        stats = {
            "name": mat.name, "shader": mat.shader,
            "texture_params": len(mat.texture_params),
            "int_params": len(mat.int_params),
            "float_params": len(mat.float_params),
            "vector_params": len(mat.vector_params),
        }
        return {"stats": stats, "warnings": warnings, "errors": errors}, "vmat_c"

    if not lower.endswith(".vmt"):
        return (
            {"stats": {}, "warnings": [], "errors": [f"unsupported extension for materialcheck: {path}"]},
            os.path.splitext(lower)[1].lstrip(".") or "unknown",
        )

    from viewer.vmt_parser import parse_vmt
    shader, params = parse_vmt(path)
    if not shader:
        warnings.append("no shader name")
    base_keys = [k for k in params if "basetexture" in k or "diffuse" in k or "albedo" in k]
    if not base_keys:
        warnings.append("no $basetexture-like param (untextured or vertex-lit fallback?)")
    texture_params = {}
    for key, value in params.items():
        if not value or not isinstance(value, str):
            continue
        lowered = key.lower()
        # Texture-valued params: anything naming a texture explicitly,
        # plus plain names like $basetexture "brickwall" (no slash).
        if "texture" in lowered or ("/" in value or value.lower().endswith((".vtf", ".vtex_c"))):
            texture_params[key] = value
    _check_texture_refs(base_dir, texture_params, warnings)
    stats = {"shader": shader, "params": len(params), "keys": sorted(params)}
    return {"stats": stats, "warnings": warnings, "errors": errors}, "vmt"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check Source material files headlessly.")
    add_common_args(parser)
    args = parser.parse_args(argv)
    return run_checks(args, check_one, EXTENSIONS)


if __name__ == "__main__":
    sys.exit(main())
