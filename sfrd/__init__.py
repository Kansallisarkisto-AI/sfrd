# Public API of sfrd.
#
# The names are imported lazily (PEP 562), so that importing a light submodule such as sfrd.lineitems or
# sfrd.annotations_vrdu does not pull in the heavy alignment stack (torch, numba, SimpleITK, ...).
# `from sfrd import align_pages` and `sfrd.align_pages` work as before; the module is imported on first access.

import importlib

_EXPORTS = {
    "align_pages": ".page_alignment",
    "load_yolo_obb_labels": ".annotations_yolo",
    "load_classes": ".annotations_yolo",
    "apply_affine_numba": ".transforms",
    "invert_affine_numba": ".transforms",
    "apply_sitk_transform_to_points": ".feats",
    "apply_tps": ".feats",
    "config": ".config",
    "suggest_templates": ".template_suggestions",
}

__all__ = list(_EXPORTS) + ["lineitems", "annotations_vrdu"]


def __getattr__(name):
    if name in _EXPORTS:
        value = getattr(importlib.import_module(_EXPORTS[name], __name__), name)
    elif name in ("lineitems", "annotations_vrdu"):
        value = importlib.import_module("." + name, __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value  # cache, __getattr__ is only called for missing names
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
