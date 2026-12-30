"""The next shot as our last frames need it: copper, crystals, layout, camera, shutter and exposure of its first eight frames.
As soon as the version with the real copper is installed as shots/wiring.py, that one counts. Until then: our own copy of it (wafer_next_wiring.py, state of 10:04)."""


def wiring():
    from shots import wiring as w
    if not hasattr(w, "TOP_ALL"):
        from shots import wafer_next_wiring as w
    return w
