"""Shot 6: paints the chip maps (about two minutes, processor only) before the renderer takes a scene slot, if they are not on disk yet."""


def prepare(mode, frames, step, scale):
    from shots import wafer_maps as M, wafer_time as T
    M.build_maps(T.Camera(), (T.F0, T.F1), n_levels=6)
    forget()


def forget():
    """We may now wait in the queue for a long time. Whatever changes meanwhile must be loaded as a whole at our turn, never half old and half new."""
    import sys
    import shots
    for k in [k for k in sys.modules if k.startswith(("shots.wafer", "shots.wiring")) and k != __name__]:
        del sys.modules[k]
        if hasattr(shots, k[6:]):
            delattr(shots, k[6:])
