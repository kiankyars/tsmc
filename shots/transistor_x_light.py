"""Workbench: the crystal artist's coming light with the turn of the view (test copy in the scratchpad), or the light of the shot if that is not there."""
import sys
from pathlib import Path
from shots import transistor_light as _L
_p = Path("/private/tmp/claude-501/s/198567252156/scratchpad/tr2/nl")
if (_p / "turned_light.py").exists():
    sys.path.append(str(_p)); import turned_light as _L
only, apply, width_m, width_nm = _L.only, _L.apply, _L.width_m, _L.width_nm
FIRST, SOLID, N, T_IN, xcam, lens, solid = _L.FIRST, _L.SOLID, _L.N, _L.T_IN, _L.xcam, _L.lens, _L.solid
