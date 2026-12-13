"""WAV → ベース分離 → 音程検出 → 弦・フレット割り当て → TAB出力。"""

from bass_tab.models import DEFAULT_MAX_FRET as MAX_FRET
from bass_tab.models import STANDARD_TUNING

__version__ = "0.0.1"

__all__ = ["MAX_FRET", "STANDARD_TUNING", "__version__"]
