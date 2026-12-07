"""History-aware supervised agent error detection."""

LABELS = [-1, 0, 1]
LABEL_NAMES = {-1: "incorrect", 0: "neutral", 1: "correct"}


# Public release: the original supervised test remains locked in every entry point.
from .evidence.guard import install_test_lock as _install_test_lock
_install_test_lock()
