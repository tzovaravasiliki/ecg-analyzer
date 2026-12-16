"""Allow ``python -m ecg_analyzer``."""

import sys

from .cli import main

sys.exit(main())
