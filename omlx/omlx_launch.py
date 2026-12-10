"""Run the oMLX CLI with the patches in the neighbouring patches/ directory installed first."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "patches"))

import kimi_dspark  # noqa: E402,F401
import kimi_mla_verify  # noqa: E402,F401
from omlx.cli import main  # noqa: E402

sys.argv[0] = "omlx"
sys.exit(main())
