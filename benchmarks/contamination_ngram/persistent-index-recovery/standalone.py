"""Run the operator's existing standalone CI entry point in an offline CPU environment."""

from pathlib import Path
import os
import runpy
import sys
from unittest.mock import patch


def main(root, data):
    os.chdir(root)
    sys.path.insert(0, str(root))
    os.environ["COVERAGE_FILE"] = str(data.resolve())
    from data_juicer.ops import base_op
    from data_juicer.utils import unittest_utils
    from data_juicer.utils.lazy_loader import LazyLoader

    sys.argv = [
        "tests/run.py",
        "--tag",
        "standalone",
        "--mode",
        "regression",
        "--test_dir",
        "tests/ops/filter",
        "--pattern",
        "test_benchmark_contamination_filter.py",
    ]
    with (
        patch.object(base_op, "free_models", lambda: None),
        patch.object(unittest_utils, "free_models", lambda: None),
        patch.object(LazyLoader, "_install_package", side_effect=RuntimeError("offline CPU test")),
    ):
        runpy.run_path("tests/run.py", run_name="__main__")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
