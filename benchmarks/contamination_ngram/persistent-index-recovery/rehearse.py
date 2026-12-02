"""Run the focused scoring-to-review suites on the Data-Juicer checkout in cwd.

The Ray check owns a local two-CPU cluster. Standalone worker pools and the
Ray test run in separate processes so they do not inherit each other's state.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


STANDALONE = [
    "tests/ops/filter/test_benchmark_contamination_filter.py",
    "tests/tools/test_contamination_review.py",
    "tests/utils/test_contamination_provenance.py",
    "tests/ops/test_op_fusion.py::OpFusionTest::test_preserve_filter_with_projected_stats_export",
]
RAY = "tests/core/data/test_ray_dataset.py::RayFilterStatsProjectionTest::test_project_scored_rows_without_dropping_retained_payload"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["standalone", "ray"])
    args = parser.parse_args()
    checkout = Path.cwd()
    if not (checkout / STANDALONE[0]).is_file():
        parser.error("Run from the integrated Data-Juicer checkout")
    sys.path.insert(0, str(checkout))
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(checkout), os.environ.get("PYTHONPATH"))))
    os.environ.setdefault("RAY_USAGE_STATS_ENABLED", "0")
    if args.suite == "standalone":
        return subprocess.call(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *STANDALONE]
        )
    import pytest
    import ray

    with tempfile.TemporaryDirectory(prefix="dj-ray-", ignore_cleanup_errors=True) as path:
        ray.init(
            address="local",
            num_cpus=2,
            include_dashboard=False,
            object_store_memory=128 << 20,
            _temp_dir=path,
        )
        try:
            return pytest.main(["-q", "-p", "no:cacheprovider", RAY])
        finally:
            ray.shutdown()


if __name__ == "__main__":
    sys.exit(main())
