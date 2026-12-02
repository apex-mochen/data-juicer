"""Run targeted Ray MinHash tests with an owned four-CPU Ray cluster."""
import sys

import pytest
import ray

if __name__ == "__main__":
    ray.init(address="local", num_cpus=4, num_gpus=0, object_store_memory=256 << 20, include_dashboard=False)
    try:
        raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider", *sys.argv[1:]]))
    finally:
        ray.shutdown()
