"""Same-process GPU check: library-map parsing on CPU, the three operations on an allocated GPU."""

import os

import pytest
import torch

from dinoexplora_pilot.config import load_config
from dinoexplora_pilot.gpu import cuda_library_paths, same_process_gpu_check

MAPS = """\
7f00-7f01 r--p 00000000 00:2c 11 /env/lib/python3.12/site-packages/nvidia/cu13/lib/libcufft.so.12
7f01-7f02 r-xp 00001000 00:2c 11 /env/lib/python3.12/site-packages/nvidia/cu13/lib/libcufft.so.12
7f02-7f03 r--p 00000000 00:2c 12 /opt/cuda/lib64/libcudart.so.13.0.96
7f03-7f04 r--p 00000000 00:2c 13 /env/lib/python3.12/site-packages/nvidia/cu13/lib/libcublasLt.so.13
7f04-7f05 r--p 00000000 00:2c 14 /usr/lib64/libcuda.so.1
7f05-7f06 rw-p 00000000 00:00 0
"""


def test_cuda_library_paths_groups_mappings_by_library() -> None:
    # libcublasLt and the driver libcuda are not runtime libraries PyTorch and CuPy must share.
    assert cuda_library_paths(MAPS) == {
        "libcudart": ["/opt/cuda/lib64/libcudart.so.13.0.96"],
        "libcufft": ["/env/lib/python3.12/site-packages/nvidia/cu13/lib/libcufft.so.12"],
    }


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available() or not os.environ.get("SLURM_JOB_ID"),
                    reason="needs a CUDA device inside a Slurm allocation")
def test_three_gpu_operations_in_one_process() -> None:
    result = same_process_gpu_check(load_config()["environment"]["prefix"])
    assert result["ok"], {k: result[k] for k in ("torch", "cupy", "abtem", "cuda_libraries")}
