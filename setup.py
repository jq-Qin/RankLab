"""Build the AVX2 research kernel only on supported 64-bit x86 hosts."""

import platform
import sys

from setuptools import Extension, setup

if platform.machine().lower() not in {"x86_64", "amd64"} or sys.maxsize < 2**32:
    raise RuntimeError("RankLab needs a 64-bit x86 machine with AVX2")
flags = (
    ["/O2", "/std:c++17", "/fp:strict", "/arch:AVX2", "/EHsc"]
    if sys.platform == "win32"
    else ["-O3", "-std=c++17", "-fno-fast-math", "-ffp-contract=off", "-mavx2"]
)
setup(
    ext_modules=[
        Extension(
            "ranklab._kernels",
            ["src/ranklab/kernels.cpp"],
            extra_compile_args=flags,
            language="c++",
        )
    ]
)
