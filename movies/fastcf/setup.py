import os

import numpy
from setuptools import Extension, setup

# A debug build trades speed for diagnostics: the kernel keeps its CSR
# invariant checks, reports the matrix dimensions to Python, and stops
# optimising so the code can be stepped through in gdb. The two builds
# export the same API otherwise, so nothing in Django needs to change.
#
#   FASTCF_DEBUG=1 python3 setup.py build_ext --inplace
DEBUG = os.environ.get("FASTCF_DEBUG", "") not in ("", "0", "false", "False")

if DEBUG:
    macros = [("FASTCF_DEBUG", "1")]
    # -Og keeps variables in registers and skips the aggressive transforms
    # that make stepping through a backtrace painful. Python's CFLAGS add
    # -Wp,-D_FORTIFY_SOURCE=3, which warns unless some optimisation is on,
    # so -O0 is not an option here even though it looks more "debug".
    extra_compile_args = ["-Og", "-g3"]
else:
    # -Werror belongs to the release build only: while debugging it is normal
    # to leave an unused helper or a half-written variable behind
    macros = []
    extra_compile_args = ["-O3", "-Werror"]

setup(
    name="fastcf",
    version="0.0.1",
    ext_modules=[
        Extension(
            name="fastcf",
            include_dirs=[numpy.get_include()],
            define_macros=macros,
            extra_compile_args=extra_compile_args
            + ["-std=c++17", "-Wall", "-fno-strict-aliasing"],
            sources=["main.cpp", "python_thread.cpp", "csr.cpp", "itemcf.cpp"],
            language="c++",
        )
    ],
)