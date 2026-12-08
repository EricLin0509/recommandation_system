import numpy
from setuptools import Extension, setup

setup(
    name="fastcf",
    version="0.0.1",
    ext_modules=[
        Extension(
            name="fastcf",
            include_dirs=[numpy.get_include()],
            extra_compile_args=[
                "-O3",
                "-std=c++17",
                "-Wall",
                "-Werror",
                "-fno-strict-aliasing",
            ],
            sources=["main.cpp"],
            language="c++",
        )
    ],
)