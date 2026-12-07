from setuptools import Extension, setup

setup(
    name="fastcf",
    version="0.0.1",
    ext_modules=[
        Extension(
            name="fastcf",
            extra_compile_args=["-O3", "-std=c++17", "-Wall", "-Werror"],
            sources=["main.cpp"],
        )
    ],
)
