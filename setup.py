from setuptools import setup, find_packages

setup(
    name="diaxasr",
    version="2.0.0",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch",
        "transformers",
        "faster-whisper",
        "pyannote.audio>=3.3",
        "diarizers",
        "pydub",
        "pympi-ling",
        "pandas",
    ],
    entry_points={
        "console_scripts": [
            "diaxasr=DIAxASR_v2.cli:main",
        ],
    },
)
