from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).resolve().parent

# Package version from nequip/_version.py
version_dict = {}
with (ROOT / "nequip" / "_version.py").open(encoding="utf-8") as fp:
    exec(fp.read(), version_dict)
version = version_dict["__version__"]
del version_dict

setup(
    name="nequip-acks2",
    version=version,
    description="NequIP with QEq and ACKS2 charge equilibration",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    author="Simon Batzner, Albert Musealian, Lixin Sun, Anders Johansson, Mario Geiger, Tess Smidt",
    license="MIT",
    project_urls={
        "Upstream NequIP": "https://github.com/mir-group/nequip",
        "Vendored PyG": "https://github.com/pyg-team/pytorch_geometric/tree/2.0.1",
        "ACKS2 method": "https://doi.org/10.1063/1.4791569",
    },
    python_requires=">=3.12,<3.13",
    packages=find_packages(include=["nequip", "nequip.*"]),
    package_data={"nequip.utils.torch_geometric": ["LICENSE"]},
    entry_points={
        "console_scripts": [
            "nequip-train = nequip.scripts.train:main",
            "nequip-evaluate = nequip.scripts.evaluate:main",
        ]
    },
    install_requires=[
        "ase>=3.27,<3.28",
        "e3nn>=0.5.9,<0.6",
        "numpy>=2.3,<2.4",
        "packaging>=25",
        "pyyaml>=6,<7",
        "scipy>=1.15,<1.16",
        "torch>=2.7,<2.8",
        "torch-ema>=0.3,<0.4",
        "torch-runstats>=0.2,<0.3",
        "torch-scatter>=2.1.2",
        "tqdm>=4.67,<5",
    ],
    extras_require={
        "wandb": ["wandb>=0.15"],
        "test": ["pytest>=8,<10"],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Chemistry",
        "Operating System :: POSIX :: Linux",
    ],
    include_package_data=True,
    zip_safe=False,
)
