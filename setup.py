from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="adl",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Adaptive Debiased Lasso for High-Dimensional Online Statistical Inference",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/adl",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Information Analysis",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.19.0",
        "scipy>=1.5.0",
        "scikit-learn>=0.24.0",
    ],
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.10",
            "black>=21.0",
            "flake8>=3.9",
            "mypy>=0.910",
            "sphinx>=4.0",
        ],
    },
    keywords="online inference lasso generalized-linear-models streaming-data high-dimensional",
    project_urls={
        "Bug Reports": "https://github.com/yourusername/adl/issues",
        "Source": "https://github.com/yourusername/adl",
    },
)
