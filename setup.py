# enterprise-rag-system/setup.py
from setuptools import setup, find_packages

setup(
    name="enterprise-rag-system",
    version="0.1.0",
    packages=find_packages(include=["src", "src.*", "api"]),
    install_requires=[],
    description="Enterprise-ready RAG system with hybrid retrieval and FastAPI",
)
