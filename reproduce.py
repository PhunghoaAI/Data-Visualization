"""Rerun the notebook in a clean Python kernel and save its outputs."""

from pathlib import Path
import os

import nbformat
from nbclient import NotebookClient


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    path = Path("Student_Performance.ipynb")
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(notebook, timeout=240, kernel_name="python3").execute()
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print(f"Executed and saved {path}.")
