"""Run a notebook top to bottom and save it with every output (used on the GPU cluster)."""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

source, target = Path(sys.argv[1]), Path(sys.argv[2])
notebook = nbformat.read(source, as_version=4)
NotebookClient(notebook, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(target.parent)}}).execute()
nbformat.write(notebook, target)
print("executed", target)
