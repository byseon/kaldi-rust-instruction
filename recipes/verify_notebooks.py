"""Execute both editions in fresh directories using the active Python kernel."""
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient


def verify():
    root = Path(__file__).resolve().parents[1]
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    order = ["0.0", "0.1", "1.1", "1.2", "1.3", "1.4", "1.HW",
             *(f"2.{n}" for n in range(12)), "2.HW", "3.1", "3.2", "3.HW", *(f"3.{n}" for n in range(3, 7)),
             *(f"4.{n}" for n in range(7)), "4.HW"]
    editions = []
    for lang in ("en", "ko"):
        paths = list((root / "notebooks" / lang).glob("*.ipynb"))
        paths.sort(key=lambda p: order.index(p.name.split("-", 1)[0]))
        assert [p.name.split("-", 1)[0] for p in paths] == order
        editions.append(paths)
    assert [p.name for p in editions[0]] == [p.name for p in editions[1]]
    for paths in editions:
        with TemporaryDirectory() as temp:
            course = Path(temp)
            for component in ("assets", "conf", "recipes"):
                shutil.copytree(root / component, course / component)
            directory = course / "notebooks" / paths[0].parent.name
            directory.mkdir(parents=True)
            for path in paths:
                notebook = nbformat.read(path, as_version=4)
                nbformat.validate(notebook)
                client = NotebookClient(notebook, timeout=90, kernel_name="python3")
                client.execute(cwd=str(directory))
                print("PASS", path.parent.name, path.name, flush=True)


if __name__ == "__main__":
    verify()
