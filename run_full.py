"""Run BEAT_AF.ipynb with SMOKE = False in the background.
The executed notebook is saved to results/BEAT_AF_executed.ipynb after every cell. After an interruption, simply
run this script again: completed stages, epochs and search candidates are skipped."""
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "BEAT_AF_executed.ipynb"

nb = nbformat.read(ROOT / "BEAT_AF.ipynb", as_version=4)
for cell in nb.cells:
    if cell.cell_type == "code" and "SMOKE = True" in cell.source:
        cell.source = cell.source.replace("SMOKE = True", "SMOKE = False")
OUT.parent.mkdir(parents=True, exist_ok=True)


def save(**_):
    tmp = OUT.with_name(OUT.name + ".tmp")
    nbformat.write(nb, tmp)
    tmp.replace(OUT)


client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}},
                        on_cell_executed=save)
try:
    client.execute()
    print("FULL RUN COMPLETED")
finally:
    save()
