"""Run a Jupyter notebook's code cells in order, as one script, and print a marker per cell.

Used for the logs in results/notebook_check/: the upstream Kyoto notebook run as is,
without Jupyter. IPython magics (lines starting with %) are skipped; the notebook
uses them only for autoreload and inline plots. Run it from the notebook's own folder,
since the notebook loads its data from relative paths:

    cd third_party/OWAD/demo
    MPLBACKEND=Agg <python> <repository>/checks/run_notebook.py NIDS_KitNET_Kyoto.ipynb
"""
import json
import sys
import time

nb = json.load(open(sys.argv[1]))
namespace = {"__name__": "__main__"}
t0 = time.time()
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    code = "\n".join(line for line in src.splitlines() if not line.lstrip().startswith("%"))
    print(f"\n===== cell {i} (t={time.time() - t0:.0f}s)", flush=True)
    exec(compile(code, f"<cell {i}>", "exec"), namespace)
    sys.stdout.flush()
print(f"\n===== done in {time.time() - t0:.0f}s", flush=True)
