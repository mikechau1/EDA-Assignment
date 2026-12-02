"""Execute notebooks with checkpoints and honest per-notebook status evidence."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import os
import sys
import time
import traceback
import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*", default=["Part 1/01_airbnb_tabular.ipynb", "Part 1/02_climate_timeseries.ipynb", "Part 2/03_agentic_eda.ipynb"])
    args = parser.parse_args()
    # A private local kernel spec guarantees the executing interpreter matches this runner.
    kernel_dir = ROOT / ".jupyter/kernels/assignment"
    kernel_dir.mkdir(parents=True, exist_ok=True)
    spec = {"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Assignment Python", "language": "python"}
    (kernel_dir / "kernel.json").write_text(json.dumps(spec), encoding="utf-8")
    os.environ["JUPYTER_PATH"] = str(ROOT / ".jupyter")
    os.environ["JUPYTER_RUNTIME_DIR"] = str(ROOT / ".jupyter/runtime")
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["LOKY_MAX_CPU_COUNT"] = "2"
    status_path = ROOT / "docs/execution_status.json"
    records = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else []
    failed = False
    for name in args.paths:
        path = ROOT / name
        notebook = nbformat.read(path, as_version=4)
        start = time.monotonic()
        print("EXECUTING", name, flush=True)
        def checkpoint(cell, cell_index, **kwargs):
            print(f"  finished cell {cell_index + 1}/{len(notebook.cells)}", flush=True)
            nbformat.write(notebook, path)
        client = NotebookClient(notebook, timeout=7200, kernel_name="assignment",
                                resources={"metadata": {"path": str(ROOT)}},
                                on_cell_executed=checkpoint, allow_errors=False)
        try:
            client.execute()
            record = {"notebook": name, "status": "executed_without_cell_errors"}
        except Exception as exc:
            record = {"notebook": name, "status": "failed", "error": str(exc)[-4000:]}
            print(traceback.format_exc(), flush=True)
            failed = True
        finally:
            nbformat.write(notebook, path)
        record.update(seconds=round(time.monotonic() - start, 2), utc=datetime.now(timezone.utc).isoformat())
        records = [r for r in records if r["notebook"] != name] + [record]
        status_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(record["status"], name, flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
