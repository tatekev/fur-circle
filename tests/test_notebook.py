#!/usr/bin/env python3
"""
Execute every code cell of notebooks/fur_circle_kaggle_submission.ipynb in order in a fresh
namespace, capture stdout/stderr/errors (and displayed images) into the notebook cell outputs,
write the executed notebook back, and exit non-zero if any cell fails.

Run from the project root:  .venv/bin/python tests/test_notebook.py
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "fur_circle_kaggle_submission.ipynb"


class _DisplayCapture:
    """Minimal stand-in so IPython.display.display works without a Jupyter kernel."""

    def __init__(self, sink):
        self.sink = sink

    def __call__(self, *objs, **kwargs):
        for o in objs:
            data = {}
            fn = getattr(o, "filename", None)
            fmt = getattr(o, "format", None)
            if fn and Path(fn).exists() and (fmt in (None, "png", "jpeg")):
                mime = "image/png" if str(fn).lower().endswith(".png") else "image/jpeg"
                data[mime] = base64.b64encode(Path(fn).read_bytes()).decode("ascii")
            elif getattr(o, "data", None) is not None and fmt in ("png", "jpeg"):
                raw = o.data if isinstance(o.data, bytes) else str(o.data).encode()
                data["image/" + fmt] = base64.b64encode(raw).decode("ascii")
            else:
                data["text/plain"] = repr(o)
            self.sink.append({"output_type": "display_data", "data": data, "metadata": {}})


def main() -> int:
    nb = json.loads(NB_PATH.read_text())
    assert nb.get("nbformat") == 4, "notebook is not nbformat v4"
    os.chdir(ROOT)
    if str(ROOT / "ml") not in sys.path:
        sys.path.insert(0, str(ROOT / "ml"))

    ns: dict = {"__name__": "__main__"}
    displays: list = []
    # Provide IPython.display if IPython is not installed, and capture figures from plt.show().
    try:
        import IPython.display  # noqa: F401
        have_ipython = True
    except Exception:
        have_ipython = False
    if not have_ipython:
        import types
        ipy = types.ModuleType("IPython")
        ipy.version_info = (0, 0)
        ipy.get_ipython = lambda: None
        ipd = types.ModuleType("IPython.display")
        ipd.display = _DisplayCapture(displays)
        class Image:  # noqa: D401
            def __init__(self, filename=None, data=None, format=None):
                self.filename = filename
                self.data = data
                self.format = format or (str(filename).rsplit(".", 1)[-1] if filename else None)
        ipd.Image = Image
        ipy.display = ipd
        sys.modules["IPython"] = ipy
        sys.modules["IPython.display"] = ipd
    else:
        import IPython.display as ipd
        orig = ipd.display
        def _patched(*objs, **kwargs):
            _DisplayCapture(displays)(*objs)
        ipd.display = _patched

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _show(*a, **k):
        for num in plt.get_fignums():
            fig = plt.figure(num)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=90, bbox_inches="tight")
            displays.append({"output_type": "display_data",
                             "data": {"image/png": base64.b64encode(buf.getvalue()).decode("ascii")},
                             "metadata": {}})
        plt.close("all")
    plt.show = _show

    code_cells = 0
    failures = 0
    exec_count = 0
    t0 = time.time()
    for i, cell in enumerate(nb["cells"], start=1):
        if cell.get("cell_type") != "code":
            continue
        code_cells += 1
        exec_count += 1
        src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        out, err = io.StringIO(), io.StringIO()
        displays.clear()
        outputs = []
        failed = False
        try:
            with redirect_stdout(out), redirect_stderr(err):
                exec(compile(src, f"<cell {i}>", "exec"), ns)
        except BaseException:
            failed = True
            failures += 1
            tb = traceback.format_exc()
        if out.getvalue():
            outputs.append({"output_type": "stream", "name": "stdout", "text": out.getvalue().splitlines(keepends=True)})
        if err.getvalue():
            outputs.append({"output_type": "stream", "name": "stderr", "text": err.getvalue().splitlines(keepends=True)})
        outputs.extend(displays)
        if failed:
            etype, evalue, _ = sys.exc_info()
            outputs.append({"output_type": "error", "ename": etype.__name__ if etype else "Error",
                            "evalue": str(evalue), "traceback": tb.splitlines()})
        cell["outputs"] = outputs
        cell["execution_count"] = exec_count
        status = "FAIL" if failed else "ok"
        print(f"cell {i:2d}: {status}  ({len(out.getvalue().splitlines())} stdout lines)")
        if failed:
            print(tb)

    NB_PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print(f"\nExecuted {code_cells} code cells in {time.time() - t0:.1f} s; failures: {failures}")
    print("Executed notebook written to", NB_PATH)
    print("RESULT:", "PASS" if failures == 0 else "FAIL")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

