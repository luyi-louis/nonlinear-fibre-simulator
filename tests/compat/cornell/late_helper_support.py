"""Batch runners for Cornell's late helpers: one Octave process, one port process.

Contracts: docs/contracts/cornell-late-helpers.md and the ones it lists.
"""

from __future__ import annotations

import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile

import numpy as np
from scipy.io import loadmat, savemat

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
SOURCE_ROOT = PROJECT_ROOT.parent / "Cornell-MMTools-main"
GMMNLSE = SOURCE_ROOT / "GMMNLSE"


def call(name, *values, outputs=1, member="", drawn=False, files=(), **extra):
    """Describe one call; ``files`` are (name, bytes) put in its own folder."""

    return {
        "name": name, "member": member, "values": list(values),
        "outputs": outputs, "drawn": drawn, "files": list(files), **extra,
    }


def _environment(threads=None):
    result = os.environ.copy()
    result.update(PYTHONDONTWRITEBYTECODE="1", QT_QPA_PLATFORM="offscreen",
                  MPLBACKEND="Agg", PYTHONPATH=str(PROJECT_ROOT / "src"))
    # Octave keeps its default threads: they change the last bits of its FFTW.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        result.pop(name, None)
        if threads:
            result[name] = str(threads)
    return result


def _cell(values):
    result = np.empty((1, len(values)), dtype=object)
    for index, value in enumerate(values):
        result[0, index] = _native(value)
    return result


def _native(value):
    if value is None:
        return np.zeros((0, 0))
    if isinstance(value, (list, tuple)):
        return _cell(value)
    if isinstance(value, dict):
        return {key: _native(item) for key, item in value.items()}
    if isinstance(value, bytes):
        return np.frombuffer(value, dtype=np.uint8)
    return value


def _plain(value):
    if isinstance(value, np.ndarray):
        if value.dtype.names:
            record = value.reshape(-1)[0]
            return {name: _plain(record[name]) for name in value.dtype.names}
        if value.dtype == object:
            return [_plain(item) for item in value.reshape(-1, order="F")]
        if value.dtype.kind in "US":
            return "".join(value.reshape(-1).tolist())
    return value


def run_native(calls, *folders, timeout=600):
    """Run every call natively, in one process and a private folder."""

    with tempfile.TemporaryDirectory(prefix="cornell-late-") as name:
        temporary = Path(name)
        described = [
            {key: item[key] for key in
             ("name", "member", "values", "outputs", "drawn", "files")}
            for item in calls
        ]
        for item in described:
            item["outputs"] = float(item["outputs"])
        savemat(temporary / "input.mat", {"calls": _cell(described)},
                do_compression=False, oned_as="column")
        completed = subprocess.run(
            ["octave-cli", "--quiet", "--no-init-file",
             str(HERE / "late_helper_driver.m"), str(temporary / "input.mat"),
             str(temporary / "output.mat"), ";".join(map(str, folders))],
            cwd=temporary, env=_environment(), check=False,
            capture_output=True, text=True, timeout=timeout,
        )
        if not (temporary / "output.mat").is_file():
            raise AssertionError(
                f"native driver produced nothing\n{completed.stdout[-2000:]}\n"
                f"{completed.stderr[-4000:]}"
            )
        results = _plain(loadmat(temporary / "output.mat")["results"])
    for result in results:
        result["ok"] = bool(np.asarray(result["ok"]).item())
        result["unchanged"] = bool(np.asarray(result["unchanged"]).item())
        result["real"] = np.asarray(result["real"]).reshape(-1).astype(bool).tolist()
        result["written"] = {
            item[0]: np.asarray(item[1], dtype=np.uint8).tobytes()
            for item in result["written"]
        }
        for key in ("identifier", "message", "class", "warning_message", "path"):
            result[key] = result[key] if isinstance(result[key], str) else ""
        result["class"] = result["class"].split("|")
    return results


def run_port(module, calls, *, mutant=None, timeout=600):
    """Run every call of one port module in a new interpreter."""

    with tempfile.TemporaryDirectory(prefix="cornell-late-port-") as name:
        temporary = Path(name)
        with open(temporary / "in.pkl", "wb") as stream:
            pickle.dump({"module": module, "calls": calls, "mutant": mutant}, stream)
        completed = subprocess.run(
            [sys.executable, "-B", str(HERE / "late_helper_port_probe.py"),
             str(temporary / "in.pkl"), str(temporary / "out.pkl")],
            cwd=temporary, env=_environment(1), check=False,
            capture_output=True, text=True, timeout=timeout,
        )
        if completed.returncode or not (temporary / "out.pkl").is_file():
            raise AssertionError(
                f"port probe failed\n{completed.stdout}\n{completed.stderr}"
            )
        with open(temporary / "out.pkl", "rb") as stream:
            return pickle.load(stream)


def matlab_shape(value):
    """Shape as Octave counts it: two axes at least, no trailing single ones."""

    shape = list(np.shape(value))
    shape = [1] * (2 - len(shape)) + shape
    while len(shape) > 2 and shape[-1] == 1:
        shape.pop()
    return tuple(shape)


def deviation(observed, expected):
    """Largest gap over the largest modulus; zero only for equal arrays."""

    observed, expected = np.asarray(observed), np.asarray(expected)
    if matlab_shape(observed) != matlab_shape(expected):
        return np.inf
    observed = observed.reshape(expected.shape, order="F")
    finite = np.isfinite(expected)
    if not np.array_equal(finite, np.isfinite(observed)):
        return np.inf
    if not np.array_equal(
        observed[~finite].astype(complex), expected[~finite].astype(complex),
        equal_nan=True,
    ):
        return np.inf
    gap = np.max(np.abs(observed[finite] - expected[finite]), initial=0.0)
    scale = np.max(np.abs(expected[finite]), initial=0.0)
    return float(gap / scale) if scale else (np.inf if gap else 0.0)


def same_bits(observed, expected):
    """Equal shapes, values, NaN positions and signs of zero."""

    observed, expected = np.asarray(observed), np.asarray(expected)
    if matlab_shape(observed) != matlab_shape(expected):
        return False
    if np.iscomplexobj(observed) != np.iscomplexobj(expected):
        return False
    observed = observed.reshape(expected.shape, order="F")
    parts = [(observed, expected)]
    if np.iscomplexobj(expected):
        parts = [(observed.real, expected.real), (observed.imag, expected.imag)]
    return all(
        np.array_equal(left, right, equal_nan=right.dtype.kind == "f")
        and (right.dtype.kind != "f" or np.array_equal(
            np.signbit(left[~np.isnan(left)]), np.signbit(right[~np.isnan(right)])))
        for left, right in parts
    )


# ------------------------------- shared checks -------------------------------
def common_gaps(calls, native, port, refused=(), silent_warning="addpath:",
                known_text=""):
    """Compare all that is not a number: stops, texts, warnings, inputs, silence."""

    gaps = []
    for name in calls:
        source, ours = native[name], port[name]
        if name in refused:
            if not source["ok"] or ours["type"] != "NotImplementedError":
                gaps.append((name, "refusal", ours["type"]))
            continue
        if source["ok"] != ours["ok"]:
            gaps.append((name, "stop", source["message"][:90], ours["message"][:90]))
            continue
        if not source["ok"] and not source["identifier"].startswith("Octave:"):
            # A text written by Cornell, not by the interpreter or by a shim.
            texts = [(item["identifier"], item["message"].strip())
                     for item in (source, ours)]
            if texts[0] != texts[1] and texts[0][1] != "unsupported form":
                gaps.append((name, "error text", source["message"], ours["message"]))
        said = source["warning_message"]
        if silent_warning and said.startswith(silent_warning):
            said = ""  # the assistance folder, not the source
        last = ours["warnings"][-1] if ours["warnings"] else ""
        if said != last and not (last and said.startswith(last + ", rcond = ")):
            gaps.append((name, "warning", said, ours["warnings"]))
        if not (source["unchanged"] and ours["unchanged"]):
            gaps.append((name, "inputs changed"))
        if ours["printed"].strip() not in ("", known_text):
            gaps.append((name, "printed", ours["printed"][:90]))
    return gaps


def as_tuple(outputs):
    return outputs if isinstance(outputs, tuple) else (outputs,)


def run_both(module, calls, folders):
    """One native process, then one port process; results by name."""

    listed = list(calls.values())
    native = run_native(listed, *folders)
    return dict(zip(calls, native)), dict(zip(calls, run_port(module, listed)))
