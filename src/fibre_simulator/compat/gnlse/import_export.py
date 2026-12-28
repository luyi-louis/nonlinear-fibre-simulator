"""MAT import/export from MIT-licensed ``gnlse-python``.

The upstream dependency ``hdf5storage`` is unavailable in the pinned local
environment.  This source-specific port keeps its call contract behind a
small SciPy adapter, as documented in ``gnlse-import-export.md``.
"""

from __future__ import annotations

import scipy.io


class _ScipyHdfAdapter:
    @staticmethod
    def loadmat(filename, appendmat=True):
        return scipy.io.loadmat(filename, appendmat=appendmat)

    @staticmethod
    def savemat(
        filename,
        dictionary,
        appendmat=True,
        store_python_metadata=True,
        action_for_matlab_incompatible="ignore",
    ):
        del store_python_metadata, action_for_matlab_incompatible
        return scipy.io.savemat(
            filename,
            dictionary,
            appendmat=appendmat,
        )


hdf = _ScipyHdfAdapter()


def read_mat(filename):
    mat = hdf.loadmat(filename, appendmat=True)
    return mat


def write_mat(dictionary, filename):
    hdf.savemat(
        filename,
        dictionary,
        appendmat=True,
        store_python_metadata=True,
        action_for_matlab_incompatible="ignore",
    )


__all__ = ["read_mat", "write_mat"]
