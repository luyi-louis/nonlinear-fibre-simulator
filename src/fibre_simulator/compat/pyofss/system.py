"""Faithful module orchestrator from GPL-3.0-or-later ``pyofss``."""

from __future__ import annotations

import numpy as np

from .domain import Domain


class System:
    def __init__(self, domain=Domain()):
        self.domain = domain
        self.field = None
        self.fields = None
        self.modules = None
        self.clear(remove_modules=True)

    def clear(self, remove_modules=False):
        if self.domain.channels > 1:
            self.field = [
                np.zeros([self.domain.total_samples], complex)
                for channel in range(self.domain.channels)
            ]
        else:
            self.field = np.zeros([self.domain.total_samples], complex)

        self.fields = {}

        if remove_modules:
            self.modules = []

    def add(self, module):
        self.modules.append(module)

    def __getitem__(self, module_name):
        for index, module in enumerate(self.modules):
            if module.name == module_name:
                return self.modules[index]

    def __setitem__(self, module_name, new_module):
        for index, module in enumerate(self.modules):
            if module.name == module_name:
                self.modules[index] = new_module
                return

        raise Exception("Tried to modify non-existing module in system")

    def run(self):
        for module in self.modules:
            self.field = module(self.domain, self.field)
            self.fields[module.name] = self.field


__all__ = ["System"]
