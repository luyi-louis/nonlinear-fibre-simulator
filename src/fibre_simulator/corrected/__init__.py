"""Corrected versions of the faithful ports.  ``compat`` is never edited: a correction replaces an attribute while a
``with`` block runs, has a name, and can be left out alone to see what it changes.

    from fibre_simulator.corrected import laserfun
    with laserfun.corrections.applied():                       # all of them
    with laserfun.corrections.applied(without={"noise"}):      # all but one
    with laserfun.corrections.applied(only={"noise"}):         # one
"""

from contextlib import contextmanager


class Corrections:
    """The named corrections of one code.  Not meant for threads: the replacement is global while it lasts."""

    def __init__(self, code):
        self.code, self.names, self._replacements, self._active = code, {}, [], frozenset()

    def declare(self, name, difference):
        """Name a correction; ``difference`` says in one sentence where the original departs from the exact solution, as we read it."""
        self.names[name] = difference

    def on(self, name):
        """For a long function that holds several of them: is this correction active?"""
        if name not in self.names:
            raise KeyError(name)
        return name in self._active

    def replace(self, names, *targets):
        """Decorate ``make(original)``, which returns the corrected attribute.  ``targets``: (owner, attribute) pairs."""
        names = {names} if isinstance(names, str) else set(names)
        if names - set(self.names):
            raise KeyError(names - set(self.names))

        def register(make):
            self._replacements.append((names, targets, make))
            return make

        return register

    @contextmanager
    def applied(self, only=None, without=()):
        chosen = set(self.names if only is None else only) - set(without)
        unknown = (chosen | set(without)) - set(self.names)
        if unknown:
            raise KeyError(unknown)
        before, undo = self._active, []
        self._active = frozenset(chosen)
        try:
            for names, targets, make in self._replacements:
                if names & chosen:
                    for owner, attribute in targets:
                        own = vars(owner).get(attribute, _ABSENT)  # raw: keeps staticmethod and property objects
                        undo.append((owner, attribute, own))
                        setattr(owner, attribute, make(getattr(owner, attribute) if own is _ABSENT else own))
            yield self
        finally:
            for owner, attribute, own in reversed(undo):
                delattr(owner, attribute) if own is _ABSENT else setattr(owner, attribute, own)
            self._active = before


_ABSENT = object()
