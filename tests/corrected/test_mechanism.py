"""The switch itself: applied, left out, nested, restored after an error."""

import types
import unittest

from fibre_simulator.corrected import Corrections


class Port:
    def value(self):
        return 1

    @staticmethod
    def fixed():
        return 10


class Child(Port):
    pass


def build():
    c = Corrections("example")
    c.declare("double", "is half of what it should be")
    c.declare("shift", "forgets one")

    @c.replace("double", (Port, "value"))
    def _(original):
        return lambda self: 2 * original(self)

    @c.replace("shift", (Port, "value"))
    def _(original):
        return lambda self: 1 + original(self)

    @c.replace("shift", (Port, "fixed"))
    def _(original):
        return staticmethod(lambda: 11 if c.on("shift") else 10)

    @c.replace("shift", (Child, "value"))
    def _(original):
        return lambda self: 100 + original(self)

    return c


class Mechanism(unittest.TestCase):
    def test_all_one_or_all_but_one(self):
        c = build()
        for options, expected in (({}, 3), ({"only": {"double"}}, 2), ({"without": {"double"}}, 2), ({"only": ()}, 1)):
            with self.subTest(options), c.applied(**options):
                self.assertEqual(Port().value(), expected)
            self.assertEqual((Port().value(), Port.fixed()), (1, 10))

    def test_restored_after_an_error_and_for_an_inherited_attribute(self):
        c = build()
        with self.assertRaises(ZeroDivisionError), c.applied():
            self.assertEqual((Child().value(), Port.fixed()), (103, 11))
            1 / 0
        self.assertEqual((Child().value(), "value" in vars(Child)), (1, False))
        self.assertIsInstance(vars(Port)["fixed"], staticmethod)
        self.assertFalse(c.on("shift"))

    def test_an_unknown_name_is_refused(self):
        c = build()
        for options in ({"only": {"typo"}}, {"without": {"typo"}}):
            with self.subTest(options), self.assertRaises(KeyError), c.applied(**options):
                pass
        with self.assertRaises(KeyError):
            c.replace("typo", (types.SimpleNamespace(), "x"))


if __name__ == "__main__":
    unittest.main()
