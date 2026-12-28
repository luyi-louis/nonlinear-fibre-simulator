# Nonlinear fibre simulator

Python ports of nine open simulators of light in fibres, lasers and optics, each kept apart with its own conventions, and compared with exact
solutions of courses and textbooks. Thanks to their authors, whose work this is built on.

| Port (`fibre_simulator.compat.…`) | Original | What it does |
|---|---|---|
| `cornell` | [MMTools](https://github.com/AaHaHaa/MMTools) | multimode propagation, rare-earth gain, compressors |
| `gnlse` | [gnlse-python](https://github.com/WUST-FOG/gnlse-python) | nonlinear Schrödinger equation, Raman |
| `laserfun` | [laserfun](https://github.com/laserfun/laserfun) | nonlinear Schrödinger equation, pulses |
| `pyofss` | [pyofss](https://github.com/galilley/pyofss) | optical fibre system: sources, fibres, amplifiers, filters |
| `pylaserpulse` | [pyLaserPulse](https://github.com/jsfeehan/pyLaserPulse) | pulsed fibre lasers and amplifiers |
| `laserbeamsize`, `pygrin`, `pyraytrace`, `pyspeckle` | [Scott Prahl's projects](https://github.com/scottprahl) | beam size, gradient-index rods, paraxial rays, speckle |

The ports have no window. One of the originals has: the plot gallery of pyLaserPulse, by James Feehan. Here it is, drawn by its own code (commit
9397bef) with its own example, `nonlinear_Yb_fibre_amplifier.py`; a click on a plot opens it apart.

![The plot gallery of pyLaserPulse: an ytterbium fibre amplifier](docs/screenshots/pylaserpulse-gallery.png)

- `compat/` follows the original as closely as we could.
- `corrected/` holds proposals. On most cases the originals and the exact solutions agree. Where our results differ, and we are unsure whether we
  read the method or a convention as its author meant it, a named alternative can be tried while a `with` block runs:

```python
from fibre_simulator.compat import laserfun as port
from fibre_simulator.corrected import laserfun

with laserfun.corrections.applied():
    ...                                   # the port, with the proposals
print(laserfun.corrections.names)         # each proposal and the difference it answers
```

Python 3.11 or later with numpy 1.26 and scipy; matplotlib and mpmath for the tests, which run from this folder:

```
PYTHONPATH=src python3 -B -W ignore -m unittest discover -s tests/theory -t .
PYTHONPATH=src python3 -B -W ignore -m unittest discover -s tests/corrected -t .
```

The comparisons with the original programs, run side by side, are not here: they need the originals. Nor are the working notes that some comments name
(`docs/contracts/`). `upstream-manifests/` gives the SHA-256 of the files each port was written from: the versions compared are those, and the
projects have moved on since.

The original authors have not reviewed this work; any difference may be a mistake of ours. Remarks and corrections are very welcome: open an
issue. Written with the help of an AI assistant (Claude).

Licence: GPL-3.0-only (`LICENSE`). Origins and their licences: `THIRD_PARTY.md`.
