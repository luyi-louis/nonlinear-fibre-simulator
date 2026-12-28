"""Literal ports of the page-wise matrix exponentials shipped with Cornell MMTools.

``pageexpm`` is by Kenneth C. Johnson (2022); ``myexpm_`` and ``mypolyvalm_``
are by Ken Johnson (2014), modified by Yi-Hao Chen (2018).
Contract: docs/contracts/cornell-matrix-exponentials.md.
"""

from __future__ import annotations

import math
import warnings

import numpy as np


class _MatrixError(ValueError):
    def __init__(self, identifier, message):
        super().__init__(message)
        self.identifier = identifier


# ------------------------------ array helpers ------------------------------
def _array(value):
    """View a value with at least two axes and no trailing singleton page."""

    array = np.asarray(value)
    if array.ndim < 2:
        array = array.reshape(1, -1)
    while array.ndim > 2 and array.shape[-1] == 1:
        array = array[..., 0]
    return array


def _batch(array):
    return np.moveaxis(array, (0, 1), (-2, -1))


def _unbatch(array):
    return np.moveaxis(array, (-2, -1), (0, 1))


def _mtimes(left, right):
    """Multiply page by page; pages are the axes after the first two."""

    return _unbatch(_batch(left) @ _batch(right))


def _mldivide(left, right):
    return _unbatch(np.linalg.solve(_batch(left), _batch(right)))


def _mrdivide(left, right):
    """Return left/right page by page through the transposed system."""

    solved = np.linalg.solve(
        np.swapaxes(_batch(right), -1, -2), np.swapaxes(_batch(left), -1, -2)
    )
    return _unbatch(np.swapaxes(solved, -1, -2))


def _narrow(array):
    """Drop a complex storage whose imaginary part is exactly zero."""

    if np.iscomplexobj(array) and not np.any(array.imag):
        return array.real.copy()
    return array


def _square(value):
    """Square with separately rounded products, as the interpreter does.

    NumPy may fuse them.  One bit in the carried diagonal is doubled by every
    later squaring: 4.5e-9 in the end after 27 squarings.
    """

    if not np.iscomplexobj(value):
        return value * value
    real, imaginary = value.real, value.imag
    result = np.empty_like(value)
    result.real = real * real - imaginary * imaginary
    result.imag = real * imaginary + imaginary * real
    return result


def _first_axis(shape):
    """First non-singleton axis, along which MATLAB reduces by default."""

    return next((axis for axis, size in enumerate(shape) if size != 1), 0)


def _holds(condition):
    """Truth of a MATLAB ``if any(condition)``: every reduced entry counts."""

    reduced = np.any(condition, axis=_first_axis(condition.shape))
    return reduced.size > 0 and bool(np.all(reduced))


def _identity(size, pages):
    eye = np.eye(size).reshape((size, size) + (1,) * len(pages))
    return np.broadcast_to(eye, (size, size) + tuple(pages)).copy()


# --------------------------------- pageexpm ---------------------------------
def _is_logical_scalar(value):
    array = np.asarray(value)
    return array.dtype == np.bool_ and array.size == 1


def _is_real_scalar(value):
    array = np.asarray(value)
    return array.dtype.kind in "iuf" and array.size == 1


def _exponential_options(options):
    minus_identity, tolerance, order = False, np.finfo(float).eps, 7
    if options is None:
        return minus_identity, tolerance, order
    if "minusI" in options:
        if not _is_logical_scalar(options["minusI"]):
            raise _MatrixError(
                "pageexpm:invalidOption",
                "options.minusI must be true or false (logical scalar).",
            )
        minus_identity = bool(np.asarray(options["minusI"]).item())
    if "RelTol" in options:
        value = options["RelTol"]
        if not (_is_real_scalar(value) and np.asarray(value).item() > 0):
            raise _MatrixError(
                "pageexpm:invalidOption",
                "options.RelTol must be a positive real scalar.",
            )
        tolerance = float(np.asarray(value).item())
    if "PadeOrder" in options:
        value = options["PadeOrder"]
        order = np.asarray(value).item() if _is_real_scalar(value) else 0
        if not (order > 0 and order == math.trunc(order) and order % 2 == 1):
            raise _MatrixError(
                "pageexpm:invalidOption",
                "options.PadeOrder must be a positive odd integer.",
            )
        order = int(order)
    unknown = sorted(set(options) - {"minusI", "RelTol", "PadeOrder"})
    if unknown:
        warnings.warn(
            f"Unrecognized options field: '{unknown[0]}'", RuntimeWarning,
            stacklevel=3,
        )
    return minus_identity, tolerance, order


def _pade_coefficients(order):
    """Even and odd Pade coefficients, folded to save matrix products."""

    if order == 1:
        return np.array([[1.0]]), np.array([[1.0]])
    before, current = np.array([1.0, 1.0]), np.array([1.0, 1.0, 1 / 3])
    for degree in range(2, order):
        before, current = current, np.append(current, 0.0) + np.concatenate(
            ([0.0, 0.0], before / (4 * degree**2 - 1))
        )
    half = (order - 1) // 2
    best = None
    for rows in range(1, half + 2):
        columns = -(-(half + 1) // rows)
        count = (
            1
            + max(0, rows - 2)
            + (columns > 1)
            + 2 * max(0, columns - 1)
            - 2 * (columns > 1 and rows * (columns - 1) == half)
            + (half > 0)
        )
        # The last of the equally cheap shapes is kept.
        if best is None or count <= best[0]:
            best = (count, rows, columns)
    _, rows, columns = best
    folded = []
    for part in (current[0::2], current[1::2]):
        padded = np.zeros(rows * columns)
        padded[: part.size] = part
        folded.append(padded.reshape((rows, columns), order="F"))
    return tuple(folded)


def _folded_polynomial(coefficients, powers):
    """Evaluate sum_k (sum_j c[j,k] X^j) (X^N)^k from precomputed powers."""

    rows, columns = coefficients.shape
    size, pages = powers[0].shape[0], powers[0].shape[2:]
    total = None
    for column in range(columns - 1, -1, -1):
        partial = None
        for row in range(rows - 1, 0, -1):
            weight = coefficients[row, column]
            if weight == 0:
                continue
            term = weight * powers[row - 1]
            partial = term if partial is None else partial + term
        weight = coefficients[0, column]
        if weight != 0:
            term = weight * _identity(size, pages)
            partial = term if partial is None else partial + term
        if total is None:
            total = partial
        elif partial is not None:
            total = total + partial
        if column > 0 and total is not None:
            total = _mtimes(total, powers[rows - 1])
    if total is None:
        return np.zeros((size, size) + pages)
    return total


def _frobenius(array):
    """Norm of every page, with two leading singleton axes."""

    return np.sqrt(
        np.sum(array.real**2 + array.imag**2, axis=(0, 1), keepdims=True)
    )


class _ScalingSearch:
    """Error bound of the Pade step, and the search for the halving power."""

    def __init__(self, D, powers, even, odd, order, tolerance, norm_square):
        self.D, self.powers = D, powers
        self.even = even.reshape(-1, order="F")
        self.odd = odd.reshape(-1, order="F")
        self.order = order
        self.log_tolerance = np.log1p(tolerance)
        self.norm_square = norm_square
        self.norm = np.sqrt(norm_square)
        self.norm_power = None

    def _series(self, value, coefficients):
        """Sum coefficients*[1, value, value^2, ...] on every page."""

        terms = np.concatenate(
            [np.ones_like(value)] + [value] * (coefficients.size - 1), axis=1
        )
        terms = np.cumprod(terms, axis=1)
        weights = coefficients.reshape((1, -1) + (1,) * (value.ndim - 2))
        return np.sum(terms * weights, axis=1, keepdims=True)

    def _bound_norm_power(self):
        """Bound norm(D^(2n+1)) by the norms of the precomputed powers."""

        bound, power = 1.0, 0
        for index in range(len(self.powers), 0, -1):
            norm = None
            while power + index <= 2 * self.order:
                if norm is None:
                    norm = _frobenius(
                        self.powers[index - 1] / self.norm_square**index
                    )
                bound = bound * norm
                power = power + 2 * index
        bound = bound * _frobenius(self.D / self.norm)
        bound = bound * self.norm ** (2 * self.order + 1)
        bound[~np.isfinite(bound)] = 0
        return bound

    def tolerable(self, power):
        order = self.order
        h = 2.0 ** (-power - 1)
        square = h**2 * self.norm_square
        norm = np.abs(h * self.norm)
        even = self._series(-square, self.even)
        odd = self._series(-square, self.odd)
        denominator = 2 - even**2 - square * odd**2
        if _holds(denominator < 0.1):
            return False
        if self.norm_power is None:
            self.norm_power = self._bound_norm_power()
        even = self._series(square, self.even)
        odd = norm * self._series(square, self.odd)
        cosh, sinh = np.cosh(norm), np.sinh(norm)
        product = math.prod(float(value) for value in range(2 * order - 1, 2, -2))
        delta = (
            2 * abs(h) ** (2 * order + 1) * self.norm_power * cosh
            / ((2 * order + 1) * product**2)
        )
        error = (
            0.5
            * (
                1
                + (1 + (cosh - even) ** 2 + (sinh - odd) ** 2 + delta)
                / denominator
            )
            * delta
        )
        return bool(np.all(error <= 2.0**-power * self.log_tolerance))

    def power(self):
        """Widen by triples, then bisect, exactly as the source does."""

        if self.tolerable(0):
            return 0
        low, high, bracketed = 0, 1, False
        while True:
            if bracketed:
                if high == low + 1:
                    return high
                # MATLAB rounds halves away from zero.
                middle = (low + high + 1) // 2
                if self.tolerable(middle):
                    high = middle
                else:
                    low = middle
            elif self.tolerable(high):
                bracketed = True
            else:
                low, high = high, high + 2 * (high - low)
                if high > 100000:
                    raise RuntimeError(
                        "pageexpm: a partial numeric overflow makes the "
                        "original search for the scaling power endless"
                    )


def pageexpm(D, options=None):
    """Exponential of every page of D and the number of squarings used."""

    D = _array(D)
    if D.dtype.kind not in "fc":
        raise _MatrixError(
            "pageexpm:inputType", "Input must be single or double array."
        )
    size = D.shape[0]
    if size != D.shape[1]:
        raise _MatrixError(
            "pageexpm:inputMustBeSquare",
            "Input D must be square in dimensions 1 and 2 "
            "(size(D,1)==size(D,2).",
        )
    pages = D.shape[2:]
    minus_identity, tolerance, order = _exponential_options(options)
    if D.dtype in (np.dtype("float32"), np.dtype("complex64")):
        raise NotImplementedError(
            "single-precision pageexpm is outside the admitted profile"
        )
    if D.size == 0:
        return D.copy(), 0
    with np.errstate(all="ignore"):
        if size == 1:
            return (np.expm1(D) if minus_identity else np.exp(D)), 0
        return _page_exponential(D, size, pages, minus_identity, tolerance, order)


def _page_exponential(D, size, pages, minus_identity, tolerance, order):
    even, odd = _pade_coefficients(order)
    rows, columns = even.shape
    count = rows if columns > 1 else max(rows - 1, 1)
    powers = [_mtimes(D, D)]
    for _ in range(1, count):
        powers.append(_mtimes(powers[0], powers[-1]))
    if _holds(~np.isfinite(powers[-1])):
        raise _MatrixError(
            "pageexpm:Overflow",
            "Numeric overflow from large D and/or large options.PadeOrder.",
        )
    norm_square = _frobenius(powers[0])
    if np.all(norm_square == 0):
        # minusI is not honoured here: the source returns eye+D.
        return _identity(size, pages) + D, 0

    squarings = _ScalingSearch(
        D, powers, even, odd, order, tolerance, norm_square
    ).power()
    h = 2.0 ** (-squarings - 1)
    if order > 1:
        scaled = [h ** (2 * (j + 1)) * power for j, power in enumerate(powers)]
        P_even = _folded_polynomial(even, scaled)
        P_odd = _folded_polynomial(odd, scaled)
    else:
        P_even = _identity(size, pages)
        P_odd = P_even
    P_odd = _mtimes(h * D, P_odd)

    # The diagonal is carried apart to keep the digits of small exponents.
    phi = _mldivide(P_even - P_odd, 2 * P_odd)
    index = np.arange(size)
    weight = np.ones((size,) + pages)
    for _ in range(squarings):
        updated = phi[index, index] + weight
        phi = phi.copy()
        phi[index, index] -= updated - weight
        weight = updated
        phi = (
            _mtimes(phi, phi)
            + weight[:, np.newaxis] * phi
            + phi * weight[np.newaxis, :]
        )
        weight = _square(weight)
    if minus_identity:
        weight = weight - 1
    phi = phi.astype(np.result_type(phi, weight), copy=True)
    phi[index, index] += weight
    return _narrow(phi), squarings


# -------------------------------- mypolyvalm_ --------------------------------
def _matrix_powers(X, known, count):
    """Stack X^0, X^1, ... on a new first axis, extending ``known``."""

    size, pages = X.shape[0], X.shape[2:]
    powers = [] if known is None else list(known[:count])
    if not powers:
        powers.append(_identity(size, pages))
    while len(powers) < count:
        powers.append(_mtimes(X, powers[-1]))
    return np.stack(powers)


def mypolyvalm_(
    c, X=None, ascending_c=False, optim_c=True, Xpwr=None, use_gpu=False
):
    """Evaluate a scalar polynomial on every page of X with few products."""

    c = _array(c)
    X = np.zeros((0, 0)) if X is None else _array(X)
    if Xpwr is not None and np.asarray(Xpwr).size == 0:
        Xpwr = None
    size, pages = X.shape[0], X.shape[2:]
    number = math.prod(pages)
    own = c.shape[2:]
    if number > 1 and math.prod(own) > 1 and c.shape[1] > 1 and optim_c:
        raise _MatrixError(
            "",
            '"c" needs to be in a column for each matrix calculation, that is, '
            '"c" is (poly_order,1,...), under optimization.',
        )
    if c.shape[0] == 1 and c.shape[1] != 1:
        if c.ndim > X.ndim:
            raise ValueError("permute: PERM is too short for A")
        c = np.swapaxes(c, 0, 1)
    if not ascending_c:
        if c.shape[1] > 1:
            if own:
                raise NotImplementedError(
                    "descending coefficient matrices with their own pages are "
                    "outside the admitted profile"
                )
            c = c[::-1, ::-1]
        else:
            c = c[::-1]

    first_page = c[(slice(None), slice(None)) + (0,) * len(own)]
    nonzero = np.flatnonzero(first_page.reshape(-1, order="F"))
    empty = np.zeros((0, 0))
    if nonzero.size == 0:
        return np.zeros(X.shape), 0, c.copy(), empty
    order = int(nonzero[-1])
    if order == 0:
        identity = _identity(size, pages)
        return c.reshape(-1, order="F")[0] * identity, 0, c.copy(), identity

    if optim_c:
        length = order + 1
        if c.shape[1] != 1 or c.shape[0] < length:
            raise IndexError(
                f"index ({length},_): out of bound; value {length} out of "
                f"bound {c.shape[0]}"
            )
        best = None
        for rows in range(1, length + 1):
            columns = -(-length // rows)
            products = (rows - 1) + (columns - 1) - (
                columns == 1 or length % rows == 1
            )
            if best is None or products < best[0]:
                best = (products, rows, columns)
        nmult, rows, columns = best
        padded = np.zeros((rows * columns, 1) + own, dtype=c.dtype)
        padded[:length] = c[:length]
        c = padded.reshape((rows, columns) + own, order="F")
    else:
        rows, columns = c.shape[:2]
        nmult = (rows - 1) + (columns - 1)
        if columns == 1 or not np.any(c[1:, -1]):
            nmult = nmult - 1

    if X.size == 0:
        return empty, nmult, c.copy(), empty if Xpwr is None else np.array(Xpwr)

    count = rows + 1 - (columns == 1)
    powers = _matrix_powers(X, Xpwr, count)
    last = powers[-1]

    # Own coefficient pages line up with the first page axis, as in MATLAB.
    lined_up = own + (1,) * (len(pages) - len(own))

    def inner(column):
        weights = c[:, column].reshape((rows, 1, 1) + lined_up)
        return np.sum(weights * powers[:rows], axis=0).reshape(X.shape)

    def order_of(column):
        found = np.flatnonzero(c[(slice(None), column) + (0,) * len(own)])
        return int(found[-1]) + 1 if found.size else 0

    leading = order_of(columns - 1)
    if columns == 1:
        Y = inner(0)
    else:
        if leading == 0:
            Y = np.zeros(X.shape)
        elif leading == 1:
            Y = c[0, columns - 1].reshape((1, 1) + lined_up) * last
        else:
            Y = _mtimes(last, inner(columns - 1))
        for column in range(columns - 2, -1, -1):
            if order_of(column) == 1:
                if len(pages) != 1:
                    raise ValueError(
                        "repmat: all input arguments must be scalar"
                    )
                Y = c[0, column] * _identity(size, pages) + Y
            else:
                Y = inner(column) + Y
            if column > 0:
                Y = _mtimes(last, Y)
    return _narrow(Y), nmult, c.copy(), _narrow(powers)


# ---------------------------------- myexpm_ ----------------------------------
def _log2_error_constant(order):
    """log2 of the leading Pade error coefficient for one order."""

    return -2 * np.sum(
        np.log2(np.arange(order + 1, 2 * order + 1))
    ) - np.log2(2 * order + 1)


def _constants(order):
    order = np.asarray(order, dtype=float)
    return np.vectorize(_log2_error_constant, otypes=[float])(order)


def _needed_scale(order, log2_norm):
    order = np.asarray(order, dtype=float)
    return np.fmax(
        0,
        (
            _constants(order)
            - np.log2(np.finfo(float).eps)
            + (2 * order + 1) * log2_norm
        )
        / (2 * order),
    )


def _log2_error(order, scale, log2_norm):
    return (
        _log2_error_constant(order)
        + (2 * order + 1) * log2_norm
        - 2 * order * scale
    )


def _cost(order, scale):
    return 4 * (np.sqrt(order / 2 + 1) - 1) + 2 + scale


def _log2_norms(A, use_gpu):
    """Selection norm; only the GPU branch takes the square root."""

    size, pages = A.shape[0], A.shape[2:]
    squares = np.abs(A.reshape((size**2, 1) + pages)) ** 2
    norms = np.sum(squares, axis=_first_axis(squares.shape), keepdims=True)
    return np.log2(np.sqrt(norms)) if use_gpu else np.log2(norms)


def _selected(values, mask):
    """MATLAB logical indexing, refused when a true entry is out of range."""

    flat = values.reshape(-1, order="F")
    if flat.size < mask.size:
        raise IndexError(
            f"index ({mask.size}): out of bound {flat.size}: the selection "
            "norm does not have one value per page"
        )
    return flat[: mask.size][mask]


def _cheapest_orders(log2_norm, number):
    """Raise the order of every page until one more no longer pays."""

    active = np.ones(number, dtype=bool)
    orders, scales = np.ones(number), np.zeros(number)
    order = 1
    scale = _needed_scale(order, log2_norm.reshape(-1, order="F"))
    cost = _cost(order, scale)
    while order < 100:
        next_scale = _needed_scale(order + 1, _selected(log2_norm, active))
        next_cost = _cost(order + 1, next_scale)
        better = next_cost < cost
        if not np.all(better):
            finished = active.copy()
            active[active] = better
            finished[finished] = ~better
            orders[finished] = order
            scales[finished] = scale[~better]
        if not np.any(better):
            break
        order = order + 1
        scale = next_scale[better]
        cost = next_cost[better]
    return orders, np.ceil(scales)


def _orders_for_scales(scales, log2_norm, number):
    """Smallest order reaching eps; pages needing more than 100 keep one."""

    active = np.ones(number, dtype=bool)
    orders = np.ones(number)
    order = 1
    threshold = np.log2(np.finfo(float).eps)
    while order < 100:
        scale = scales if scales.size == 1 else scales[active]
        above = (
            _log2_error(order + 1, scale, _selected(log2_norm, active))
            > threshold
        )
        if not np.all(above):
            finished = active.copy()
            active[active] = above
            finished[finished] = ~above
            orders[finished] = order
        if not np.any(above):
            break
        order = order + 1
    return orders


def _taylor_like_coefficients(highest):
    """Numerator coefficients of the diagonal Pade approximant."""

    before, current = np.array([1.0]), np.array([1.0, 0.5])
    for degree in range(2, highest + 1):
        before, current = current, np.append(current, 0.0) + np.concatenate(
            ([0.0, 0.0], before)
        ) / (4 * (2 * degree - 1) * (2 * degree - 3))
    return current


def _given_size(value, pages, name):
    """Check an imposed order or scale: one scalar, or one value per page."""

    array = _array(value).astype(float)
    if array.shape[2:] != pages and array.size != 1:
        raise _MatrixError(
            "",
            f'"{name}" should be of the same size, starting with the 3rd '
            'dimension, as "A" or just a scalar.',
        )
    return array


def myexpm_(A, m=None, s=None, precise=True, minusI=False, use_gpu=False):
    """Exponential of every page, with the source's order and scale rules.

    ``use_gpu`` selects the source's GPU branch; NumPy computes both.
    """

    A = _array(A)
    single = A.dtype in (np.dtype("float32"), np.dtype("complex64"))
    A = A.astype(np.complex128 if np.iscomplexobj(A) else np.float64)
    size, pages = A.shape[0], A.shape[2:]
    number = math.prod(pages)
    per_page = (1, 1) + pages
    m = None if m is None or np.asarray(m).size == 0 else m
    s = None if s is None or np.asarray(s).size == 0 else s

    with np.errstate(all="ignore"):
        if s is None and m is not None:
            m = _given_size(m, pages, "m")
            if m.size == 1:
                m = m.item() * np.ones(per_page)
            s = np.ceil(_needed_scale(m, _log2_norms(A, use_gpu)))
        elif s is None:
            orders, scales = _cheapest_orders(_log2_norms(A, use_gpu), number)
            m = orders.reshape(per_page, order="F")
            s = scales.reshape(per_page, order="F")
        elif m is None:
            s = _given_size(s, pages, "s")
            orders = _orders_for_scales(
                s.reshape(-1, order="F"), _log2_norms(A, use_gpu), number
            )
            m = orders.reshape(per_page, order="F")
        else:
            m, s = _array(m).astype(float), _array(s).astype(float)
            if m.size == 1:
                m = m.item() * np.ones(per_page)
        result, s = _scaled_and_squared(
            A, m, s, number, per_page, precise, minusI, use_gpu
        )
    if single:
        result = result.astype(
            np.complex64 if np.iscomplexobj(result) else np.float32
        )
    return _narrow(result), m, s


def _scaled_and_squared(A, m, s, number, per_page, precise, minusI, use_gpu):
    size = A.shape[0]
    shape = A.shape
    scaled = A / 2.0**s
    flat = scaled.reshape((size, size, number), order="F")
    square = _mtimes(flat, flat)
    orders = m.reshape(-1, order="F")
    even = np.zeros(flat.shape, dtype=flat.dtype)
    odd = np.zeros(flat.shape, dtype=flat.dtype)
    coefficients = _taylor_like_coefficients(int(np.max(orders)))
    for order in np.unique(orders).astype(int):
        chosen = orders == order
        block = square[:, :, chosen]
        part, _, _, powers = mypolyvalm_(
            coefficients[0 : order + 1 : 2], block, True, True, None, use_gpu
        )
        even[:, :, chosen] = part.reshape(block.shape)
        part, _, _, _ = mypolyvalm_(
            coefficients[1 : order + 1 : 2], block, True, True, powers, use_gpu
        )
        odd[:, :, chosen] = _mtimes(
            part.reshape(block.shape), flat[:, :, chosen]
        )

    highest = int(np.max(s))
    scales = s.reshape(-1, order="F")
    if precise:
        # Without the identity, so that small exponents keep their digits.
        result = 2 * _mrdivide(odd, even - odd)
    else:
        result = _mrdivide(even + odd, even - odd)
    if use_gpu:
        # A scalar scale designates the first page only, as find(s>=k) does.
        repeats = np.zeros(number)
        repeats[: scales.size] = scales
    elif scales.size == 1 and number > 1:
        if not precise and highest >= 1:
            raise IndexError("index (2): out of bound; value 2 out of bound 1")
        repeats = np.full(number, scales[0])
        if highest >= 1:
            s = s.item() * np.ones(per_page)
    else:
        repeats = scales
    for level in range(1, highest + 1):
        chosen = repeats >= level
        block = result[:, :, chosen]
        doubled = _mtimes(block, block)
        result[:, :, chosen] = doubled + 2 * block if precise else doubled
    if precise and not minusI:
        result = result + _identity(size, (number,))
    if not precise and minusI:
        result = result - _identity(size, (number,))
    return result.reshape(shape, order="F"), s


__all__ = ["myexpm_", "mypolyvalm_", "pageexpm"]
