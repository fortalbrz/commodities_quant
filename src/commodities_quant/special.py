"""Normal (on ``xp``, NumPy or CuPy) and Student-t (scalar) distribution functions, without SciPy.

``erfc`` is the algorithm CPython's ``math`` module used before it delegated to libm: a power series for
``|x| < 1.5`` and a continued fraction for ``1.5 <= |x| < 30``. Both branches are evaluated on clipped arguments and
selected with ``xp.where``, so the same code runs on the CPU and the GPU without warnings. Accuracy against
``math.erfc``: absolute <= 1e-15, relative <= 1e-13 (tests). ``norm_ppf`` is Acklam's rational approximation
refined by one Halley step. ``norm_cdf2`` is the bivariate normal distribution function (Plackett's integral over the
correlation angle, arranged so that tiny probabilities keep their relative accuracy).
The Student-t functions take Python floats: they are needed once per fitted model.
"""

from __future__ import annotations

import math
from types import ModuleType
from typing import Any

import numpy as np

from commodities_quant.errors import ConfigError

_SQRT_PI = math.sqrt(math.pi)
_SQRT_2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_SERIES_CUTOFF = 1.5
_SERIES_TERMS = 25
_CONTFRAC_CUTOFF = 30.0
_CONTFRAC_TERMS = 50
#: Largest correlation :func:`norm_cdf2` accepts: closer to 1 its fixed quadrature loses accuracy.
MAX_RHO = 0.9
_RHO_NODES = 24
_RHO_NODES_NEGATIVE = 128
#: Arguments of :func:`norm_cdf2` are cut here: the tail probability beyond it is zero in double precision.
_CDF2_LIMIT = 40.0

_A = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02,
      -3.066479806614716e01, 2.506628277459239e00)  # fmt: skip
_B = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01,
      -1.328068155288572e01)  # fmt: skip
_C = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00,
      4.374664141464968e00, 2.938163982698783e00)  # fmt: skip
_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
_P_LOW = 0.02425


def erfc(x: Any, xp: ModuleType) -> Any:
    """Complementary error function, elementwise.

    Args:
        x: Array (any shape).
        xp: Array module.

    Returns:
        float64 array like ``x``; NaN where ``x`` is NaN.
    """
    x = xp.asarray(x, dtype=xp.float64)
    a = xp.abs(x)
    small = a < _SERIES_CUTOFF
    # power series of erf on |x| < 1.5
    xs = xp.where(small, x, 0.0)
    x2 = xs * xs
    acc = xp.zeros_like(xs)
    fk = _SERIES_TERMS + 0.5
    for _ in range(_SERIES_TERMS):
        acc = 2.0 + x2 * acc / fk
        fk -= 1.0
    series = 1.0 - acc * xs * xp.exp(-x2) / _SQRT_PI
    # continued fraction of erfc on 1.5 <= |x| < 30
    ac = xp.clip(xp.where(xp.isnan(a), _SERIES_CUTOFF, a), _SERIES_CUTOFF, _CONTFRAC_CUTOFF)
    a2 = ac * ac
    num_a = 0.0
    da = 0.5
    p = xp.ones_like(ac)
    p_last = xp.zeros_like(ac)
    q = da + a2
    q_last = xp.ones_like(ac)
    for _ in range(_CONTFRAC_TERMS):
        num_a += da
        da += 2.0
        b = da + a2
        p, p_last = b * p - num_a * p_last, p
        q, q_last = b * q - num_a * q_last, q
    cf = xp.where(a >= _CONTFRAC_CUTOFF, 0.0, p / q * ac * xp.exp(-a2) / _SQRT_PI)
    tail = xp.where(x > 0, cf, 2.0 - cf)
    return xp.where(xp.isnan(x), xp.nan, xp.where(small, series, tail))


def norm_cdf(x: Any, xp: ModuleType) -> Any:
    """Standard normal cumulative distribution function.

    Args:
        x: Array.
        xp: Array module.

    Returns:
        float64 array like ``x``.
    """
    return 0.5 * erfc(-xp.asarray(x, dtype=xp.float64) / _SQRT_2, xp)


def norm_pdf(x: Any, xp: ModuleType) -> Any:
    """Standard normal density.

    Args:
        x: Array.
        xp: Array module.

    Returns:
        float64 array like ``x``.
    """
    x = xp.asarray(x, dtype=xp.float64)
    return xp.exp(-0.5 * x * x) / _SQRT_2PI


def norm_cdf2(a: Any, b: Any, rho: float, xp: ModuleType) -> Any:
    """Bivariate standard normal distribution function ``P(X <= a, Y <= b)`` with correlation ``rho``.

    ``rho >= 0``: the product of the marginals plus Plackett's integral from 0 to ``asin(rho)``. ``rho < 0``: the value
    at correlation -1 plus the integral from ``-pi / 2``, with nodes crowded there because the integrand has a narrow
    layer when ``a`` is close to ``-b``. The value at -1 is a difference of two lower-tail probabilities, never of two
    numbers close to 1, so small probabilities stay accurate. The result is symmetric in ``a`` and ``b``.

    Args:
        a: Array; infinite values are allowed.
        b: Array, broadcast against ``a``.
        rho: One correlation, ``|rho| <= MAX_RHO``.
        xp: Array module.

    Returns:
        float64 array; NaN where ``a`` or ``b`` is NaN. Absolute error below 1e-11 (below 1e-15 for ``rho >= 0``).

    Raises:
        ConfigError: If ``|rho| > MAX_RHO``.
    """
    if not abs(rho) <= MAX_RHO:
        raise ConfigError(f"rho must be within +-{MAX_RHO}, got {rho}")
    a, b = (xp.clip(xp.asarray(x, dtype=xp.float64), -_CDF2_LIMIT, _CDF2_LIMIT) for x in (a, b))
    a, b = xp.broadcast_arrays(a, b)
    if rho >= 0:
        nodes, weights = np.polynomial.legendre.leggauss(_RHO_NODES)
        angle = math.asin(rho) * (nodes + 1.0) / 2.0
        weights = weights * math.asin(rho) / 2.0
        start = norm_cdf(a, xp) * norm_cdf(b, xp)
        near, cos2, sign = 1.0 - np.sin(angle), 2.0 * np.cos(angle) ** 2, 1.0
    else:
        nodes, weights = np.polynomial.legendre.leggauss(_RHO_NODES_NEGATIVE)
        length, u = math.pi / 2.0 + math.asin(rho), (nodes + 1.0) / 2.0
        angle = length * u**6  # from -pi / 2 upwards
        weights = weights * 3.0 * length * u**5
        low, high = xp.minimum(a, b), xp.maximum(a, b)  # with a + b > 0, P(high tail) <= P(low tail)
        start = xp.maximum(norm_cdf(low, xp) - norm_cdf(-high, xp), 0.0)
        near, cos2, sign = 2.0 * np.sin(angle / 2.0) ** 2, 2.0 * np.sin(angle) ** 2, -1.0  # exact near -pi / 2
    gap = ((a - sign * b) ** 2)[..., None]  # a^2 + b^2 - 2 a b sin = (a -+ b)^2 +- 2 a b (1 -+ sin)
    kernel = xp.exp(-(gap + 2.0 * sign * (a * b)[..., None] * xp.asarray(near)) / xp.asarray(cos2))
    return start + (kernel * xp.asarray(weights)).sum(axis=-1) / (2.0 * math.pi)


def _poly(coefs: tuple[float, ...], t: Any) -> Any:
    out = coefs[0] * t + coefs[1]
    for c in coefs[2:]:
        out = out * t + c
    return out


def norm_ppf(p: Any, xp: ModuleType) -> Any:
    """Standard normal quantile (inverse CDF).

    Args:
        p: Probabilities.
        xp: Array module.

    Returns:
        float64 array like ``p``; NaN outside the open interval (0, 1).
    """
    p = xp.asarray(p, dtype=xp.float64)
    ok = (p > 0.0) & (p < 1.0)
    ps = xp.where(ok, p, 0.5)
    q = ps - 0.5
    r = q * q
    central = _poly(_A, r) * q / (_poly(_B, r) * r + 1.0)
    lo = xp.minimum(ps, 1.0 - ps)  # tail probability, > 0
    t = xp.sqrt(-2.0 * xp.log(lo))
    tail = _poly(_C, t) / (_poly(_D, t) * t + 1.0)  # quantile of the lower tail probability `lo`
    tail = xp.where(ps < 0.5, tail, -tail)
    x = xp.where(xp.abs(q) <= 0.5 - _P_LOW, central, tail)
    e = norm_cdf(x, xp) - ps
    u = e * _SQRT_2PI * xp.exp(0.5 * x * x)
    x -= u / (1.0 + 0.5 * x * u)
    return xp.where(ok, x, xp.nan)


def _incomplete_beta(a: float, b: float, x: float, y: float) -> float:
    """Regularised incomplete beta ``I_x(a, b)`` with ``y = 1 - x`` (continued fraction, modified Lentz).

    The side is chosen once: at the switch point rounding can put both ``x`` and ``y`` past their limit.
    """
    if x <= 0.0 or y <= 0.0:
        return 0.0 if x <= 0.0 else 1.0
    if x > (a + 1.0) / (a + b + 2.0):  # the fraction converges fast on the other side
        return 1.0 - _beta_fraction(b, a, y, x)
    return _beta_fraction(a, b, x, y)


def _beta_fraction(a: float, b: float, x: float, y: float) -> float:
    """``I_x(a, b)`` by its continued fraction, for ``x`` up to about ``(a + 1) / (a + b + 2)``."""
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(y)) / a
    tiny = 1e-300
    c, d = 1.0, 1.0 / (1.0 - (a + b) * x / (a + 1.0) or tiny)
    out = d
    for m in range(1, 1000):
        for num in (
            m * (b - m) * x / ((a + 2 * m - 1.0) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1.0)),
        ):
            d = 1.0 / (1.0 + num * d or tiny)
            c = 1.0 + num / c or tiny
            out *= c * d
        if abs(c * d - 1.0) < 1e-15:
            break
    return front * out


def student_t_pdf(x: float, nu: float) -> float:
    """Density of the standard Student-t (variance ``nu / (nu - 2)``, not 1).

    Args:
        x: Point.
        nu: Degrees of freedom (> 0).

    Returns:
        The density.
    """
    log_c = math.lgamma((nu + 1.0) / 2.0) - math.lgamma(nu / 2.0) - 0.5 * math.log(nu * math.pi)
    return math.exp(log_c - (nu + 1.0) / 2.0 * math.log1p(x * x / nu))


def student_t_sf(x: float, nu: float) -> float:
    """Upper tail probability ``P(T > x)`` of the standard Student-t.

    Args:
        x: Point.
        nu: Degrees of freedom (> 0).

    Returns:
        The probability. For ``nu`` between 0.8 and 100 the relative error is below 1e-11 (tests against SciPy). It
        grows with ``nu``: about 2e-9 at ``nu = 1e6``.
    """
    den = nu + x * x
    tail = 0.5 * _incomplete_beta(nu / 2.0, 0.5, nu / den, x * x / den)
    return tail if x >= 0.0 else 1.0 - tail


def student_t_ppf(p: float, nu: float) -> float:
    """Quantile of the standard Student-t (inverse CDF).

    Newton's method on the tail probability, started at the normal quantile. That point is always nearer to 0 than the
    answer and the tail is convex there, so every step moves towards the root without passing it. The steps are too
    short for a very heavy tail at a tiny ``p`` (for example ``nu = 1`` at 1e-300): the result is then NaN.

    Args:
        p: Probability.
        nu: Degrees of freedom (> 0).

    Returns:
        The quantile; NaN outside the open interval (0, 1) and where the iteration does not reach it. For ``nu``
        between 0.8 and 100 and tail probabilities down to 1e-6 the relative error is below 1e-9 (tests against SciPy).
    """
    if not 0.0 < p < 1.0:
        return math.nan
    tail = min(p, 1.0 - p)
    x = abs(float(norm_ppf(tail, np)))
    for _ in range(500):
        density = student_t_pdf(x, nu)
        if density <= 0.0:  # underflow
            break
        step = (student_t_sf(x, nu) - tail) / density
        x += step
        if step <= 1e-14 * (1.0 + x):  # a step back is rounding: the root is reached
            return x if p > 0.5 else -x
    return math.nan
