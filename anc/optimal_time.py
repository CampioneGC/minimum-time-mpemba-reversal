"""Bound the fastest three-state reversal for rational Boltzmann factors.

Usage: python anc/optimal_time.py 1/5 3/10 4/5 --digits 10 [--gamma 1]
Requires Python 3.9+ and its standard library. Fractions and decimal strings
are read exactly. The reported feasible generator has dimensionless first
time at most the upper endpoint. The enclosure has relative width at most
10**(-digits) before outward decimal formatting.

The algebraic partition is the one in Algorithm 1. For numerical values the
program bounds time everywhere on each feasible cell by rational interval
subdivision; it need not compare nearly equal stationary times for equality.
"""

import argparse
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction as F
from functools import cmp_to_key, lru_cache
from heapq import heappop, heappush
from itertools import combinations, count
from math import isqrt


@dataclass(frozen=True)
class Interval:
    lo: F
    hi: F

    def __init__(self, low, high=None):
        if isinstance(low, Interval):
            low, high = low.lo, low.hi
        low = F(low)
        high = low if high is None else F(high)
        if low > high:
            raise ValueError("reversed interval")
        object.__setattr__(self, "lo", low)
        object.__setattr__(self, "hi", high)

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __add__(self, other):
        other = Interval(other)
        return Interval(self.lo + other.lo, self.hi + other.hi)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-Interval(other))

    def __rsub__(self, other):
        return Interval(other) - self

    def __mul__(self, other):
        other = Interval(other)
        products = (self.lo * other.lo, self.lo * other.hi,
                    self.hi * other.lo, self.hi * other.hi)
        return Interval(min(products), max(products))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = Interval(other)
        if other.lo <= 0 <= other.hi:
            raise ZeroDivisionError("interval divisor contains zero")
        return self * Interval(1 / other.hi, 1 / other.lo)

    def __rtruediv__(self, other):
        return Interval(other) / self


# A polynomial has coefficients in increasing order, up to degree two.
ZERO = (F(0), F(0), F(0))


def evaluate(poly, q):
    return poly[0] + q * (poly[1] + q * poly[2])


def subtract(left, right):
    return tuple(x - y for x, y in zip(left, right))


@dataclass(frozen=True)
class QuadraticRoot:
    """The lower (-1) or upper (+1) root of an irreducible monic quadratic."""
    linear: F
    constant: F
    direction: int


def real_roots(poly):
    constant, linear, leading = poly
    if leading == 0:
        return () if linear == 0 else (-constant / linear,)
    linear, constant = linear / leading, constant / leading
    discriminant = linear**2 - 4 * constant
    if discriminant < 0:
        return ()
    num, den = isqrt(discriminant.numerator), isqrt(discriminant.denominator)
    if num**2 == discriminant.numerator and den**2 == discriminant.denominator:
        root = F(num, den)
        return ((-linear - root) / 2, (-linear + root) / 2)
    return (QuadraticRoot(linear, constant, -1), QuadraticRoot(linear, constant, 1))


@lru_cache(maxsize=4096)
def root_band(root, bits):
    if isinstance(root, F):
        return Interval(root)
    disc = root.linear**2 - 4 * root.constant
    unit = 1 << bits
    lower = isqrt((disc.numerator * unit**2) // disc.denominator)
    square_root = Interval(F(lower, unit), F(lower + 1, unit))
    return (-root.linear + root.direction * square_root) / 2


def compare(left, right):
    # Equal irrational roots have identical monic polynomials and directions.
    if left == right:
        return 0
    bits = 16
    while True:
        a, b = root_band(left, bits), root_band(right, bits)
        if a.hi < b.lo:
            return -1
        if b.hi < a.lo:
            return 1
        bits *= 2


def sign_at(poly, root):
    if isinstance(root, F):
        value = evaluate(poly, root)
        return int(value > 0) - int(value < 0)
    intercept = poly[0] - poly[2] * root.constant
    slope = poly[1] - poly[2] * root.linear
    if slope == 0:
        return int(intercept > 0) - int(intercept < 0)
    return (1 if slope > 0 else -1) * compare(root, -intercept / slope)


def cell_band(left, right, bits):
    """Enclose the cell and choose a strictly interior rational witness."""
    while True:
        a, b = root_band(left, bits), root_band(right, bits)
        inner_width = b.lo - a.hi
        errors = a.hi - a.lo + b.hi - b.lo
        if a.lo > 0 and 32 * errors < inner_width:
            return Interval(a.lo, b.hi), (a.hi + b.lo) / 2
        bits *= 2


def gibbs(x):
    z = 1 + x + x*x
    return 1/z, x/z, x*x/z


def test_polynomials(pi, hot, cold, order):
    subsets = [(i,) for i in range(3)] + list(combinations(range(3), 2))
    weights = []
    for subset in subsets:
        remaining = sum(pi[i] for i in subset)
        f = [F(0)] * 3
        for i in order:
            portion = min(remaining, pi[i])
            f[i] = portion / pi[i]
            remaining -= portion
        weights.append(f)

    def test_values(q, omega):
        mean = pi[1] - q * pi[2]
        u = (-mean, 1 - mean, -q - mean)

        def signed_mass(v):
            amplitude = v[1] - q*v[2]
            return [p * ui * amplitude + omega * vi for p, ui, vi in zip(pi, u, v)]

        H, C = signed_mass(hot), signed_mass(cold)
        ratios = [C[i] / pi[i] for i in order]
        tests = [ratios[1] - ratios[0], ratios[2] - ratios[1]]
        for subset, f in zip(subsets, weights):
            tests.append(sum(H[i] for i in subset) - sum(x*y for x, y in zip(f, C)))
        return tests

    # Interpolate A(q) exactly at -1, 0, 1. The coefficient of omega is constant.
    zero = test_values(F(0), F(0))
    plus = test_values(F(1), F(0))
    minus = test_values(F(-1), F(0))
    with_omega = test_values(F(0), F(1))
    upper, lower, independent = [], [ZERO], []
    for a0, ap, am, at_one in zip(zero, plus, minus, with_omega):
        poly = (a0, (ap-am)/2, (ap+am)/2 - a0)
        slope = at_one - a0
        if slope == 0:
            independent.append(poly)
        else:
            bound = tuple(-coef / slope for coef in poly)
            (upper if slope > 0 else lower).append(bound)
    return upper, lower, independent


def active_cap(orders, point):
    """Return the polynomial attaining the largest feasible positive omega."""
    best = None
    for upper, lower, independent in orders:
        if any(sign_at(poly, point) > 0 for poly in independent):
            continue
        cap = upper[0]
        for other in upper[1:]:
            if sign_at(subtract(other, cap), point) < 0:
                cap = other
        if sign_at(cap, point) <= 0:
            continue
        if any(sign_at(subtract(bound, cap), point) > 0 for bound in lower):
            continue
        if best is None or sign_at(subtract(cap, best), point) > 0:
            best = cap
    return best


def partition(b, c, h):
    pi = gibbs(b)
    hot, cold = subtract(gibbs(h), pi), subtract(gibbs(c), pi)
    low = (1 - c*h) / (c + h + c*h)
    high = (hot[1] + cold[1]) / (hot[2] + cold[2])
    orders = [test_polynomials(pi, hot, cold, order) for order in ((1, 0, 2), (1, 2, 0))]
    bounds, cutting = {ZERO}, set()
    for upper, lower, independent in orders:
        bounds.update(upper + lower)
        cutting.update(independent)
    cutting.update(subtract(a, b) for a, b in combinations(bounds, 2))
    cuts = {low, high}
    for poly in cutting:
        for root in real_roots(poly):
            if compare(low, root) < 0 and compare(root, high) < 0:
                cuts.add(root)
    cuts = sorted(cuts, key=cmp_to_key(compare))
    points, cells = [], []
    for q in cuts[1:-1]:
        cap = active_cap(orders, q)
        if cap is not None:
            points.append((q, cap))
    for left, right in zip(cuts, cuts[1:]):
        _, mid = cell_band(left, right, 24)
        cap = active_cap(orders, mid)
        if cap is not None:
            cells.append((left, right, cap))
    return points, cells


def reduced_log(x, terms):
    """Positive atanh series with its geometric remainder, for 1 <= x <= 2."""
    z = (x - 1) / (x + 1)
    power, total = z, F(0)
    for j in range(terms):
        total += power / (2*j + 1)
        power *= z*z
    tail = 2 * power / ((2*terms + 1) * (1 - z*z))
    return Interval(2 * total, 2 * total + tail)


def binary_round(x, bits, upward):
    if x == 0:
        return x
    exponent = abs(x.numerator).bit_length() - x.denominator.bit_length() - bits
    unit = F(2)**exponent
    units = x / unit
    num, den = units.numerator, units.denominator
    rounded = -((-num) // den) if upward else num // den
    return rounded * unit


class Logarithm:
    def __init__(self, digits):
        self.bits = max(64, 4*digits + 24)
        self.terms = self.bits // 3 + 5
        self.log_two = reduced_log(F(2), self.terms)

    def at(self, x):
        exponent = x.numerator.bit_length() - x.denominator.bit_length()
        y = x / F(2)**exponent
        if y < 1:
            y *= 2
            exponent -= 1
        # Round the increment relatively to preserve accuracy for log(1+epsilon).
        a = 1 + binary_round(y - 1, self.bits, False)
        b = min(F(2), 1 + binary_round(y - 1, self.bits, True))
        small = Interval(reduced_log(a, self.terms).lo, reduced_log(b, self.terms).hi)
        result = small + exponent * self.log_two
        return Interval(binary_round(result.lo, self.bits, False),
                        binary_round(result.hi, self.bits, True))

    def on(self, x):
        return Interval(self.at(x.lo).lo, self.at(x.hi).hi)


def variance(b, q):
    factor = b / (1 + b + b*b)**2
    value = factor * (1 + b*b + 2*b*b*q + b*(1 + b)*q*q)
    return value, factor * (2*b*b + 2*b*(1 + b)*q)


def rate_gap(b, q):
    d, z = b + (1 + b)*q, 1 + b + b*b
    value = b*b*q + b**3/(1 + b) + b*z/((1 + b)*d)
    return value, b*b - b*z/(d*d)


def rate_ratio(b, q):
    return q*(1 + b*b + b*b*q) / (b + (1 + b)*q)


def global_bounds(b, c, h, digits):
    """Return (lower, upper, witness) for the dimensionless optimal time."""
    b, c, h = map(F, (b, c, h))
    if not 0 < b < c < h < 1 or digits < 1:
        raise ValueError("require 0 < b < c < h < 1 and positive --digits")
    points, cells = partition(b, c, h)
    log = Logarithm(digits)
    tolerance = F(1, 10**digits)
    upper_bound, witness, point_floor = None, None, None
    queue, serial = [], count()

    def record(upper, q):
        nonlocal upper_bound, witness
        if upper_bound is None or upper < upper_bound:
            upper_bound, witness = upper, q

    for q, cap in points:
        bits = log.bits
        while True:
            x = root_band(q, bits)
            omega = evaluate(cap, x)
            if x.lo > 0 and omega.lo > 0:
                n, _ = variance(b, x)
                g, _ = rate_gap(b, x)
                t = log.on(1 + n/omega) / g
                if t.hi - t.lo < tolerance*t.lo/8:
                    break
            bits *= 2
        record(t.hi, q)
        point_floor = t.lo if point_floor is None else min(point_floor, t.lo)

    def add_cell(left, right, cap):
        x, mid = cell_band(left, right, log.bits)
        n, n_prime = variance(b, x)
        g, g_prime = rate_gap(b, x)
        omega = evaluate(cap, x)
        lower = log.at(1 + n.lo/omega.hi).lo / g.hi
        if upper_bound is not None and lower >= upper_bound:
            return
        n_mid, _ = variance(b, mid)
        g_mid, _ = rate_gap(b, mid)
        t_mid = log.at(1 + n_mid/evaluate(cap, mid)) / g_mid
        record(t_mid.hi, mid)
        if omega.lo > 0:
            ell = log.on(1 + n/omega)
            omega_prime = cap[1] + 2*cap[2]*x
            ell_prime = (n_prime*omega - n*omega_prime) / (omega*(omega + n))
            derivative = (ell_prime*g - ell*g_prime) / (g*g)
            radius = max(mid - x.lo, x.hi - mid)
            lower = max(lower, t_mid.lo - max(abs(derivative.lo), abs(derivative.hi))*radius)
        if lower < upper_bound:
            heappush(queue, (lower, next(serial), left, right, cap, mid))

    for left, right, cap in cells:
        add_cell(left, right, cap)
    if upper_bound is None:
        raise ArithmeticError("no feasible first time")
    while True:
        lower = upper_bound
        if point_floor is not None:
            lower = min(lower, point_floor)
        if queue:
            lower = min(lower, queue[0][0])
        if upper_bound - lower <= tolerance*lower:
            return lower, upper_bound, witness
        _, _, left, right, cap, mid = heappop(queue)
        add_cell(left, mid, cap)
        add_cell(mid, right, cap)


def decimal_endpoint(x, digits, upward):
    with localcontext() as context:
        context.prec = digits + 7
        context.rounding = ROUND_CEILING if upward else ROUND_FLOOR
        return str(Decimal(x.numerator) / Decimal(x.denominator))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("b")
    parser.add_argument("c")
    parser.add_argument("h")
    parser.add_argument("--digits", type=int, default=8)
    parser.add_argument("--gamma", default="1")
    args = parser.parse_args()
    try:
        b, c, h, gamma = map(F, (args.b, args.c, args.h, args.gamma))
        if gamma <= 0:
            raise ValueError("--gamma must be positive")
        low, high, witness = global_bounds(b, c, h, args.digits)
    except (ValueError, ZeroDivisionError) as error:
        parser.error(str(error))

    def show(label, lo, hi):
        left = decimal_endpoint(lo, args.digits, False)
        right = decimal_endpoint(hi, args.digits, True)
        print(f"{label} in [{left}, {right}]")

    show("Gamma*t_star", low, high)
    if gamma != 1:
        show("t_star", low/gamma, high/gamma)
    if isinstance(witness, F):
        print(f"Feasible witness q = {witness}")
    else:
        branch = "larger" if witness.direction > 0 else "smaller"
        print(f"Feasible witness q is the {branch} root of "
              f"q^2 + ({witness.linear})*q + ({witness.constant}) = 0")
    bits = max(64, args.digits * 4 + 24)
    x = root_band(witness, bits)
    while x.lo <= 0 or (x.hi - x.lo)*10**args.digits > x.lo:
        bits *= 2
        x = root_band(witness, bits)
    show("q of this witness", x.lo, x.hi)
    show("R_12/Gamma of this witness", rate_ratio(b, x.lo), rate_ratio(b, x.hi))


if __name__ == "__main__":
    main()
