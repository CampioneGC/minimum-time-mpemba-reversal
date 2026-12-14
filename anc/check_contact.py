"""Reproduce the finite-temperature Lorenz comparison with Python and mpmath.

Run python anc/check_contact.py from the source directory for the finite
comparison. With --quadratic, solve the two contact equations by direct
evolution at the exceptional pair in the residual slow-mode corollary.
Times are in units of 1/Gamma.
"""

import argparse
from mpmath import mp


mp.dps = 60
b, c, h = mp.mpf(1) / 5, mp.mpf(3) / 10, mp.mpf(4) / 5


def gibbs(x):
    return mp.matrix([1, x, x**2]) / (1 + x + x**2)


pi = gibbs(b)
capacities = [mp.mpf(j) / 31 for j in (1, 5, 6, 25, 26, 30)]


def generator(q, bath=b):
    a = q * (1 + bath**2 + bath**2 * q) / (bath + (1 + bath) * q)
    return mp.matrix([[-bath*a - bath**2, a, 1], [bath*a, -a, 0], [bath**2, 0, -1]])


def vertices(distribution):
    """Lorenz vertices as (capacity, height above the equilibrium line)."""
    order = sorted(range(3), key=lambda i: distribution[i] / pi[i], reverse=True)
    points = [(mp.mpf(0), mp.mpf(0))]
    for i in order:
        z, height = points[-1]
        points.append((z + pi[i], height + distribution[i] - pi[i]))
    return points


def height_at(curve, z):
    for (left, y_left), (right, y_right) in zip(curve, curve[1:]):
        if z <= right:
            return y_left + (z - left) * (y_right - y_left) / (right - left)
    raise ValueError("capacity outside polygon")


def compare(q):
    rates = generator(q)

    def evolved_curves(t):
        semigroup = mp.expm(t * rates)
        return vertices(semigroup * gibbs(h)), vertices(semigroup * gibbs(c))

    def largest_excess(t):
        hot, cold = evolved_curves(t)
        return max(height_at(hot, z) - height_at(cold, z) for z in capacities)

    low, high = mp.mpf(0), mp.mpf(20)
    assert largest_excess(low) > 0 > largest_excess(high)
    for _ in range(105):
        mid = (low + high) / 2
        if largest_excess(mid) > 0:
            low = mid
        else:
            high = mid
    t = (low + high) / 2
    hot, cold = evolved_curves(t)
    scale = max(y for _, y in cold)
    print("q =", mp.nstr(q, 13), "  Gamma*t =", mp.nstr(t, 14),
          "  M_t =", mp.nstr(scale, 12))
    for name, curve in (("hot", hot), ("cold", cold)):
        interior = [(int(mp.nint(31*z)), mp.nstr(y/scale, 13)) for z, y in curve[1:-1]]
        print(" ", name, "internal vertices (31*z, normalized height):", interior)
    return t


def finite_comparison():
    q_cancel = mp.mpf(21) / 29
    q_fast = 2 * mp.mpf(27655655) / (38383508 + mp.sqrt(38383508**2 + 4*7858363*27655655))
    t_cancel = compare(q_cancel)
    t_fast = compare(q_fast)
    print("Time reduction (%) =", mp.nstr(100 * (1 - t_fast/t_cancel), 12))


def quadratic_check():
    with mp.workdps(90):
        bath = mp.mpf(3) / 5
        hot = (21*mp.sqrt(13) - 3) / 106
        equilibrium = gibbs(bath)
        H = gibbs(hot) - equilibrium
        q_cancel = H[1] / H[2]
        D = mp.matrix([mp.diff(lambda x: gibbs(x)[i], bath) for i in range(3)])
        mean = equilibrium[1] - q_cancel*equilibrium[2]
        u = mp.matrix([-mean, 1 - mean, -q_cancel - mean])
        w = mp.diag(equilibrium) * u
        alpha = D[1] - q_cancel*D[2]
        coefficient = bath**3 * alpha * (w[1]*D[2] - w[2]*D[1]) / (H[2]**2 * mp.fdot(u, w))
        print("Predicted quadratic coefficient =", mp.nstr(coefficient, 17))
        for delta in map(mp.mpf, ("1e-3", "1e-4", "1e-6", "1e-8")):
            C = gibbs(bath + delta) - equilibrium

            def contacts(q, t):
                evolution = mp.expm(t * generator(q, bath))
                hot_mass, cold_mass = evolution * H, evolution * C
                scale = max(abs(x) for x in cold_mass)
                first = hot_mass[2] - bath*cold_mass[1]
                second = hot_mass[1] + hot_mass[2] - cold_mass[1] - bath**2*cold_mass[0]
                return first/scale, second/scale

            # Locate a time seed at exact cancellation, without using the
            # predicted quadratic coefficient. Then solve both equalities.
            low, high = mp.mpf(0), mp.mpf(1)
            while max(contacts(q_cancel, high)) > 0:
                high *= 2
            for _ in range(20):
                mid = (low + high)/2
                if max(contacts(q_cancel, mid)) > 0:
                    low = mid
                else:
                    high = mid
            q, t = mp.findroot(contacts, (q_cancel, (low + high)/2), tol=mp.mpf("1e-55"))
            assert max(abs(value) for value in contacts(q, t)) < mp.mpf("1e-45")
            evolution = mp.expm(t * generator(q, bath))
            for mass, expected in ((evolution*H, [2, 1, 0]), (evolution*C, [1, 0, 2])):
                order = sorted(range(3), key=lambda i: mass[i]/equilibrium[i], reverse=True)
                assert order == expected
            shift = (q - q_cancel) / delta**2
            print("delta =", mp.nstr(delta, 3), "  (q*-q0)/delta^2 =", mp.nstr(shift, 14))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quadratic", action="store_true")
    if parser.parse_args().quadratic:
        quadratic_check()
    else:
        finite_comparison()
