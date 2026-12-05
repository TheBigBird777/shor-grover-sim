#!/usr/bin/env python3
"""shor-grover-sim: a small state-vector quantum simulator that runs the two algorithms
behind post-quantum cryptography.

    Shor     finds the period of a^x mod N and turns it into the factors of N.
             This is what ends RSA, Diffie-Hellman and elliptic curves.
    Grover   finds a marked item among N in about sqrt(N) steps.
             This is why symmetric keys and hashes only need a size margin.

Everything is simulated exactly: n qubits are a list of 2**n complex amplitudes.
Standard library only. Qubit 0 is the least significant bit of a basis state.

    python3 qsim.py shor 21
    python3 qsim.py grover 10 --marked 613
"""
import argparse
import cmath
import math
import random
import sys
from fractions import Fraction

__all__ = ["State", "qft", "order_distribution", "find_order", "shor", "grover", "grover_success_probability"]

_R2 = 1 / math.sqrt(2)
MAX_QUBITS = 22


class State:
    """n qubits, starting in |00...0>. Gates change the amplitudes in place and return self."""

    def __init__(self, n):
        if not 1 <= n <= MAX_QUBITS:
            raise ValueError(f"n must be between 1 and {MAX_QUBITS} qubits")
        self.n = n
        self.amp = [0j] * (1 << n)
        self.amp[0] = 1 + 0j

    def _check(self, *qubits):
        if len(set(qubits)) != len(qubits) or not all(isinstance(q, int) and 0 <= q < self.n for q in qubits):
            raise ValueError(f"bad qubit choice {qubits} for {self.n} qubits")

    def gate(self, q, m00, m01, m10, m11):
        """Apply the 2x2 matrix [[m00, m01], [m10, m11]] to qubit q."""
        self._check(q)
        amp, s = self.amp, 1 << q
        for base in range(0, len(amp), 2 * s):
            for i in range(base, base + s):
                a0, a1 = amp[i], amp[i + s]
                amp[i] = m00 * a0 + m01 * a1
                amp[i + s] = m10 * a0 + m11 * a1
        return self

    def h(self, q):
        return self.gate(q, _R2, _R2, _R2, -_R2)

    def x(self, q):
        return self.gate(q, 0, 1, 1, 0)

    def z(self, q):
        return self.gate(q, 1, 0, 0, -1)

    def phase(self, q, theta):
        return self.gate(q, 1, 0, 0, cmath.exp(1j * theta))

    def cphase(self, a, b, theta):
        """Multiply the amplitude by e^(i theta) wherever qubits a and b are both 1."""
        self._check(a, b)
        amp, ph = self.amp, cmath.exp(1j * theta)
        hi, lo = 1 << max(a, b), 1 << min(a, b)
        for start in range(hi, len(amp), 2 * hi):
            for i in range(start, start + hi):
                if i & lo:
                    amp[i] *= ph
        return self

    def cx(self, control, target):
        self._check(control, target)
        amp, c, t = self.amp, 1 << control, 1 << target
        for i in range(len(amp)):
            if i & c and not i & t:
                amp[i], amp[i | t] = amp[i | t], amp[i]
        return self

    def swap(self, a, b):
        self._check(a, b)
        amp, ma, mb = self.amp, 1 << a, 1 << b
        for i in range(len(amp)):
            if i & ma and not i & mb:
                j = i ^ ma ^ mb
                amp[i], amp[j] = amp[j], amp[i]
        return self

    def mcz(self, qubits):
        """Multi-controlled Z: flip the sign wherever every listed qubit is 1."""
        self._check(*qubits)
        mask = sum(1 << q for q in qubits)
        amp = self.amp
        for i in range(mask, len(amp)):
            if i & mask == mask:
                amp[i] = -amp[i]
        return self

    def permute(self, lo, width, f, control=None):
        """Apply a reversible classical function to the register of `width` qubits starting
        at qubit `lo`: |y> becomes |f(y)>. With `control`, only where that qubit is 1.
        f must be a bijection on range(2**width)."""
        self._check(*range(lo, lo + width), *([] if control is None else [control]))
        size = 1 << width
        table = [f(y) for y in range(size)]
        if sorted(table) != list(range(size)):
            raise ValueError("f is not a bijection on the register, so it is not a quantum gate")
        amp, mask = self.amp, size - 1
        new = [0j] * len(amp)
        cbit = 0 if control is None else 1 << control
        for i, a in enumerate(amp):
            if a and (not cbit or i & cbit):
                y = (i >> lo) & mask
                new[i ^ ((y ^ table[y]) << lo)] = a
            elif a:
                new[i] = a
        self.amp = new
        return self

    def probabilities(self, lo=0, width=None):
        """Measurement probabilities of the register [lo, lo + width), other qubits traced out."""
        width = self.n - lo if width is None else width
        self._check(*range(lo, lo + width))
        out, mask = [0.0] * (1 << width), (1 << width) - 1
        for i, a in enumerate(self.amp):
            if a:
                out[(i >> lo) & mask] += a.real * a.real + a.imag * a.imag
        return out

    def norm(self):
        return math.sqrt(sum(a.real * a.real + a.imag * a.imag for a in self.amp))


def qft(state, lo, width, inverse=False):
    """Quantum Fourier transform on the register [lo, lo + width), built from Hadamard,
    controlled-phase and swap gates: |x> becomes sum over y of e^(2 pi i x y / 2^width) |y>."""
    qubits = list(range(lo, lo + width))
    sign = -1.0 if inverse else 1.0
    ops = []
    for j in reversed(range(width)):
        ops.append(("h", qubits[j]))
        for k in reversed(range(j)):
            ops.append(("cp", qubits[k], qubits[j], sign * math.pi / (1 << (j - k))))
    ops += [("swap", qubits[i], qubits[width - 1 - i]) for i in range(width // 2)]
    for op in (reversed(ops) if inverse else ops):
        if op[0] == "h":
            state.h(op[1])
        elif op[0] == "cp":
            state.cphase(op[1], op[2], op[3])
        else:
            state.swap(op[1], op[2])
    return state


# ---- Shor ----------------------------------------------------------------------

def order_distribution(a, N, t=None):
    """Run the order-finding circuit for a mod N and return the exact probability of each
    outcome of the t-qubit counting register.

    Circuit: Hadamards on the counting register, the work register set to |1>, one
    controlled multiplication by a^(2^k) mod N per counting qubit, then the inverse QFT.
    """
    if N < 3 or not 1 < a < N or math.gcd(a, N) != 1:
        raise ValueError("need 1 < a < N with gcd(a, N) = 1")
    n = N.bit_length()
    t = 2 * n if t is None else t
    s = State(t + n)
    for qb in range(t):
        s.h(qb)
    s.x(t)                                                  # work register = |1>
    for k in range(t):
        m = pow(a, 1 << k, N)
        s.permute(t, n, lambda y, m=m: y * m % N if y < N else y, control=k)
    qft(s, 0, t, inverse=True)
    return s.probabilities(0, t)


def _order_from_measurement(c, t, a, N):
    """Classical post-processing: c / 2^t is close to k / r. Recover r by continued fractions."""
    if c == 0:
        return None
    d = Fraction(c, 1 << t).limit_denominator(N - 1).denominator
    for r in range(d, N, d):                               # d can be r divided by a common factor with k
        if pow(a, r, N) == 1:
            return r
    return None


def find_order(a, N, rng=None, t=None, max_shots=30):
    """Multiplicative order of a mod N from simulated measurements. Returns (r, shots, last_outcome)."""
    rng = rng or random.Random()
    probs = order_distribution(a, N, t)
    tt = (len(probs) - 1).bit_length()
    for shot in range(1, max_shots + 1):
        c = rng.choices(range(len(probs)), probs)[0]
        r = _order_from_measurement(c, tt, a, N)
        if r is not None:
            return r, shot, c
    raise RuntimeError("order finding kept failing, which should be very unlikely")


def _perfect_power(N):
    for k in range(2, N.bit_length() + 1):
        b = round(N ** (1 / k))
        for c in (b - 1, b, b + 1):
            if c > 1 and c ** k == N:
                return c
    return None


def shor(N, seed=None, max_attempts=50):
    """Factor N with Shor's algorithm on the simulator. Returns a dict describing the run.

    Even numbers and perfect powers are handled classically, as in the algorithm proper.
    Raises ValueError for primes and for N too large to simulate (3 * bit_length qubits).
    """
    if N < 4:
        raise ValueError("N must be a composite number of at least 4")
    if N % 2 == 0:
        return {"N": N, "factors": (2, N // 2), "method": "even number, no quantum step"}
    if all(N % d for d in range(3, math.isqrt(N) + 1, 2)):
        raise ValueError(f"{N} is prime")
    root = _perfect_power(N)
    if root:
        return {"N": N, "factors": (root, N // root), "method": "perfect power, no quantum step"}
    n = N.bit_length()
    if 3 * n > MAX_QUBITS:
        raise ValueError(f"{N} needs {3 * n} qubits; this simulator stops at {MAX_QUBITS}")
    rng = random.Random(seed)
    tried = []
    for attempt in range(1, max_attempts + 1):
        a = rng.choice([x for x in range(2, N - 1) if math.gcd(x, N) == 1])
        r, shots, c = find_order(a, N, rng)
        tried.append((a, r))
        if r % 2 == 0 and pow(a, r // 2, N) != N - 1:
            p = math.gcd(pow(a, r // 2, N) - 1, N)
            if 1 < p < N:
                return {"N": N, "factors": tuple(sorted((p, N // p))), "method": "order finding", "a": a,
                        "order": r, "measured": c, "counting_qubits": 2 * n, "qubits": 3 * n,
                        "shots": shots, "attempts": attempt, "tried": tried}
    raise RuntimeError("no factor found, which should be very unlikely")


# ---- Grover --------------------------------------------------------------------

def grover_success_probability(n, marked_count, iterations):
    """Closed form: sin^2((2k + 1) theta) with sin(theta) = sqrt(M / N)."""
    theta = math.asin(math.sqrt(marked_count / (1 << n)))
    return math.sin((2 * iterations + 1) * theta) ** 2


def grover(n, marked, iterations=None):
    """Grover search over 2**n items for the indices in `marked`.

    Returns (probabilities, iterations). The oracle flips the sign of the marked states.
    The diffusion step is built from gates: Hadamards, X gates and one multi-controlled Z.
    """
    marked = sorted(set(marked))
    size = 1 << n
    if not marked or not all(0 <= m < size for m in marked):
        raise ValueError("marked items must be indices below 2**n, and there must be at least one")
    if iterations is None:
        iterations = int(math.pi / (4 * math.asin(math.sqrt(len(marked) / size))))
    s = State(n)
    qubits = list(range(n))
    for q in qubits:
        s.h(q)
    for _ in range(iterations):
        for m in marked:                                    # oracle
            s.amp[m] = -s.amp[m]
        for q in qubits:                                    # diffusion: reflect about the mean
            s.h(q)
        for q in qubits:
            s.x(q)
        s.mcz(qubits)
        for q in qubits:
            s.x(q)
        for q in qubits:
            s.h(q)
    return s.probabilities(), iterations


# ---- command line --------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(prog="qsim.py", description="Run Shor's or Grover's algorithm on a simulated quantum computer.")
    sub = p.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("shor", help="factor a small composite number")
    ps.add_argument("N", type=int)
    ps.add_argument("--seed", type=int, default=None)
    pg = sub.add_parser("grover", help="search 2**n items for marked ones")
    pg.add_argument("n", type=int, help="number of qubits")
    pg.add_argument("--marked", type=int, nargs="+", required=True, help="indices to mark")
    pg.add_argument("--iterations", type=int, default=None)
    a = p.parse_args(argv)
    try:
        if a.cmd == "shor":
            r = shor(a.N, a.seed)
            if "a" in r:
                t = r["counting_qubits"]
                print(f"N = {r['N']}: {r['qubits']} qubits ({t} counting, {r['qubits'] - t} work), "
                      f"{1 << r['qubits']:,} amplitudes")
                for base, order in r["tried"][:-1]:
                    print(f"  a = {base}: order {order} gives no factor, try again")
                frac = Fraction(r["measured"], 1 << t)
                print(f"  a = {r['a']}: measured {r['measured']} of {1 << t}, so the phase is about "
                      f"{frac.limit_denominator(r['N'] - 1)}, order r = {r['order']}")
                print(f"  gcd({r['a']}^{r['order'] // 2} - 1, {r['N']}) = {r['factors'][0]}")
            print(f"{r['N']} = {r['factors'][0]} x {r['factors'][1]}  ({r['method']})")
        else:
            probs, k = grover(a.n, a.marked, a.iterations)
            hit = sum(probs[m] for m in set(a.marked))
            size = 1 << a.n
            print(f"{a.n} qubits, {size:,} items, {len(set(a.marked))} marked, {k} Grover iterations")
            print(f"  chance a measurement lands on a marked item: {hit:.6f}")
            print(f"  theory sin^2((2k+1)theta):                   {grover_success_probability(a.n, len(set(a.marked)), k):.6f}")
            print(f"  a classical search would need about {size // (2 * len(set(a.marked))):,} tries on average")
    except ValueError as e:
        p.error(str(e))
    return 0


if __name__ == "__main__":
    sys.exit(main())
