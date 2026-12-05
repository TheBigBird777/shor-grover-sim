"""Tests for shor-grover-sim. Standard library only; runs offline.

    python3 -m unittest discover -s tests -v

Set QSIM_SLOW=1 to also factor 33 and 35 (18 qubits, about a minute in total).

Each part of the simulator is checked against something computed a different way:
gates against explicit matrices, the QFT against the discrete Fourier transform,
Shor's measurement statistics against the textbook sum, Grover against its closed form.
"""
import cmath
import math
import os
import random
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import qsim  # noqa: E402
from qsim import State, qft  # noqa: E402

SLOW = os.environ.get("QSIM_SLOW") == "1"


def random_state(n, seed):
    r = random.Random(seed)
    v = [complex(r.gauss(0, 1), r.gauss(0, 1)) for _ in range(1 << n)]
    norm = math.sqrt(sum(abs(a) ** 2 for a in v))
    s = State(n)
    s.amp = [a / norm for a in v]
    return s


def close(u, v, tol=1e-9):
    return len(u) == len(v) and all(abs(a - b) < tol for a, b in zip(u, v))


def multiplicative_order(a, N):
    r, x = 1, a % N
    while x != 1:
        x, r = x * a % N, r + 1
    return r


class Gates(unittest.TestCase):
    def test_single_qubit_gates_match_their_matrices(self):
        # Independent reference: out[i] = sum over j of M[bit(i)][bit(j)] * in[j], other bits equal.
        mats = {"h": [[qsim._R2, qsim._R2], [qsim._R2, -qsim._R2]], "x": [[0, 1], [1, 0]], "z": [[1, 0], [0, -1]]}
        for n in (1, 3, 4):
            for q in range(n):
                for name, m in mats.items():
                    s = random_state(n, 10 * n + q)
                    before = list(s.amp)
                    getattr(s, name)(q)
                    want = [sum(m[(i >> q) & 1][b] * before[(i & ~(1 << q)) | (b << q)] for b in (0, 1))
                            for i in range(1 << n)]
                    self.assertTrue(close(s.amp, want), (name, n, q))

    def test_phase_and_controlled_phase(self):
        s = random_state(4, 1)
        before = list(s.amp)
        s.phase(2, 0.7).cphase(0, 3, 1.1).cphase(3, 1, -0.4)
        for i, a in enumerate(before):
            ang = 0.7 * ((i >> 2) & 1) + 1.1 * (i & 1) * ((i >> 3) & 1) - 0.4 * ((i >> 1) & 1) * ((i >> 3) & 1)
            self.assertAlmostEqual(abs(s.amp[i] - a * cmath.exp(1j * ang)), 0, places=12)

    def test_cx_swap_and_mcz_on_basis_states(self):
        for i in range(16):
            s = State(4)
            s.amp[0], s.amp[i] = 0j, 1 + 0j
            s.cx(1, 3)
            self.assertEqual(s.amp.index(1 + 0j), i ^ (8 if i & 2 else 0))
            s = State(4)
            s.amp[0], s.amp[i] = 0j, 1 + 0j
            s.swap(0, 2)
            self.assertEqual(s.amp.index(1 + 0j), (i & 0b1010) | ((i & 1) << 2) | ((i >> 2) & 1))
            s = State(4)
            s.amp[0], s.amp[i] = 0j, 1 + 0j
            s.mcz([0, 1, 3])
            self.assertEqual(s.amp[i], -1 if i & 0b1011 == 0b1011 else 1)

    def test_bell_and_ghz_states(self):
        s = State(2).h(0).cx(0, 1)
        self.assertTrue(close(s.probabilities(), [0.5, 0, 0, 0.5]))
        g = State(5).h(0)
        for q in range(1, 5):
            g.cx(0, q)
        p = g.probabilities()
        self.assertAlmostEqual(p[0], 0.5)
        self.assertAlmostEqual(p[31], 0.5)
        self.assertTrue(close(g.probabilities(2, 2), [0.5, 0, 0, 0.5]))       # a two-qubit slice

    def test_gates_are_unitary_and_self_inverse_where_they_should_be(self):
        s = random_state(6, 3)
        before = list(s.amp)
        r = random.Random(4)
        for _ in range(200):
            a, b = r.sample(range(6), 2)
            r.choice([lambda: s.h(a), lambda: s.x(a), lambda: s.z(a), lambda: s.phase(a, r.random()),
                      lambda: s.cphase(a, b, r.random()), lambda: s.cx(a, b), lambda: s.swap(a, b),
                      lambda: s.mcz([a, b])])()
        self.assertAlmostEqual(s.norm(), 1.0, places=9)
        s.amp = list(before)
        s.h(2).h(2).x(4).x(4).cx(1, 5).cx(1, 5).swap(0, 3).swap(0, 3).mcz([0, 1, 2]).mcz([0, 1, 2])
        self.assertTrue(close(s.amp, before))

    def test_permute_moves_amplitudes_and_respects_the_control(self):
        s = random_state(5, 5)
        before = list(s.amp)
        s.permute(1, 3, lambda y: (y + 3) % 8)                                  # add 3 on qubits 1..3
        for i, a in enumerate(before):
            y = (i >> 1) & 7
            self.assertEqual(s.amp[(i & 0b10001) | (((y + 3) % 8) << 1)], a)
        s.amp = list(before)
        s.permute(1, 3, lambda y: y ^ 5, control=4)
        for i, a in enumerate(before):
            self.assertEqual(s.amp[i ^ (0b1010 if i & 16 else 0)], a)

    def test_bad_arguments(self):
        s = State(3)
        with self.assertRaises(ValueError):
            s.permute(0, 2, lambda y: 0)                                         # not reversible
        for bad in (lambda: s.h(3), lambda: s.h(-1), lambda: s.cx(1, 1), lambda: s.mcz([0, 0]),
                    lambda: s.permute(1, 2, lambda y: y, control=2), lambda: State(0),
                    lambda: State(qsim.MAX_QUBITS + 1), lambda: s.probabilities(2, 2)):
            with self.assertRaises(ValueError):
                bad()


class FourierTransform(unittest.TestCase):
    def test_qft_equals_the_discrete_fourier_transform(self):
        for n in range(1, 7):
            size = 1 << n
            for x in (range(size) if n <= 4 else random.Random(n).sample(range(size), 6)):
                s = State(n)
                s.amp[0], s.amp[x] = 0j, 1 + 0j
                qft(s, 0, n)
                want = [cmath.exp(2j * math.pi * x * y / size) / math.sqrt(size) for y in range(size)]
                self.assertTrue(close(s.amp, want), (n, x))

    def test_qft_on_a_random_state_and_its_inverse(self):
        n, size = 5, 32
        s = random_state(n, 6)
        before = list(s.amp)
        qft(s, 0, n)
        want = [sum(before[x] * cmath.exp(2j * math.pi * x * y / size) for x in range(size)) / math.sqrt(size)
                for y in range(size)]
        self.assertTrue(close(s.amp, want))
        qft(s, 0, n, inverse=True)
        self.assertTrue(close(s.amp, before))

    def test_qft_on_a_register_inside_a_larger_state(self):
        s = random_state(6, 7)
        before = list(s.amp)
        qft(s, 2, 3)
        for rest in range(8):                                                   # qubits 0, 1 and 5 are untouched
            lo, hi = rest & 3, rest >> 2
            idx = [lo | (y << 2) | (hi << 5) for y in range(8)]
            want = [sum(before[idx[x]] * cmath.exp(2j * math.pi * x * y / 8) for x in range(8)) / math.sqrt(8)
                    for y in range(8)]
            self.assertTrue(close([s.amp[i] for i in idx], want))


class Shor(unittest.TestCase):
    @staticmethod
    def textbook_distribution(a, N, t):
        """P(c) from the definition: group x by the value of a^x mod N, Fourier-sum each group."""
        size, r = 1 << t, multiplicative_order(a, N)
        probs = []
        for c in range(size):
            total = 0.0
            for start in range(r):
                amp = sum(cmath.exp(-2j * math.pi * x * c / size) for x in range(start, size, r))
                total += abs(amp) ** 2
            probs.append(total / size ** 2)
        return probs

    def test_measurement_statistics_match_the_textbook_sum(self):
        for a, N, t in ((7, 15, 8), (2, 15, 6), (14, 15, 5), (2, 21, 7), (5, 21, 8), (20, 21, 6)):
            got = qsim.order_distribution(a, N, t)
            self.assertAlmostEqual(sum(got), 1.0, places=9)
            self.assertTrue(close(got, self.textbook_distribution(a, N, t), 1e-9), (a, N, t))

    def test_power_of_two_orders_give_exact_peaks(self):
        probs = qsim.order_distribution(7, 15)                                  # order 4, 8 counting qubits
        self.assertEqual(len(probs), 256)
        for c, p in enumerate(probs):
            self.assertAlmostEqual(p, 0.25 if c % 64 == 0 else 0.0, places=9)

    def test_order_finding_for_every_base(self):
        rng = random.Random(21)
        for N in (15, 21):
            for a in range(2, N - 1):
                if math.gcd(a, N) == 1:
                    r, shots, c = qsim.find_order(a, N, rng)
                    self.assertEqual(r, multiplicative_order(a, N), (a, N))
                    self.assertLessEqual(shots, 30)

    def test_post_processing(self):
        self.assertIsNone(qsim._order_from_measurement(0, 8, 7, 15))            # outcome 0 says nothing
        self.assertEqual(qsim._order_from_measurement(64, 8, 7, 15), 4)         # 64/256 = 1/4
        self.assertEqual(qsim._order_from_measurement(192, 8, 7, 15), 4)        # 3/4
        self.assertEqual(qsim._order_from_measurement(128, 8, 7, 15), 4)        # 1/2: denominator 2, order is 4
        self.assertEqual(qsim._order_from_measurement(171, 10, 2, 21), 6)       # 171/1024 is close to 1/6

    def test_factoring(self):
        for seed in range(12):
            self.assertEqual(qsim.shor(15, seed)["factors"], (3, 5))
        for seed in range(4):
            r = qsim.shor(21, seed)
            self.assertEqual(r["factors"], (3, 7))
            self.assertEqual(r["qubits"], 15)
            self.assertEqual(pow(r["a"], r["order"], 21), 1)

    def test_unlucky_bases_are_retried(self):
        # For 21 the bases 4 and 16 have odd order, and 5 and 17 give a^(r/2) = -1. None yields a factor.
        unlucky = []
        for a in range(2, 20):
            if math.gcd(a, 21) == 1:
                r = multiplicative_order(a, 21)
                if r % 2 or pow(a, r // 2, 21) == 20:
                    unlucky.append(a)
        self.assertEqual(unlucky, [4, 5, 16, 17])
        runs = (qsim.shor(21, seed) for seed in range(40))
        retried = next(r for r in runs if len(r["tried"]) > 1)                  # 4 in 10 bases are unlucky
        self.assertEqual(retried["factors"], (3, 7))
        self.assertTrue(all(a in unlucky for a, _ in retried["tried"][:-1]))

    @unittest.skipUnless(SLOW, "set QSIM_SLOW=1 (18 qubits)")
    def test_factoring_18_qubits(self):
        self.assertEqual(qsim.shor(33, 1)["factors"], (3, 11))
        self.assertEqual(qsim.shor(35, 1)["factors"], (5, 7))

    def test_classical_shortcuts_and_errors(self):
        self.assertEqual(qsim.shor(22)["factors"], (2, 11))
        self.assertEqual(qsim.shor(25)["factors"], (5, 5))
        self.assertEqual(qsim.shor(27)["factors"], (3, 9))
        for bad in (0, 1, 3, 13, 61, 2 ** 13 - 1):                              # too small or prime
            with self.assertRaises(ValueError):
                qsim.shor(bad)
        with self.assertRaises(ValueError):
            qsim.shor(11 * 23)                                                  # 253 needs 24 qubits
        for a, N in ((1, 15), (15, 15), (3, 15), (2, 2)):
            with self.assertRaises(ValueError):
                qsim.order_distribution(a, N)


class Grover(unittest.TestCase):
    def test_success_probability_matches_the_closed_form(self):
        r = random.Random(8)
        for n in range(2, 10):
            for count in (1, 2, 3):
                marked = r.sample(range(1 << n), count)
                for k in (0, 1, 2, None):
                    probs, used = qsim.grover(n, marked, k)
                    hit = sum(probs[m] for m in marked)
                    self.assertAlmostEqual(hit, qsim.grover_success_probability(n, count, used), places=9)
                    self.assertAlmostEqual(sum(probs), 1.0, places=9)
                    self.assertAlmostEqual(min(probs[m] for m in marked), max(probs[m] for m in marked), places=9)

    def test_square_root_scaling(self):
        for n, want in ((4, 3), (6, 6), (8, 12), (10, 25)):                      # floor(pi/4 * sqrt(N))
            probs, k = qsim.grover(n, [5])
            self.assertEqual(k, want)
            self.assertGreater(probs[5], 0.94)

    def test_a_quarter_marked_is_found_in_one_step(self):
        probs, k = qsim.grover(4, [1, 6, 11, 12])
        self.assertEqual(k, 1)
        self.assertAlmostEqual(sum(probs[m] for m in (1, 6, 11, 12)), 1.0, places=9)

    def test_too_many_iterations_makes_it_worse(self):
        best, k = qsim.grover(6, [40])
        over, _ = qsim.grover(6, [40], 2 * k)
        self.assertGreater(best[40], 0.99)
        self.assertLess(over[40], 0.1)

    def test_diffusion_is_reflection_about_the_mean(self):
        s = random_state(5, 9)
        before = list(s.amp)
        for q in range(5):
            s.h(q)
        for q in range(5):
            s.x(q)
        s.mcz(list(range(5)))
        for q in range(5):
            s.x(q)
        for q in range(5):
            s.h(q)
        mean = sum(before) / 32
        self.assertTrue(close(s.amp, [a - 2 * mean for a in before]))            # equals -(2|s><s| - 1), a global sign

    def test_bad_arguments(self):
        for n, marked in ((3, []), (3, [8]), (3, [-1])):
            with self.assertRaises(ValueError):
                qsim.grover(n, marked)


class CommandLine(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, os.path.join(ROOT, "qsim.py"), *args], capture_output=True, text=True)

    def test_shor(self):
        r = self.run_cli("shor", "15", "--seed", "1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("15 = 3 x 5", r.stdout)
        self.assertIn("12 qubits", r.stdout)
        self.assertEqual(self.run_cli("shor", "13").returncode, 2)

    def test_grover(self):
        r = self.run_cli("grover", "8", "--marked", "200")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("12 Grover iterations", r.stdout)
        self.assertEqual(self.run_cli("grover", "3", "--marked", "9").returncode, 2)


if __name__ == "__main__":
    unittest.main()
