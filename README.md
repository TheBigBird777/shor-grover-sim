# shor-grover-sim

The two quantum algorithms that post-quantum cryptography exists to answer, running on a simulator small enough to read in one sitting.

- **Shor's algorithm** factors a number by finding a period. That breaks RSA, and the same idea breaks Diffie-Hellman and elliptic curves.
- **Grover's algorithm** searches N items in about the square root of N steps. That is why AES and SHA-2 need a size margin, not a replacement.

One file of pure Python. Standard library only. Python 3.10 or newer.

```
$ python3 qsim.py shor 21 --seed 9
N = 21: 15 qubits (10 counting, 5 work), 32,768 amplitudes
  a = 16: order 3 gives no factor, try again
  a = 10: measured 853 of 1024, so the phase is about 5/6, order r = 6
  gcd(10^3 - 1, 21) = 3
21 = 3 x 7  (order finding)

$ python3 qsim.py grover 10 --marked 613
10 qubits, 1,024 items, 1 marked, 25 Grover iterations
  chance a measurement lands on a marked item: 0.999461
  theory sin^2((2k+1)theta):                   0.999461
  a classical search would need about 512 tries on average
```

## What you are looking at

A quantum computer with n qubits is described by 2^n complex numbers, one per bit pattern. The simulator keeps that list and changes it gate by gate. Nothing is approximated.

**Shor, step by step** (`order_distribution` and `shor` in `qsim.py`):

1. Pick a random `a` with no factor in common with N.
2. Put a counting register into every value x at once (Hadamard gates), and compute a^x mod N into a second register, one controlled multiplication per counting qubit.
3. Apply the inverse quantum Fourier transform to the counting register and measure it. The result is close to a multiple of 2^t / r, where r is the period of a^x mod N.
4. Recover r with continued fractions. If r is even and a^(r/2) is not -1 mod N, then gcd(a^(r/2) - 1, N) is a factor. Otherwise pick another `a`.

**Grover, step by step** (`grover`): start in an even mix of all items, then repeat two reflections: flip the sign of the marked items, and reflect every amplitude about the mean. After about (pi/4) * sqrt(N/M) rounds, a measurement lands on a marked item with probability sin^2((2k+1) * theta). Run too long and the probability falls again; the tests show that too.

## What this means for cryptography

| Scheme | Quantum attack | Result |
|---|---|---|
| RSA | Shor, period of a^x mod N | Broken at any key size a large quantum computer can hold |
| Diffie-Hellman, ECDH, ECDSA, EdDSA | Shor, discrete logarithm | Broken the same way |
| AES, SHA-2, SHA-3 | Grover | At most a square-root speed-up, and Grover runs as one long serial computation that does not split well across machines |
| ML-KEM, ML-DSA, SLH-DSA (FIPS 203, 204, 205) | No known quantum speed-up of this kind | The replacements |

This simulator factors 21 with 15 qubits. Published estimates for factoring a 2048-bit RSA modulus on real, noisy hardware: about 20 million physical qubits and 8 hours (Gidney and Ekera, 2019), revised to under one million physical qubits and under a week (Gidney, 2025). The gap between 15 perfect simulated qubits and a million error-corrected ones is the engineering problem. NIST's transition plan (IR 8547, final October 2026) does not wait for it: quantum-vulnerable signature and key-establishment schemes are deprecated after 2030 and disallowed after 2035. For symmetric algorithms the same report says NIST "does not expect to need to transition away from these standards as part of the PQC migration."

## Use

```
python3 qsim.py shor N [--seed S]                 # N composite, up to 127
python3 qsim.py grover n --marked I [I ...] [--iterations K]
```

Factoring N takes 3 * bit_length(N) qubits: 12 for 15, 15 for 21, 18 for 35 (about a second), 21 for 91 or 119 (about 12 seconds).

```python
from qsim import State, qft, shor, grover, order_distribution

State(2).h(0).cx(0, 1).probabilities()        # Bell state: [0.5, 0, 0, 0.5] up to rounding

probs = order_distribution(7, 15)             # exact measurement statistics of the period-finding circuit
[c for c, p in enumerate(probs) if p > 0.01]  # [0, 64, 128, 192]: multiples of 256 / 4, so the period is 4

shor(21, seed=9)["factors"]                   # (3, 7)
probs, k = grover(10, [613])                  # k = 25 iterations, probs[613] is about 0.9995
```

Gates on `State`: `h`, `x`, `z`, `phase`, `cphase`, `cx`, `swap`, `mcz` (multi-controlled Z), `gate` (any 2x2 matrix), and `permute` (a reversible classical function on a register, optionally controlled). `qft(state, lo, width, inverse=False)` is built from `h`, `cphase` and `swap`.

## Tests

```
python3 -m unittest discover -s tests -v
```

26 tests (25 by default, about 3 seconds, offline). Each part is checked against something computed a different way:

- **Gates** against their matrices, applied by an independent formula, on random states.
- **The QFT** against the discrete Fourier transform, for every basis state up to 4 qubits, sampled ones up to 6, random states, and a register in the middle of a larger state.
- **Shor's measurement statistics** against the textbook sum over x, for six (a, N, register size) cases, including periods that do not divide the register size.
- **Order finding** against a brute-force loop, for every usable base mod 15 and mod 21.
- **Factoring** 15 and 21 over many seeds, including runs where the first base is unlucky and the algorithm retries.
- **Grover** against sin^2((2k+1) * theta) for 2 to 9 qubits, 1 to 3 marked items and four iteration counts, plus the square-root iteration counts, the one-step case when a quarter of the items are marked, and over-rotation.
- **Errors**: bad qubit indices, a function that is not reversible, primes, numbers too large to simulate.

`QSIM_SLOW=1` adds 33 and 35 at 18 qubits (about 4 more seconds). Seven bugs were planted on purpose during development (a wrong rotation angle, a broken Hadamard, wrong powers in the modular exponentiation, missing QFT swaps, a short multi-controlled Z, no continued fractions, a reversed CNOT). Each one turned the suite red.

## Honest limits

- **The modular multiplication is one reversible step per counting qubit, not a gate-level circuit.** On real hardware that arithmetic is most of the cost: billions of gates for RSA-2048. Everything else in Shor's circuit (Hadamards, controls, the QFT) is built from one- and two-qubit gates.
- **Grover's oracle is a direct sign flip.** A real oracle is a reversible circuit that computes the thing being searched, such as an AES encryption. The diffusion step is built from gates.
- **No noise and no error correction.** These are perfect qubits. Real ones are not, which is where the million-qubit estimates come from.
- **22 qubits at most.** Each added qubit doubles the memory and the time. That limit is the reason quantum computers are interesting, not a flaw to fix.
- **Measurement is sampling** from the exact probabilities.
- This is for learning. For circuits, noise models and hardware, use Qiskit or Cirq.

## References

- P. Shor, [Polynomial-Time Algorithms for Prime Factorization and Discrete Logarithms on a Quantum Computer](https://arxiv.org/abs/quant-ph/9508027)
- L. Grover, [A fast quantum mechanical algorithm for database search](https://arxiv.org/abs/quant-ph/9605043)
- C. Gidney and M. Ekera, [How to factor 2048 bit RSA integers in 8 hours using 20 million noisy qubits](https://arxiv.org/abs/1905.09749)
- C. Gidney, [How to factor 2048 bit RSA integers with less than a million noisy qubits](https://arxiv.org/abs/2505.15917)
- NIST IR 8547, [Transition to Post-Quantum Cryptography Standards](https://csrc.nist.gov/pubs/ir/8547/final)

## License

MIT. See LICENSE.

## Support

If this project saved you time, you can support its development on Ko-fi: https://ko-fi.com/shirebound
