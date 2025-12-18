"""Grover first-move implementation for Tic-Tac-Toe.

Provides `grover_first_move(board, player_id, ...)` which uses Qiskit
to amplify a small set of classically-marked moves and returns the chosen move.

If Qiskit/Aer is not available this module raises ImportError from
`grover_first_move` so callers can fall back to a classical routine.
"""
from math import ceil, log2, sqrt, pi
import os
import sys
import numpy as np

# allow importing ai from the package folder
_here = os.path.dirname(__file__)
pkg_dir = os.path.join(_here)
if pkg_dir not in sys.path:
    sys.path.insert(0, pkg_dir)

import ai

# Robust qiskit imports
QuantumCircuit = None
Operator = None
transpile = None
execute = None
AerBackend = None
try:
    from qiskit import QuantumCircuit, transpile, execute
    from qiskit.quantum_info import Operator
    try:
        # preferred: Aer available at top-level
        from qiskit import Aer as _Aer
        AerBackend = _Aer
    except Exception:
        try:
            # fallback to AerSimulator class
            from qiskit.providers.aer import AerSimulator

            class _AerShim:
                @staticmethod
                def get_backend(name=None):
                    return AerSimulator()

            AerBackend = _AerShim
        except Exception:
            AerBackend = None
except Exception:
    QuantumCircuit = None
    Operator = None
    AerBackend = None


def _select_marked_moves(board, player_id, top_k=3):
    """Return a list of up to `top_k` move indices to mark (classical heuristic)."""
    legal = ai.get_valid_moves(board)
    if not legal:
        return []
    scored = []
    for m in legal:
        board[m] = player_id
        sc = ai.evaluate_board_heuristic(board, player_id)
        board[m] = ' '
        scored.append((sc, m))
    scored.sort(reverse=True)
    return [m for _, m in scored[:min(top_k, len(scored))]]


def grover_first_move(board, player_id, top_k=3, shots=1024, debug=False):
    """Use Grover's algorithm (simulated) to pick a first move.

    - Marks `top_k` classically-favored moves and amplifies them.
    - Returns the chosen move index and applies it to `board`.

    Raises ImportError if Qiskit/Aer is not available.
    """
    if QuantumCircuit is None or Operator is None or AerBackend is None:
        raise ImportError("Qiskit not available. Install qiskit and qiskit-aer to use grover_first_move.")

    n_positions = len(board)
    n_qubits = int(ceil(log2(n_positions)))
    N = 2 ** n_qubits

    marked = _select_marked_moves(board, player_id, top_k=top_k)
    if debug:
        print(f"[Grover] marked(classical)={marked}")

    # build oracle diagonal: -1 for marked, +1 otherwise
    diag = np.ones(N, dtype=complex)
    for m in marked:
        if 0 <= m < N:
            diag[m] = -1.0

    # diffusion operator
    s = np.ones((N,), dtype=complex) / sqrt(N)
    D = 2.0 * np.outer(s, s.conjugate()) - np.eye(N, dtype=complex)

    M = max(1, len(marked))
    r = int(max(1, round((pi / 4.0) * sqrt(N / M))))
    if debug:
        print(f"[Grover] n_qubits={n_qubits} N={N} M={M} iterations={r}")

    qc = QuantumCircuit(n_qubits, n_qubits)
    for q in range(n_qubits):
        qc.h(q)

    oracle = Operator(np.diag(diag))
    diffusion = Operator(D)

    for _ in range(r):
        qc.unitary(oracle, list(range(n_qubits)))
        qc.unitary(diffusion, list(range(n_qubits)))

    qc.measure(range(n_qubits), range(n_qubits))

    backend = AerBackend.get_backend('qasm_simulator')
    qc_t = transpile(qc, backend=backend)
    job = execute(qc_t, backend=backend, shots=shots)
    result = job.result()
    counts = result.get_counts()

    # pick most frequent legal index
    sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    chosen = None
    for bitstr, _ in sorted_counts:
        rev = bitstr[::-1]
        idx = int(rev, 2)
        if 0 <= idx < n_positions and board[idx] == ' ':
            chosen = idx
            break

    if chosen is None:
        # fallback to best classical
        chosen = marked[0] if marked else ai.get_valid_moves(board)[0]

    board[chosen] = player_id
    if debug:
        print(f"[Grover] chosen={chosen}")
    return chosen


if __name__ == '__main__':
    # simple local demo when running quantum.py directly
    board = [' '] * 25
    try:
        move = grover_first_move(board, 'X', top_k=3, shots=1024, debug=True)
        print('Grover chose move', move)
    except ImportError as e:
        print('Grover unavailable:', e)