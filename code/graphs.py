"""Graph families used in the paper (node order: a_0, b_0, a_1, b_1, ..., a_{n-1}).
a_i = (R_i, S_i) real-vs-synthetic node, b_i = (R_i, R_{i+1}) transition node; m = 2n - 1."""
import numpy as np


def line_graph_adj(n, kind="line"):
    """kind='line': true line graph of the comb graph C_n (a_i~b_{i-1}, a_i~b_i, b_{i-1}~b_i);
    kind='chain': its Hamiltonian path a_0-b_0-a_1-...; kind='none': no edges."""
    m = 2 * n - 1
    A = np.zeros((m, m))
    if kind == "none":
        return A
    for v in range(m - 1):
        A[v, v + 1] = A[v + 1, v] = 1
    if kind == "line":
        for i in range(n - 2):  # b_i = 2i+1, b_{i+1} = 2i+3
            A[2 * i + 1, 2 * i + 3] = A[2 * i + 3, 2 * i + 1] = 1
    return A


def gcn_norm(A):
    At = A + np.eye(len(A))
    d = At.sum(1)
    return At / np.sqrt(np.outer(d, d))


def line_graph_spectrum(n):
    """Closed form of Theorem 1 (adjacency spectrum of L(C_n))."""
    q = 2 - 2 * np.cos(np.pi * np.arange(n) / n)
    plus = (q + np.sqrt(q ** 2 + 4)) / 2 - 1
    minus = (q[1:] - np.sqrt(q[1:] ** 2 + 4)) / 2 - 1
    return np.sort(np.r_[plus, minus])
