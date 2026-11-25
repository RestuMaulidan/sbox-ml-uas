"""
metrics.py — Fungsi penilai S-box 8x8.

Kriteria wajib : balance, bijektif
Kriteria kuat  : NL, SAC, BIC-NL, BIC-SAC, LAP, DAP
"""
from itertools import combinations
import numpy as np

X = np.arange(256)
# Tabel paritas: PARITY[v] = popcount(v) mod 2
PARITY = np.array([bin(v).count("1") & 1 for v in range(256)], dtype=np.int64)


def _bits(sbox):
    return ((np.asarray(sbox)[:, None] >> np.arange(8)) & 1).astype(np.int64)


def _walsh(f):
    """Transformasi Walsh-Hadamard cepat dari fungsi boolean f (array 0/1, panjang 256)."""
    w = (1 - 2 * np.asarray(f, dtype=np.int64)).copy()
    h = 1
    while h < 256:
        w = w.reshape(-1, 2, h)
        a, b = w[:, 0, :].copy(), w[:, 1, :].copy()
        w[:, 0, :], w[:, 1, :] = a + b, a - b
        w = w.reshape(256)
        h *= 2
    return w


def _nl(f):
    return int(128 - np.max(np.abs(_walsh(f))) // 2)

# ---------------------------------------------------------------------------
# Kriteria wajib
# ---------------------------------------------------------------------------

def is_bijective(sbox):
    s = np.asarray(sbox)
    return s.shape == (256,) and set(s.tolist()) == set(range(256))


def balance(sbox):
    """Jumlah bit 1 per bit output (harus 128 semua)."""
    ones = _bits(sbox).sum(axis=0)
    return bool(np.all(ones == 128)), ones.tolist()

# ---------------------------------------------------------------------------
# Kriteria kekuatan
# ---------------------------------------------------------------------------

def nonlinearity(sbox):
    """NL tiap fungsi bit output f_0..f_7."""
    B = _bits(sbox)
    vals = [_nl(B[:, j]) for j in range(8)]
    return {"min": min(vals), "avg": float(np.mean(vals)), "per_bit": vals}


def sac_matrix(sbox):
    """M[i,j] = P( f_j(x) != f_j(x ⊕ e_i) ),  i = bit input, j = bit output."""
    s = np.asarray(sbox)
    B = _bits(s)
    M = np.zeros((8, 8))
    for i in range(8):
        M[i] = (B ^ B[X ^ (1 << i)]).mean(axis=0)
    return M


def sac(sbox):
    M = sac_matrix(sbox)
    return {"avg": float(M.mean()), "min": float(M.min()), "max": float(M.max()), "matrix": M}


def bic_nl(sbox):
    """NL dari f_j ⊕ f_k untuk semua pasangan j<k."""
    B = _bits(sbox)
    vals = [_nl(B[:, j] ^ B[:, k]) for j, k in combinations(range(8), 2)]
    return {"min": min(vals), "avg": float(np.mean(vals))}


def bic_sac(sbox):
    """SAC dari f_j ⊕ f_k untuk semua pasangan j<k dan semua bit input i."""
    s = np.asarray(sbox)
    B = _bits(s)
    D = np.stack([B ^ B[X ^ (1 << i)] for i in range(8)])     # (8 input, 256, 8 output)
    vals = []
    for j, k in combinations(range(8), 2):
        vals.extend((D[:, :, j] ^ D[:, :, k]).mean(axis=1).tolist())
    vals = np.array(vals)
    return {"avg": float(vals.mean()), "min": float(vals.min()), "max": float(vals.max())}


def lap(sbox):
    """LAP = max_{a, b≠0} |#{x : a·x = b·S(x)} − 128| / 256."""
    s = np.asarray(sbox)
    best = 0
    for b in range(1, 256):
        f = PARITY[s & b]                       # b·S(x)
        best = max(best, int(np.max(np.abs(_walsh(f)))) // 2)
    return best / 256


def dap(sbox):
    """DAP = max_{Δx≠0, Δy} #{x : S(x) ⊕ S(x ⊕ Δx) = Δy} / 256."""
    s = np.asarray(sbox)
    best = 0
    for dx in range(1, 256):
        best = max(best, int(np.bincount(s ^ s[X ^ dx], minlength=256).max()))
    return best / 256


def evaluate(sbox):
    """Semua metrik sekaligus."""
    bal_ok, _ = balance(sbox)
    nl, sc, bn, bs = nonlinearity(sbox), sac(sbox), bic_nl(sbox), bic_sac(sbox)
    return {
        "bijective": is_bijective(sbox),
        "balance": bal_ok,
        "NL_min": nl["min"], "NL_avg": nl["avg"],
        "SAC_avg": sc["avg"], "SAC_min": sc["min"], "SAC_max": sc["max"],
        "BIC_NL_min": bn["min"], "BIC_NL_avg": bn["avg"],
        "BIC_SAC_avg": bs["avg"], "BIC_SAC_min": bs["min"], "BIC_SAC_max": bs["max"],
        "LAP": lap(sbox), "DAP": dap(sbox),
    }

# ---------------------------------------------------------------------------
# Fungsi fitness (dipakai saat pencarian)
# ---------------------------------------------------------------------------

def fitness(sbox):
    """Semakin KECIL semakin bagus.

    Pada ruang afin S = A·x⁻¹ ⊕ c, NL/BIC-NL = 112, LAP = 0.0625, DAP = 0.015625
    sudah terjamin (invarian terhadap transformasi afin). Jadi yang membedakan
    kandidat adalah seberapa dekat SAC dan BIC-SAC ke 0.5, termasuk sebaran
    (min/max) agar tidak ada pasangan bit yang menyimpang jauh.
    """
    M = sac_matrix(sbox)
    bs = bic_sac(sbox)
    return float(
        abs(M.mean() - 0.5)
        + abs(bs["avg"] - 0.5)
        + 0.25 * np.abs(M - 0.5).max()
        + 0.25 * max(abs(bs["min"] - 0.5), abs(bs["max"] - 0.5))
    )
