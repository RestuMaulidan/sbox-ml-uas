"""
gf.py — Aritmetika GF(2^8) dan konstruksi S-box berbasis afin.

Ruang pencarian:
    S(x) = A · x^(-1) ⊕ c      (x^(-1) dihitung di GF(2^8) modulo polinomial irreducible p)

Komponen yang bisa diubah:
    A : matriks biner 8x8, WAJIB invertible di GF(2) (agar S-box bijektif)
    p : polinomial irreducible derajat 8 (ada 30 pilihan; AES memakai 0x11B)
    c : konstanta 8-bit (AES memakai 0x63)

Konvensi bit: bit ke-0 = LSB.
"""
import numpy as np

# ---------------------------------------------------------------------------
# Polinomial irreducible derajat 8
# ---------------------------------------------------------------------------

def _poly_mod(a: int, m: int) -> int:
    """Sisa pembagian polinomial a mod m di GF(2)."""
    dm = m.bit_length() - 1
    while a and a.bit_length() - 1 >= dm:
        a ^= m << (a.bit_length() - 1 - dm)
    return a


def is_irreducible_deg8(p: int) -> bool:
    """True jika p (derajat 8) tidak punya faktor derajat 1..4."""
    if p.bit_length() != 9:
        return False
    for d in range(2, 32):  # semua polinomial derajat 1..4
        if _poly_mod(p, d) == 0:
            return False
    return True


IRREDUCIBLE_POLYS = [p for p in range(0x100, 0x200) if is_irreducible_deg8(p)]
assert len(IRREDUCIBLE_POLYS) == 30 and 0x11B in IRREDUCIBLE_POLYS

# ---------------------------------------------------------------------------
# Perkalian dan invers di GF(2^8)
# ---------------------------------------------------------------------------

def gf_mul(a, b, poly: int):
    """Perkalian GF(2^8) (bisa skalar atau array numpy)."""
    a = np.asarray(a, dtype=np.int64).copy()
    b = np.asarray(b, dtype=np.int64).copy()
    r = np.zeros(np.broadcast(a, b).shape, dtype=np.int64)
    for _ in range(8):
        r ^= np.where(b & 1, a, 0)
        b >>= 1
        a <<= 1
        a = np.where(a & 0x100, a ^ poly, a)
    return r


_INV_CACHE = {}

def gf_inverse_table(poly: int) -> np.ndarray:
    """Tabel invers perkalian (0 dipetakan ke 0, seperti AES)."""
    if poly not in _INV_CACHE:
        x = np.arange(256)
        prod = gf_mul(x[:, None], x[None, :], poly)  # 256x256
        inv = np.zeros(256, dtype=np.int64)
        rows, cols = np.nonzero(prod == 1)
        inv[rows] = cols
        _INV_CACHE[poly] = inv
    return _INV_CACHE[poly]

# ---------------------------------------------------------------------------
# Matriks afin
# ---------------------------------------------------------------------------

def int_to_bits(v: np.ndarray) -> np.ndarray:
    """(N,) int -> (N,8) bit, kolom 0 = LSB."""
    v = np.asarray(v)
    return ((v[..., None] >> np.arange(8)) & 1).astype(np.uint8)


def bits_to_int(b: np.ndarray) -> np.ndarray:
    return (b.astype(np.int64) << np.arange(8)).sum(axis=-1)


def gf2_rank(M: np.ndarray) -> int:
    M = M.copy() % 2
    rank, n_rows, n_cols = 0, M.shape[0], M.shape[1]
    for col in range(n_cols):
        pivot = next((r for r in range(rank, n_rows) if M[r, col]), None)
        if pivot is None:
            continue
        M[[rank, pivot]] = M[[pivot, rank]]
        for r in range(n_rows):
            if r != rank and M[r, col]:
                M[r] ^= M[rank]
        rank += 1
    return rank


def is_invertible(A: np.ndarray) -> bool:
    return gf2_rank(A) == 8


def aes_affine_matrix() -> np.ndarray:
    """Matriks afin AES: b'_i = b_i ⊕ b_(i+4) ⊕ b_(i+5) ⊕ b_(i+6) ⊕ b_(i+7)."""
    A = np.zeros((8, 8), dtype=np.uint8)
    for i in range(8):
        for k in (0, 4, 5, 6, 7):
            A[i, (i + k) % 8] = 1
    return A


def random_invertible_matrix(rng: np.random.Generator) -> np.ndarray:
    while True:
        A = rng.integers(0, 2, size=(8, 8), dtype=np.uint8)
        if is_invertible(A):
            return A


def build_sbox(A: np.ndarray, poly: int = 0x11B, c: int = 0x63) -> np.ndarray:
    """S(x) = A · inv(x) ⊕ c."""
    inv_bits = int_to_bits(gf_inverse_table(poly))          # (256,8)
    out_bits = (inv_bits.astype(np.int64) @ A.T.astype(np.int64)) % 2
    return (bits_to_int(out_bits) ^ c).astype(np.int64)


def inverse_sbox(sbox: np.ndarray) -> np.ndarray:
    inv = np.zeros(256, dtype=np.int64)
    inv[sbox] = np.arange(256)
    return inv


def fixed_points(sbox: np.ndarray) -> int:
    """Banyaknya x dengan S(x)=x atau S(x)=~x (sebaiknya 0)."""
    x = np.arange(256)
    return int(np.sum(sbox == x) + np.sum(sbox == (x ^ 0xFF)))


def choose_constant(A: np.ndarray, poly: int, preferred: int = 0x63) -> int:
    """Konstanta tidak memengaruhi metrik kriptografis; dipilih yang bebas titik tetap."""
    if fixed_points(build_sbox(A, poly, preferred)) == 0:
        return preferred
    for c in range(256):
        if fixed_points(build_sbox(A, poly, c)) == 0:
            return c
    return preferred


AES_SBOX = build_sbox(aes_affine_matrix(), 0x11B, 0x63)
assert AES_SBOX[0] == 0x63 and AES_SBOX[1] == 0x7C and AES_SBOX[0x53] == 0xED
