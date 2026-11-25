"""
search_ml.py — Pencarian S-box dengan pendekatan supervised (surrogate-assisted search).

Ide:
  1. Ruang pencarian = (matriks afin A invertible, polinomial irreducible p).
  2. Ambil sampel acak, hitung fitness eksak -> dataset awal.
  3. Latih model ML (Random Forest) yang memprediksi fitness dari fitur kandidat.
  4. Tiap iterasi: bangkitkan banyak kandidat baru (mutasi dari kandidat terbaik
     + sebagian acak), saring pakai prediksi model, evaluasi eksak hanya top-k,
     masukkan ke dataset, latih ulang model (active learning).
  5. Bandingkan dengan random search pada jumlah evaluasi eksak yang sama.

Jalankan:  python search_ml.py --iters 40 --seed 42
"""
import argparse, csv, json, time
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor

from gf import (IRREDUCIBLE_POLYS, AES_SBOX, aes_affine_matrix, build_sbox,
                choose_constant, fixed_points, inverse_sbox, is_invertible,
                random_invertible_matrix)
from metrics import evaluate, fitness

N_POLY = len(IRREDUCIBLE_POLYS)

# ---------------------------------------------------------------------------
# Representasi kandidat & fitur untuk model
# ---------------------------------------------------------------------------

def features(A, poly_idx):
    """64 bit matriks + one-hot polinomial + bobot Hamming tiap baris."""
    onehot = np.zeros(N_POLY)
    onehot[poly_idx] = 1
    return np.concatenate([A.ravel(), onehot, A.sum(axis=1) / 8])


def score(A, poly_idx):
    # konstanta 0 dipakai saat pencarian; tidak memengaruhi fitness
    return fitness(build_sbox(A, IRREDUCIBLE_POLYS[poly_idx], 0))


def mutate(A, poly_idx, rng):
    """Operator tetangga yang selalu menjaga A tetap invertible."""
    A = A.copy()
    op = rng.integers(4)
    if op == 0:                                   # baris_i ^= baris_j  (operasi baris elementer)
        i, j = rng.choice(8, 2, replace=False)
        A[i] ^= A[j]
    elif op == 1:                                 # tukar dua baris
        i, j = rng.choice(8, 2, replace=False)
        A[[i, j]] = A[[j, i]]
    elif op == 2:                                 # ganti polinomial
        poly_idx = int(rng.integers(N_POLY))
    else:                                         # flip satu bit (cek invertible)
        while True:
            B = A.copy()
            B[rng.integers(8), rng.integers(8)] ^= 1
            if is_invertible(B):
                A = B
                break
    return A, poly_idx

# ---------------------------------------------------------------------------
# Pencarian
# ---------------------------------------------------------------------------

def ml_search(iters, n_init, pool_size, top_k, seed, callback=None):
    rng = np.random.default_rng(seed)
    cand, Xf, y, log = [], [], [], []

    def add(A, p):
        f = score(A, p)
        cand.append((A, p)); Xf.append(features(A, p)); y.append(f)

    for _ in range(n_init):
        add(random_invertible_matrix(rng), int(rng.integers(N_POLY)))

    model = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                  n_jobs=-1, random_state=seed)
    for it in range(iters):
        model.fit(np.array(Xf), np.array(y))

        # pool kandidat: 80% mutasi dari 20 terbaik, 20% acak (eksplorasi)
        elite = np.argsort(y)[:20]
        pool = []
        for _ in range(pool_size):
            if rng.random() < 0.8:
                A, p = cand[elite[rng.integers(len(elite))]]
                for _ in range(rng.integers(1, 4)):
                    A, p = mutate(A, p, rng)
            else:
                A, p = random_invertible_matrix(rng), int(rng.integers(N_POLY))
            pool.append((A, p))

        pred = model.predict(np.array([features(A, p) for A, p in pool]))
        chosen = np.argsort(pred)[:top_k]
        before = len(y)
        for idx in chosen:
            add(*pool[idx])

        # kualitas model: korelasi peringkat prediksi vs nilai eksak kandidat baru
        rho = spearmanr(pred[chosen], y[before:]).correlation
        log.append({"iter": it + 1, "evals": len(y), "best": min(y),
                    "batch_mean": float(np.mean(y[before:])), "spearman": float(rho)})
        print(f"iter {it+1:3d} | evals {len(y):5d} | best {min(y):.5f} "
              f"| batch mean {np.mean(y[before:]):.5f} | spearman {rho:.2f}")
        if callback:
            callback(it + 1, iters, log[-1])

    best = int(np.argmin(y))
    return cand[best], y[best], log


def random_search(n_evals, seed):
    rng = np.random.default_rng(seed + 1)
    best, best_f, trace = None, np.inf, []
    for k in range(n_evals):
        A, p = random_invertible_matrix(rng), int(rng.integers(N_POLY))
        f = score(A, p)
        if f < best_f:
            best, best_f = (A, p), f
        trace.append(best_f)
    return best, best_f, trace

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def table16(sbox):
    lines = ["     " + " ".join(f"{c:>2X}" for c in range(16))]
    for r in range(16):
        lines.append(f"{r:X}0 | " + " ".join(f"{sbox[r*16+c]:02X}" for c in range(16)))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--n_init", type=int, default=500)
    ap.add_argument("--pool", type=int, default=3000)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    (A, p_idx), best_f, log = ml_search(args.iters, args.n_init, args.pool, args.top_k, args.seed)
    t_ml = time.time() - t0
    poly = IRREDUCIBLE_POLYS[p_idx]
    c = choose_constant(A, poly)
    sbox = build_sbox(A, poly, c)

    n_evals = log[-1]["evals"]
    _, rs_f, rs_trace = random_search(n_evals, args.seed)

    res_new, res_aes = evaluate(sbox), evaluate(AES_SBOX)
    assert np.all(inverse_sbox(sbox)[sbox] == np.arange(256))

    out = {
        "params": {"affine_matrix": A.tolist(), "poly_hex": hex(poly),
                   "constant_hex": hex(c), "fixed_points": fixed_points(sbox)},
        "sbox": sbox.tolist(), "inv_sbox": inverse_sbox(sbox).tolist(),
        "metrics_new": res_new, "metrics_aes": res_aes,
        "search": {"ml_best_fitness": best_f, "random_best_fitness": rs_f,
                   "aes_fitness": fitness(AES_SBOX), "exact_evals": n_evals,
                   "time_s": round(t_ml, 1), "args": vars(args)},
    }
    with open("results/best_sbox.json", "w") as fh:
        json.dump(out, fh, indent=1)
    with open("results/sbox_table.txt", "w") as fh:
        fh.write(table16(sbox) + "\n")
    with open("results/convergence.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log[0]) + ["random_best"])
        w.writeheader()
        for row in log:
            w.writerow({**row, "random_best": rs_trace[row["evals"] - 1]})

    print("\nS-box terbaik:\n" + table16(sbox))
    print(f"\nfitness ML {best_f:.5f} | random {rs_f:.5f} | AES {fitness(AES_SBOX):.5f}")
    for k in res_new:
        print(f"{k:12s} baru={res_new[k]!s:22s} AES={res_aes[k]}")


if __name__ == "__main__":
    main()
