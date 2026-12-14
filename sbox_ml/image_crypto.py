"""
image_crypto.py — Enkripsi citra dengan AES custom + metrik analisis.

Metrik:
  Entropi   : -Σ p(i) log2 p(i), ideal mendekati 8
  NPCR      : % piksel berbeda antara dua citra terenkripsi, ideal ≈ 99,61 %
  UACI      : rata-rata |C1 - C2| / 255, ideal ≈ 33,46 %
  Histogram : sebaran nilai piksel, cipher harus rata (dicek juga dengan uji chi-square)
  Korelasi  : korelasi piksel bertetangga (tambahan), cipher harus ≈ 0

NPCR/UACI diuji dengan cara standar (uji sensitivitas plaintext):
citra asli dienkripsi, lalu 1 piksel PERTAMA diubah (+1) dan dienkripsi ulang dengan kunci & IV
yang sama; kedua citra terenkripsi dibandingkan. Pada CBC perubahan di blok pertama menjalar
ke semua blok berikutnya, jadi seluruh citra ikut berubah. (Pada CTR, perubahan 1 piksel hanya
mengubah 1 byte cipher, sehingga CTR tidak dipakai untuk uji ini.)
"""
import numpy as np

CHI2_CRITICAL_005 = 293.2478   # chi-square kritis, df = 255, alpha = 0,05


def entropy(img):
    h = np.bincount(np.asarray(img, dtype=np.uint8).ravel(), minlength=256) / np.asarray(img).size
    h = h[h > 0]
    return float(-(h * np.log2(h)).sum())


def npcr(c1, c2):
    return float((np.asarray(c1) != np.asarray(c2)).mean() * 100)


def uaci(c1, c2):
    d = np.abs(np.asarray(c1, dtype=np.int16) - np.asarray(c2, dtype=np.int16))
    return float(d.mean() / 255 * 100)


def histogram(img):
    return np.bincount(np.asarray(img, dtype=np.uint8).ravel(), minlength=256)


def chi_square(img):
    h = histogram(img)
    e = np.asarray(img).size / 256
    return float(((h - e) ** 2 / e).sum())


def adjacent_correlation(img):
    a = np.asarray(img, dtype=np.float64)
    if a.ndim == 3:
        a = a.mean(axis=2)
    pairs = {"horizontal": (a[:, :-1], a[:, 1:]), "vertikal": (a[:-1, :], a[1:, :]),
             "diagonal": (a[:-1, :-1], a[1:, 1:])}
    return {k: float(np.corrcoef(x.ravel(), y.ravel())[0, 1]) for k, (x, y) in pairs.items()}


def encrypt_image(img, cipher, iv, mode="CBC"):
    """Return (ciphertext lengkap termasuk padding, citra terenkripsi berukuran sama dengan asli)."""
    flat = np.asarray(img, dtype=np.uint8).ravel()
    ct = cipher.encrypt(flat, iv, mode)
    return ct, ct[:flat.size].reshape(np.shape(img))


def decrypt_image(ct, shape, cipher, iv, mode="CBC"):
    return cipher.decrypt(ct, iv, mode)[:int(np.prod(shape))].reshape(shape)


def analyze(img, cipher, iv, mode="CBC"):
    img = np.asarray(img, dtype=np.uint8)
    ct, enc = encrypt_image(img, cipher, iv, mode)
    dec = decrypt_image(ct, img.shape, cipher, iv, mode)

    img2 = img.copy()
    img2.flat[0] = (int(img2.flat[0]) + 1) % 256          # ubah 1 piksel pertama
    _, enc2 = encrypt_image(img2, cipher, iv, mode)

    return {
        "encrypted": enc, "decrypted": dec, "lossless": bool(np.array_equal(dec, img)),
        "entropy_plain": entropy(img), "entropy_cipher": entropy(enc),
        "NPCR": npcr(enc, enc2), "UACI": uaci(enc, enc2),
        "chi2_plain": chi_square(img), "chi2_cipher": chi_square(enc),
        "corr_plain": adjacent_correlation(img), "corr_cipher": adjacent_correlation(enc),
    }
