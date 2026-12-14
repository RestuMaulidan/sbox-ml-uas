"""
run_image_tests.py — Uji enkripsi citra: S-box hasil ML vs S-box AES asli, mode CBC.
Output ke results/: gambar perbandingan, histogram, tabel metrik (CSV + Markdown).

Jalankan: python run_image_tests.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from aes_custom import AES128, self_test
from gf import AES_SBOX
from image_crypto import CHI2_CRITICAL_005, analyze, histogram

OUT = Path("results")
IMG_DIR = Path("sample_images")
KEY = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")   # kunci contoh FIPS-197
IV = bytes.fromhex("000102030405060708090a0b0c0d0e0f")


def load_samples():
    """Citra uji standar dari scikit-image (Cameraman grayscale, Chelsea RGB), 256×256."""
    IMG_DIR.mkdir(exist_ok=True)
    paths = {"cameraman": IMG_DIR / "cameraman.png", "chelsea": IMG_DIR / "chelsea.png"}
    if not all(p.exists() for p in paths.values()):
        from skimage import data
        Image.fromarray(data.camera()).resize((256, 256), Image.LANCZOS).save(paths["cameraman"])
        cat = data.chelsea()                                   # 300x451, potong jadi persegi
        Image.fromarray(cat[:, 75:375]).resize((256, 256), Image.LANCZOS).save(paths["chelsea"])
    return {k: np.array(Image.open(p)) for k, p in paths.items()}


def main():
    print("FIPS-197:", self_test(), "OK")
    custom = np.array(json.load(open(OUT / "best_sbox.json"))["sbox"], dtype=np.uint8)
    sboxes = {"S-box ML": custom, "S-box AES": AES_SBOX.astype(np.uint8)}

    rows = []
    for name, img in load_samples().items():
        res = {lbl: analyze(img, AES128(KEY, sb), IV, "CBC") for lbl, sb in sboxes.items()}
        for lbl, r in res.items():
            c = r["corr_cipher"]
            rows.append({"Citra": name, "S-box": lbl,
                         "Entropi asli": round(r["entropy_plain"], 5),
                         "Entropi cipher": round(r["entropy_cipher"], 5),
                         "NPCR (%)": round(r["NPCR"], 4), "UACI (%)": round(r["UACI"], 4),
                         "Chi-square cipher": round(r["chi2_cipher"], 2),
                         "Lolos chi-square": r["chi2_cipher"] < CHI2_CRITICAL_005,
                         "Korelasi H/V/D cipher": f"{c['horizontal']:.4f} / {c['vertikal']:.4f} / {c['diagonal']:.4f}",
                         "Dekripsi identik": r["lossless"]})
            Image.fromarray(r["encrypted"]).save(OUT / f"{name}_{lbl.split()[-1].lower()}_encrypted.png")

        # gambar: asli | terenkripsi (ML) | terdekripsi | histogram asli | histogram cipher
        r = res["S-box ML"]
        cmap = "gray" if img.ndim == 2 else None
        fig, ax = plt.subplots(1, 5, figsize=(20, 4))
        for a, im, t in zip(ax[:3], (img, r["encrypted"], r["decrypted"]),
                            ("Asli", "Terenkripsi (AES-CBC, S-box ML)", "Terdekripsi")):
            a.imshow(im, cmap=cmap, vmin=0, vmax=255); a.set_title(t); a.axis("off")
        ax[3].bar(range(256), histogram(img), width=1, color="tab:blue"); ax[3].set_title("Histogram asli")
        ax[4].bar(range(256), histogram(r["encrypted"]), width=1, color="tab:red")
        ax[4].set_title("Histogram terenkripsi")
        for a in ax[3:]:
            a.set_xlim(0, 255); a.set_xlabel("Nilai piksel")
        plt.tight_layout(); plt.savefig(OUT / f"analisis_{name}.png", dpi=100); plt.close(fig)
        print(f"{name}: selesai")

    # Uji tambahan: rata-rata 5 kunci + IV acak (hasil satu kunci bisa kebetulan)
    rng = np.random.default_rng(2026)
    multi = []
    for name, img in load_samples().items():
        for lbl, sb in sboxes.items():
            rs = [analyze(img, AES128(rng.bytes(16), sb), rng.bytes(16), "CBC") for _ in range(5)]
            multi.append({"Citra": name, "S-box": lbl,
                          "Entropi (rata2)": round(np.mean([r["entropy_cipher"] for r in rs]), 5),
                          "NPCR % (rata2)": round(np.mean([r["NPCR"] for r in rs]), 4),
                          "UACI % (rata2)": round(np.mean([r["UACI"] for r in rs]), 4),
                          "Lolos chi-square": f"{sum(r['chi2_cipher'] < CHI2_CRITICAL_005 for r in rs)}/5"})
    dm = pd.DataFrame(multi)
    dm.to_csv(OUT / "hasil_citra_5kunci.csv", index=False)
    print(dm.to_string(index=False))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "hasil_citra.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
