"""
app.py — Aplikasi Streamlit: Konstruksi S-box dengan Machine Learning + AES untuk enkripsi citra.

Jalankan lokal :  streamlit run app.py
Deploy         :  push folder ini ke GitHub -> share.streamlit.io -> pilih app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import io

from gf import (IRREDUCIBLE_POLYS, AES_SBOX, aes_affine_matrix, build_sbox, choose_constant,
                fixed_points, gf_inverse_table, gf_mul, inverse_sbox, is_invertible)
from metrics import evaluate, fitness, sac_matrix
from search_ml import ml_search, random_search
from aes_custom import AES128
from image_crypto import CHI2_CRITICAL_005, analyze, histogram

HERE = Path(__file__).parent
st.set_page_config(page_title="S-box ML — UAS Kriptografi", layout="wide")

TARGET = {"bijective": "wajib", "balance": "wajib", "NL_min": 112, "SAC_avg": 0.5,
          "BIC_NL_min": 112, "BIC_SAC_avg": 0.5, "LAP": 0.0625, "DAP": 0.015625}
LABEL = {"bijective": "Bijektif", "balance": "Balance", "NL_min": "NL", "SAC_avg": "SAC",
         "BIC_NL_min": "BIC-NL", "BIC_SAC_avg": "BIC-SAC", "LAP": "LAP", "DAP": "DAP"}


def table16(sbox):
    return pd.DataFrame(np.array([f"{int(v):02X}" for v in sbox]).reshape(16, 16),
                        index=[f"{r:X}" for r in range(16)], columns=[f"{c:X}" for c in range(16)])


def compare(sbox):
    a, b = evaluate(sbox), evaluate(AES_SBOX)
    rows = {LABEL[k]: {"Target": str(TARGET[k]), "S-box ini": str(a[k]), "S-box AES": str(b[k])} for k in TARGET}
    rows["Fitness (kecil = bagus)"] = {"Target": "", "S-box ini": f"{fitness(sbox):.5f}",
                                       "S-box AES": f"{fitness(AES_SBOX):.5f}"}
    return pd.DataFrame(rows).T


def show_image(container, data, caption=None):
    """Tampilkan gambar selebar kolom (kompatibel versi Streamlit lama & baru)."""
    try:
        container.image(data, caption=caption, width="stretch")
    except Exception:
        container.image(data, caption=caption, use_container_width=True)


def bits(v):
    return f"{v:08b}"


@st.cache_data(show_spinner=False)
def load_saved():
    p = HERE / "results" / "best_sbox.json"
    return json.loads(p.read_text()) if p.exists() else None


# ------------------------------------------------------------------------------
st.title("Konstruksi S-box dengan Machine Learning")
st.caption("UAS Kriptografi · S-box hasil ML dipakai pada AES-128 (mode CBC) untuk enkripsi citra")

tab_intro, tab_manual, tab_ml, tab_img, tab_next = st.tabs(
    ["1. Cara kerja S-box", "2. Coba bikin S-box sendiri", "3. Pencarian ML & hasil uji",
     "4. Enkripsi citra (AES)", "5. Ringkasan hasil"])

# ------------------------------------------------------------------ TAB 1
with tab_intro:
    st.markdown(r"""
**S-box** adalah tabel penukar angka 0–255 (16×16). Rumusnya sama seperti AES:

$$S(x) = A \cdot x^{-1} \oplus c \quad\text{di } GF(2^8)$$

Ada 3 "kenop" yang bisa diubah: **polinomial irreducible** (memengaruhi invers), **matriks affine A**, dan **konstanta c**.
Masukkan satu angka di bawah untuk melihat prosesnya langkah demi langkah (pengaturan AES asli).
""")
    x_hex = st.text_input("Angka masuk (hex, 00–FF)", "C2")
    try:
        x = int(x_hex, 16)
        assert 0 <= x <= 255
    except Exception:
        st.error("Masukkan 2 digit hex, misalnya C2. Sementara dipakai C2."); x = 0xC2

    inv = int(gf_inverse_table(0x11B)[x])
    A = aes_affine_matrix()
    c1, c2, c3 = st.columns(3)
    c1.metric("Langkah 0 — angka masuk", f"{x:02X}", bits(x), delta_color="off")
    c2.metric("Langkah 1 — invers GF(2⁸)", f"{inv:02X}", bits(inv), delta_color="off")
    c3.metric("Langkah 2 — affine (hasil S-box)", f"{int(AES_SBOX[x]):02X}", bits(int(AES_SBOX[x])), delta_color="off")
    if x:
        st.write(f"Cek invers: {x:02X} • {inv:02X} = {int(gf_mul(x, inv, 0x11B)):02X} (harus 01)")

    st.markdown("**Rincian langkah 2:** tiap bit hasil = XOR bit-bit yang ditandai 1 di baris matriks, lalu XOR bit konstanta 0x63.")
    inv_b = [(inv >> i) & 1 for i in range(8)]
    rows = []
    for i in range(8):
        picked = [j for j in range(8) if A[i, j]]
        xor = sum(inv_b[j] for j in picked) % 2
        cb = (0x63 >> i) & 1
        rows.append({"Bit hasil": i, "Baris matriks": "".join(map(str, A[i])),
                     "Ambil bit nomor": ",".join(map(str, picked)),
                     "Nilainya": ",".join(str(inv_b[j]) for j in picked),
                     "XOR": xor, "+ konstanta": cb, "Hasil": xor ^ cb})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.info(f"Hasil dibaca dari bit 7 ke bit 0 = {bits(int(AES_SBOX[x]))} = {int(AES_SBOX[x]):02X}. "
            f"Ditulis di baris {x >> 4:X}, kolom {x & 15:X} tabel S-box. Ulangi untuk 256 angka → S-box lengkap.")
    with st.expander("Lihat S-box AES asli (16×16)"):
        st.dataframe(table16(AES_SBOX), use_container_width=True)

# ------------------------------------------------------------------ TAB 2
with tab_manual:
    st.markdown("Ubah kenopnya sendiri, lalu lihat S-box dan nilainya berubah. "
                "Perhatikan: **NL, LAP, DAP tetap sama**; yang berubah hanya **SAC dan BIC-SAC**, dan **konstanta tidak mengubah nilai apa pun**.")
    col_a, col_b = st.columns([1, 2])
    with col_a:
        poly = st.selectbox("Polinomial irreducible", IRREDUCIBLE_POLYS,
                            index=IRREDUCIBLE_POLYS.index(0x11B), format_func=lambda p: f"0x{p:03X}")
        const = int(st.text_input("Konstanta c (hex)", "63"), 16) & 0xFF
        st.caption("Matriks affine A (centang = 1). Default = matriks AES.")
        A_df = st.data_editor(pd.DataFrame(aes_affine_matrix().astype(bool),
                                           columns=[f"b{j}" for j in range(8)],
                                           index=[f"baris {i}" for i in range(8)]), key="A_edit")
        A_user = A_df.to_numpy().astype(np.uint8)
    with col_b:
        if not is_invertible(A_user):
            st.error("Matriks tidak invertible → S-box tidak bijektif (ada angka kembar). Ubah lagi matriksnya.")
        else:
            sb = build_sbox(A_user, poly, const)
            st.dataframe(compare(sb), use_container_width=True)
            st.caption(f"Fixed point: {fixed_points(sb)} (sebaiknya 0)")
            st.dataframe(table16(sb), use_container_width=True)

# ------------------------------------------------------------------ TAB 3
with tab_ml:
    st.markdown("""
**Cara kerja pencarian (supervised, surrogate-assisted):**
1. Hitung 500 kandidat acak (matriks A + polinomial) → data latih.
2. Random Forest belajar menebak *fitness* (jarak SAC & BIC-SAC dari 0,5).
3. Tiap iterasi: buat 3000 kandidat baru → model menyaring → hanya 50 teratas dihitung asli → model dilatih ulang.
4. Pembanding: random search dengan jumlah evaluasi yang sama.
""")
    saved = load_saved()
    with st.form("search"):
        c1, c2, c3 = st.columns(3)
        iters = c1.slider("Iterasi", 5, 60, 40, 5)
        seed = c2.number_input("Seed", 0, 10_000, 42)
        go = c3.form_submit_button("Jalankan pencarian ML", type="primary")
        st.caption("±1 menit untuk 40 iterasi. Tanpa menjalankan, ditampilkan hasil tersimpan (seed 42).")

    result = None
    if go:
        bar = st.progress(0.0, "Mencari...")
        cb = lambda it, n, row: bar.progress(it / n, f"Iterasi {it}/{n} · fitness terbaik {row['best']:.5f}")
        (A_best, p_idx), _, log = ml_search(iters, 500, 3000, 50, int(seed), callback=cb)
        _, _, rs_trace = random_search(log[-1]["evals"], int(seed))
        poly_b = IRREDUCIBLE_POLYS[p_idx]
        const_b = choose_constant(A_best, poly_b)
        result = {"A": A_best, "poly": poly_b, "const": const_b,
                  "log": pd.DataFrame(log).assign(random_best=[rs_trace[r["evals"] - 1] for r in log])}
        bar.empty()
    elif saved:
        log_path = HERE / "results" / "convergence.csv"
        result = {"A": np.array(saved["params"]["affine_matrix"], dtype=np.uint8),
                  "poly": int(saved["params"]["poly_hex"], 16), "const": int(saved["params"]["constant_hex"], 16),
                  "log": pd.read_csv(log_path) if log_path.exists() else None}

    if result:
        sb = build_sbox(result["A"], result["poly"], result["const"])
        if go:
            st.session_state["sbox_run"] = sb
        st.subheader("S-box hasil konstruksi")
        st.write(f"Polinomial **0x{result['poly']:03X}** · konstanta **0x{result['const']:02X}** · "
                 f"fixed point **{fixed_points(sb)}**")
        left, right = st.columns([2, 1])
        left.dataframe(table16(sb), use_container_width=True)
        right.caption("Matriks affine A")
        right.dataframe(pd.DataFrame(result["A"]), use_container_width=True)

        st.subheader("Hasil uji vs S-box AES")
        st.dataframe(compare(sb), use_container_width=True)
        with st.expander("Matriks SAC 8×8 (baris = bit input, kolom = bit output)"):
            st.dataframe(pd.DataFrame(sac_matrix(sb)).round(4), use_container_width=True)
        with st.expander("Inverse S-box (untuk dekripsi)"):
            st.dataframe(table16(inverse_sbox(sb)), use_container_width=True)

        if result["log"] is not None:
            st.subheader("Konvergensi pencarian")
            lg = result["log"].set_index("evals")
            st.line_chart(lg[["best", "random_best"]].rename(columns={"best": "ML", "random_best": "Random search"}))
            st.caption("Akurasi tebakan model (korelasi Spearman, makin tinggi makin pintar)")
            st.line_chart(result["log"].set_index("iter")["spearman"])

        st.download_button("Unduh S-box (JSON)", json.dumps({
            "poly_hex": hex(result["poly"]), "constant_hex": hex(result["const"]),
            "affine_matrix": result["A"].tolist(), "sbox": sb.tolist(), "inv_sbox": inverse_sbox(sb).tolist()},
            indent=1), "best_sbox.json", "application/json")

# ------------------------------------------------------------------ TAB 4
with tab_img:
    st.markdown("""
S-box dipakai di **AES-128** (SubBytes + key expansion), dekripsi memakai **inverse S-box**.
Mode **CBC**: setiap blok di-XOR dengan blok cipher sebelumnya, jadi perubahan 1 piksel menjalar ke seluruh citra.
**NPCR/UACI** diuji dengan mengubah 1 piksel pertama citra asli lalu membandingkan kedua citra terenkripsi.
""")
    opts = ["S-box hasil ML (tersimpan)", "S-box AES asli (pembanding)"]
    if "sbox_run" in st.session_state:
        opts.insert(1, "S-box dari pencarian terakhir (tab 3)")
    c1, c2, c3 = st.columns(3)
    which = c1.selectbox("S-box", opts)
    mode = c2.selectbox("Mode operasi", ["CBC", "CTR"],
                        help="CBC dipakai untuk uji NPCR/UACI. Pada CTR perubahan 1 piksel hanya mengubah 1 piksel cipher.")
    size = c3.slider("Ukuran sisi maksimum (piksel)", 64, 512, 256, 64,
                     help="Makin besar makin lama (enkripsi CBC berjalan blok demi blok).")
    c4, c5 = st.columns(2)
    key_hex = c4.text_input("Kunci (32 digit hex = 16 byte)", "2b7e151628aed2a6abf7158809cf4f3c")
    iv_hex = c5.text_input("IV / nonce (32 digit hex = 16 byte)", "000102030405060708090a0b0c0d0e0f")
    c6, c7 = st.columns([2, 1])
    up = c6.file_uploader("Unggah citra (PNG/JPG/BMP) — kosongkan untuk memakai citra contoh",
                          type=["png", "jpg", "jpeg", "bmp"])
    sample = c7.selectbox("Citra contoh", ["cameraman.png (grayscale)", "chelsea.png (RGB)"])
    gray = c7.checkbox("Ubah ke grayscale", value=False)

    if st.button("Enkripsi & analisis", type="primary"):
        try:
            key, iv = bytes.fromhex(key_hex), bytes.fromhex(iv_hex)
            assert len(key) == 16 and len(iv) == 16
        except Exception:
            st.error("Kunci dan IV harus tepat 32 karakter heksadesimal.")
        else:
            src = Image.open(up) if up else Image.open(HERE / "sample_images" / sample.split()[0])
            src = src.convert("L" if gray or src.mode in ("L", "LA", "1", "I", "I;16") else "RGB")
            src.thumbnail((size, size))
            img = np.array(src, dtype=np.uint8)
            if which.startswith("S-box hasil ML"):
                sb = np.array(load_saved()["sbox"], dtype=np.uint8)
            elif which.startswith("S-box dari"):
                sb = st.session_state["sbox_run"].astype(np.uint8)
            else:
                sb = AES_SBOX.astype(np.uint8)
            with st.spinner(f"Mengenkripsi citra {img.shape[1]}×{img.shape[0]} ..."):
                r = analyze(img, AES128(key, sb), iv, mode)

            a, b, c = st.columns(3)
            show_image(a, img, f"Asli ({img.shape[1]}×{img.shape[0]})")
            show_image(b, r["encrypted"], f"Terenkripsi (AES-{mode})")
            show_image(c, r["decrypted"], f"Terdekripsi — identik dengan asli: {r['lossless']}")

            h1, h2 = st.columns(2)
            h1.caption("Histogram citra asli")
            h1.bar_chart(pd.DataFrame({"jumlah": histogram(img)}), height=220)
            h2.caption("Histogram citra terenkripsi (harus rata)")
            h2.bar_chart(pd.DataFrame({"jumlah": histogram(r["encrypted"])}), height=220, color="#d62728")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Entropi cipher (ideal ≈ 8)", f"{r['entropy_cipher']:.5f}")
            m2.metric("NPCR (ideal ≈ 99,61 %)", f"{r['NPCR']:.4f} %")
            m3.metric("UACI (ideal ≈ 33,46 %)", f"{r['UACI']:.4f} %")
            m4.metric("Chi-square (< 293,25 = rata)", f"{r['chi2_cipher']:.2f}")
            st.caption(f"Entropi citra asli: {r['entropy_plain']:.5f}")
            st.write("Korelasi piksel bertetangga (asli vs terenkripsi, ideal cipher ≈ 0):")
            st.dataframe(pd.DataFrame({"asli": r["corr_plain"], "terenkripsi": r["corr_cipher"]}).T.round(5),
                         use_container_width=True)
            if mode == "CTR":
                st.info("NPCR/UACI mendekati 0 pada CTR itu wajar: CTR bekerja seperti stream cipher, "
                        "sehingga mengubah 1 piksel hanya mengubah 1 piksel cipher. Gunakan CBC untuk uji ini.")
            buf = io.BytesIO()
            Image.fromarray(r["encrypted"]).save(buf, format="PNG")
            st.download_button("Unduh citra terenkripsi (PNG)", buf.getvalue(), "terenkripsi.png", "image/png")

# ------------------------------------------------------------------ TAB 5
with tab_next:
    st.markdown("""
| Tahap | Status |
|---|---|
| Konstruksi S-box (ML: Random Forest surrogate) | ✅ |
| Pengujian S-box vs AES (NL, SAC, BIC-NL, BIC-SAC, LAP, DAP) | ✅ |
| AES-128 dengan S-box custom + inverse S-box, mode CBC/CTR (lolos vektor uji FIPS-197) | ✅ |
| Enkripsi citra + entropi, NPCR, UACI, histogram | ✅ |
""")
    csv1, csv5 = HERE / "results" / "hasil_citra.csv", HERE / "results" / "hasil_citra_5kunci.csv"
    if csv1.exists():
        st.subheader("Hasil uji citra (kunci FIPS-197, mode CBC, 256×256)")
        st.dataframe(pd.read_csv(csv1), hide_index=True, use_container_width=True)
    if csv5.exists():
        st.subheader("Rata-rata 5 kunci + IV acak")
        st.dataframe(pd.read_csv(csv5), hide_index=True, use_container_width=True)
    for name in ("cameraman", "chelsea"):
        p = HERE / "results" / f"analisis_{name}.png"
        if p.exists():
            show_image(st, str(p))
