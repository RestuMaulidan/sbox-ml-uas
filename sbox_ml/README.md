# UAS Kriptografi — Konstruksi S-box dengan Machine Learning untuk Enkripsi Citra AES

## Status

| Tahap | Status |
|---|---|
| 1. Konstruksi S-box (polinomial + matriks affine + konstanta, dicari dengan ML) | ✅ |
| 2. Pengujian S-box: Bijektif, Balance, NL, SAC, BIC-NL, BIC-SAC, LAP, DAP vs AES | ✅ |
| 3. AES-128 dengan S-box custom + inverse S-box, mode CBC & CTR (lolos vektor uji FIPS-197) | ✅ |
| 4. Enkripsi citra (Cameraman grayscale, Chelsea RGB) | ✅ |
| 5. Analisis citra: entropi, NPCR, UACI, histogram (+ chi-square, korelasi) | ✅ |
| 6. Aplikasi Streamlit | ✅ |

## Struktur file

```
gf.py               aritmetika GF(2^8), 30 polinomial irreducible, matriks affine, build_sbox, inverse_sbox
metrics.py          fungsi penilai S-box: balance, bijektif, NL, SAC, BIC-NL, BIC-SAC, LAP, DAP + fitness
search_ml.py        algoritma konstruksi: pencarian surrogate (Random Forest) + pembanding random search
aes_custom.py       AES-128 dengan S-box custom, inverse S-box, mode CBC & CTR, uji FIPS-197
image_crypto.py     enkripsi/dekripsi citra + entropi, NPCR, UACI, histogram, chi-square, korelasi
run_image_tests.py  menjalankan semua uji citra dan menyimpan gambar/tabel ke results/
app.py              aplikasi Streamlit (5 tab)
requirements.txt    library untuk aplikasi
sample_images/      citra uji 256x256 (dari scikit-image)
results/            S-box terbaik, log konvergensi, hasil uji citra (CSV + gambar)
```

## Menjalankan

```
pip install -r requirements.txt
streamlit run app.py                     # aplikasi
python aes_custom.py                     # uji AES (FIPS-197 + round-trip)
python search_ml.py --iters 40 --seed 42 # cari ulang S-box (~1 menit)
pip install matplotlib scikit-image      # hanya untuk run_image_tests.py
python run_image_tests.py                # uji citra (~2 menit)
```

Deploy: upload semua isi folder ini ke GitHub, lalu di share.streamlit.io pilih `app.py` sebagai main file.
Setelah file di GitHub diperbarui, aplikasi online ikut ter-update otomatis.

## Hasil S-box (seed 42)

Parameter: polinomial **0x12B**, konstanta **0x10**, fixed point 0, matriks affine A di `results/best_sbox.json`.

| Kriteria | Target | S-box ML | S-box AES |
|---|---|---|---|
| Bijektif / Balance | wajib | ✓ / ✓ | ✓ / ✓ |
| NL | 112 | 112 | 112 |
| SAC | 0,5 | **0,49976** | 0,50488 |
| BIC-NL | 112 | 112 | 112 |
| BIC-SAC | 0,5 | **0,50000** | 0,50460 |
| LAP | 0,0625 | 0,0625 | 0,0625 |
| DAP | 0,015625 | 0,015625 | 0,015625 |

## Hasil enkripsi citra (AES-128 CBC, 256x256, kunci contoh FIPS-197)

| Citra | S-box | Entropi cipher | NPCR (%) | UACI (%) | Chi-square | Dekripsi identik |
|---|---|---|---|---|---|---|
| Cameraman | ML | 7,99689 | 99,6048 | 33,5460 | 281,27 | ✓ |
| Cameraman | AES | 7,99679 | 99,5789 | 33,6650 | 292,50 | ✓ |
| Chelsea | ML | 7,99916 | 99,5875 | 33,4713 | 228,68 | ✓ |
| Chelsea | AES | 7,99907 | 99,6078 | 33,4514 | 253,26 | ✓ |

Rata-rata 5 kunci acak (`results/hasil_citra_5kunci.csv`): NPCR ≈ 99,60 %, UACI ≈ 33,46–33,49 %, entropi ≈ 7,997–7,999, semua lolos chi-square (< 293,25).

## Catatan metode

- NL, BIC-NL, LAP, DAP tidak berubah oleh matriks affine invertible, jadi fitness = jarak SAC & BIC-SAC dari 0,5.
- Konstanta tidak memengaruhi metrik; dipilih agar tidak ada fixed point (0x63 menghasilkan fixed point pada polinomial 0x12B).
- MixColumns tetap memakai GF(2^8) mod 0x11B; S-box custom dipakai di SubBytes dan key expansion.
- NPCR/UACI: piksel pertama citra asli diubah (+1), dienkripsi ulang dengan kunci & IV sama, lalu dibandingkan. Pada CBC perubahan menjalar ke seluruh citra; pada CTR tidak (karena itu CBC dipakai).
