# UAS Kriptografi — Konstruksi S-box dengan Machine Learning (DRAF ±40%)

## Status progres

| Tahap | Status |
|---|---|
| 1. Konstruksi S-box (ruang afin + pencarian ML) | ✅ selesai (draf) |
| 2. Pengujian S-box (NL, SAC, BIC-NL, BIC-SAC, LAP, DAP) vs AES | ✅ selesai |
| 3. AES dengan S-box custom + inverse S-box, mode CBC/CTR | ⏳ belum |
| 4. Enkripsi citra | ⏳ belum |
| 5. Analisis citra (entropi, NPCR, UACI, histogram) | ⏳ belum |
| 6. Aplikasi Streamlit | 🟡 sebagian (bagian S-box sudah, bagian citra belum) |
| 7. Laporan | ⏳ belum (sebagian bahan ada di README ini) |

## Struktur file

```
gf.py          aritmetika GF(2^8), 30 polinomial irreducible, matriks afin, build_sbox, inverse_sbox
metrics.py     fungsi penilai: balance, bijektif, NL, SAC, BIC-NL, BIC-SAC, LAP, DAP + fitness
search_ml.py   pencarian berbasis surrogate (Random Forest) + baseline random search
app.py         aplikasi Streamlit (cara kerja S-box, coba S-box manual, pencarian ML + hasil uji)
requirements.txt
results/
  best_sbox.json     S-box, inverse S-box, parameter (A, polinomial, konstanta), semua metrik
  sbox_table.txt     tabel 16x16 (hex)
  convergence.csv    log per iterasi (fitness terbaik ML vs random, korelasi Spearman model)
```

**Aplikasi Streamlit:**
```
pip install -r requirements.txt
streamlit run app.py
```
Deploy: upload folder ini ke GitHub, lalu di share.streamlit.io pilih repo tersebut dengan `app.py` sebagai main file.

**Tanpa Streamlit (terminal):** `python search_ml.py --iters 40 --seed 42` (sekitar 1 menit).

## Metode

**Ruang pencarian:** S(x) = A · x⁻¹ ⊕ c di GF(2⁸)
- A: matriks biner 8×8 yang invertible di GF(2), supaya S-box pasti bijektif dan balance
- p: salah satu dari 30 polinomial irreducible derajat 8
- c: konstanta. Nilai ini tidak memengaruhi metrik apa pun, jadi dipilih setelah pencarian supaya S-box tidak punya titik tetap (S(x)=x atau S(x)=~x)

**Kenapa fitness hanya SAC dan BIC-SAC:** NL, BIC-NL, LAP, dan DAP tidak berubah oleh transformasi afin yang invertible, jadi semua kandidat di ruang ini otomatis mendapat NL 112, LAP 0,0625, dan DAP 0,015625. Yang membedakan kandidat adalah SAC dan BIC-SAC:

fitness = |SAC_avg − 0.5| + |BICSAC_avg − 0.5| + 0.25·max|SAC_ij − 0.5| + 0.25·max deviasi BIC-SAC   (semakin kecil semakin bagus)

**Pendekatan ML (supervised, surrogate-assisted):**
1. 500 kandidat acak dievaluasi secara eksak sebagai dataset awal.
2. Random Forest dilatih untuk memprediksi fitness dari fitur kandidat (64 bit matriks, one-hot polinomial, bobot baris).
3. Di setiap iterasi, dibangkitkan 3000 kandidat (80% mutasi dari elite, 20% acak). Model menyaring kandidat itu, 50 teratas dievaluasi eksak, lalu model dilatih ulang (active learning).
4. Mutasi dijaga tetap invertible: XOR antar baris, tukar baris, ganti polinomial, dan flip bit dengan cek rank.

## Hasil sementara (seed 42, 2500 evaluasi eksak)

Parameter: p = 0x12B, c = 0x10, titik tetap = 0. Matriks A ada di `best_sbox.json`.

| Metrik | Target | S-box baru | AES |
|---|---|---|---|
| Bijektif / Balance | wajib | ✓ / ✓ | ✓ / ✓ |
| NL (min) | 112 | 112 | 112 |
| SAC (rata-rata) | 0,5 | **0,49976** | 0,50488 |
| BIC-NL (min) | 112 | 112 | 112 |
| BIC-SAC (rata-rata) | 0,5 | **0,50000** | 0,50460 |
| LAP | 0,0625 | 0,0625 | 0,0625 |
| DAP | 0,015625 | 0,015625 | 0,015625 |
| Fitness | kecil | **0,02759** | 0,04074 |

Baseline random search dengan jumlah evaluasi yang sama mendapat fitness 0,02829, sedikit di bawah ML.

## Catatan untuk kelompok

- Selisih ML dan random search masih kecil, dan ML sudah menemukan solusi terbaiknya di iterasi ke-2. Untuk laporan, sebaiknya jalankan beberapa seed dan buat grafik dari `convergence.csv`. Opsi lain: perketat fitness, misalnya targetkan semua SAC_ij di rentang 0,47–0,53.
- Kualitas model (korelasi Spearman antara prediksi dan nilai eksak) naik dari sekitar 0 menjadi 0,75–0,90 di akhir. Ini menunjukkan model memang belajar.
- Alternatif reinforcement learning (agent membalik bit matriks, reward = penurunan fitness) bisa ditambahkan sebagai pembanding.
- Untuk tahap 5: di mode CTR, perubahan 1 piksel hanya mengubah 1 byte ciphertext, jadi NPCR/UACI akan jelek. Pakai CBC dan ubah piksel pertama, atau enkripsi dua putaran.
- Konfirmasi ke dosen bahwa ruang afin + ML boleh dipakai (tahapan di soal menyebut GA/SA dengan representasi permutasi).
