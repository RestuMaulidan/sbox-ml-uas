"""
aes_custom.py — AES-128 dengan S-box yang bisa diganti.

- SubBytes (dan SubWord di key expansion) memakai S-box custom
- Dekripsi memakai inverse S-box
- ShiftRows, MixColumns (GF(2^8) mod 0x11B), AddRoundKey tetap sesuai standar AES
- Mode operasi: CBC (default, dipakai untuk citra) dan CTR. ECB sengaja tidak disediakan.

Uji kebenaran: `python aes_custom.py` (vektor uji FIPS-197 Appendix C.1).
"""
import numpy as np

from gf import AES_SBOX, gf_mul, inverse_sbox

RCON = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36]
_MUL = {m: gf_mul(np.arange(256), m, 0x11B).astype(np.uint8) for m in (2, 3, 9, 11, 13, 14)}

# State 16 byte disusun per kolom (indeks = baris + 4*kolom), seperti FIPS-197.
_SHIFT = np.array([r + 4 * ((c + r) % 4) for c in range(4) for r in range(4)])
_INV_SHIFT = np.argsort(_SHIFT)


class AES128:
    def __init__(self, key: bytes, sbox=None):
        if len(key) != 16:
            raise ValueError("Kunci AES-128 harus 16 byte")
        self.sbox = np.asarray(AES_SBOX if sbox is None else sbox, dtype=np.uint8)
        if sorted(self.sbox.tolist()) != list(range(256)):
            raise ValueError("S-box harus permutasi 0-255 (bijektif)")
        self.inv_sbox = inverse_sbox(self.sbox).astype(np.uint8)
        self.round_keys = self._expand_key(key)          # (11, 16)

    # ------------------------------------------------------------ key schedule
    def _expand_key(self, key):
        w = [list(key[4 * i:4 * i + 4]) for i in range(4)]
        for i in range(4, 44):
            t = list(w[i - 1])
            if i % 4 == 0:
                t = t[1:] + t[:1]                         # RotWord
                t = [int(self.sbox[b]) for b in t]        # SubWord (S-box custom)
                t[0] ^= RCON[i // 4 - 1]
            w.append([a ^ b for a, b in zip(w[i - 4], t)])
        return np.array([sum(w[4 * r:4 * r + 4], []) for r in range(11)], dtype=np.uint8)

    # ------------------------------------------------------------ transformasi
    @staticmethod
    def _mix_columns(s):
        a = s.reshape(-1, 4, 4)                           # (blok, kolom, baris)
        a0, a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
        m2, m3 = _MUL[2], _MUL[3]
        return np.stack([m2[a0] ^ m3[a1] ^ a2 ^ a3,
                         a0 ^ m2[a1] ^ m3[a2] ^ a3,
                         a0 ^ a1 ^ m2[a2] ^ m3[a3],
                         m3[a0] ^ a1 ^ a2 ^ m2[a3]], axis=-1).reshape(-1, 16)

    @staticmethod
    def _inv_mix_columns(s):
        a = s.reshape(-1, 4, 4)
        a0, a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
        m9, m11, m13, m14 = _MUL[9], _MUL[11], _MUL[13], _MUL[14]
        return np.stack([m14[a0] ^ m11[a1] ^ m13[a2] ^ m9[a3],
                         m9[a0] ^ m14[a1] ^ m11[a2] ^ m13[a3],
                         m13[a0] ^ m9[a1] ^ m14[a2] ^ m11[a3],
                         m11[a0] ^ m13[a1] ^ m9[a2] ^ m14[a3]], axis=-1).reshape(-1, 16)

    def encrypt_blocks(self, blocks):
        """Enkripsi banyak blok 16 byte sekaligus: array (N,16) uint8."""
        s = blocks ^ self.round_keys[0]
        for r in range(1, 10):
            s = self._mix_columns(self.sbox[s][:, _SHIFT]) ^ self.round_keys[r]
        return self.sbox[s][:, _SHIFT] ^ self.round_keys[10]

    def decrypt_blocks(self, blocks):
        s = blocks ^ self.round_keys[10]
        for r in range(9, 0, -1):
            s = self._inv_mix_columns(self.inv_sbox[s[:, _INV_SHIFT]] ^ self.round_keys[r])
        return self.inv_sbox[s[:, _INV_SHIFT]] ^ self.round_keys[0]

    # ------------------------------------------------------------ padding PKCS#7
    @staticmethod
    def _pad(data):
        n = 16 - len(data) % 16
        return np.concatenate([data, np.full(n, n, dtype=np.uint8)])

    @staticmethod
    def _unpad(data):
        n = int(data[-1])
        if not 1 <= n <= 16 or np.any(data[-n:] != n):
            raise ValueError("Padding tidak valid (kunci/IV salah?)")
        return data[:-n]

    # ------------------------------------------------------------ mode CBC
    def cbc_encrypt(self, data, iv: bytes):
        """C_i = E(P_i XOR C_(i-1)), C_0 = IV. Berurutan, perubahan menjalar ke blok berikutnya."""
        blocks = self._pad(np.asarray(data, dtype=np.uint8).ravel()).reshape(-1, 16)
        out = np.empty_like(blocks)
        prev = np.frombuffer(iv, dtype=np.uint8)[None, :]
        for i in range(len(blocks)):
            prev = self.encrypt_blocks(blocks[i:i + 1] ^ prev)
            out[i] = prev[0]
        return out.ravel()

    def cbc_decrypt(self, data, iv: bytes):
        """P_i = D(C_i) XOR C_(i-1). Bisa dihitung paralel untuk semua blok."""
        c = np.asarray(data, dtype=np.uint8).reshape(-1, 16)
        prevs = np.vstack([np.frombuffer(iv, dtype=np.uint8)[None, :], c[:-1]])
        return self._unpad((self.decrypt_blocks(c) ^ prevs).ravel())

    # ------------------------------------------------------------ mode CTR
    def ctr_crypt(self, data, nonce: bytes):
        """Keystream = E(nonce(8 byte) || counter(8 byte)). Enkripsi = dekripsi."""
        d = np.asarray(data, dtype=np.uint8).ravel()
        n = (len(d) + 15) // 16
        ctr = np.zeros((n, 16), dtype=np.uint8)
        ctr[:, :8] = np.frombuffer(nonce, dtype=np.uint8)[:8]
        idx = np.arange(n, dtype=np.uint64)
        for k in range(8):
            ctr[:, 15 - k] = ((idx >> np.uint64(8 * k)) & np.uint64(0xFF)).astype(np.uint8)
        return d ^ self.encrypt_blocks(ctr).ravel()[:len(d)]

    def encrypt(self, data, iv: bytes, mode="CBC"):
        return self.cbc_encrypt(data, iv) if mode == "CBC" else self.ctr_crypt(data, iv)

    def decrypt(self, data, iv: bytes, mode="CBC"):
        return self.cbc_decrypt(data, iv) if mode == "CBC" else self.ctr_crypt(data, iv)


def self_test():
    """Vektor uji FIPS-197 Appendix C.1 + round-trip S-box custom."""
    key = bytes(range(16))
    pt = np.frombuffer(bytes.fromhex("00112233445566778899aabbccddeeff"), dtype=np.uint8)[None, :]
    aes = AES128(key)
    ct = aes.encrypt_blocks(pt)
    assert ct.tobytes().hex() == "69c4e0d86a7b0430d8cdb78070b4c55a", ct.tobytes().hex()
    assert np.array_equal(aes.decrypt_blocks(ct), pt)
    return ct.tobytes().hex()


if __name__ == "__main__":
    import json
    print("FIPS-197 C.1 :", self_test(), "OK")
    sbox = json.load(open("results/best_sbox.json"))["sbox"]
    aes = AES128(bytes(range(16)), sbox)
    data = np.random.default_rng(0).integers(0, 256, 1000, dtype=np.uint8)
    for mode in ("CBC", "CTR"):
        assert np.array_equal(aes.decrypt(aes.encrypt(data, bytes(16), mode), bytes(16), mode), data)
    print("Round-trip CBC & CTR dengan S-box custom OK")
