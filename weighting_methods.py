"""
weighting_methods.py — Metode pembobotan objektif untuk indeks komposit
=========================================================================
Implementasi 3 metode dari Metode_Objective.docx / Comparison_with_Expert.docx:
  1. entropy_weight()          -- Entropy klasik
  2. critic_weight()           -- CRITIC (memperhitungkan korelasi antar-indikator)
  3. improved_entropy_weight() -- IEM (Entropy + moderasi bobot ekstrem)

Semua fungsi menerima matriks indikator X (DataFrame, baris=desa, kolom=indikator,
SEMUA kolom harus "semakin besar semakin baik" / arah positif -- flip dulu kalau
ada indikator yang arahnya kebalik) dan mengembalikan pandas Series bobot
(index=nama kolom, jumlah=1.0).

Dipakai buat MENGGANTI bobot manual (0.4/0.3/0.2/0.1) yang sebelumnya cuma
tebakan, di dua tempat: dalam keaktifan_score dan dalam kelengkapan_usaha_score.
"""
import numpy as np
import pandas as pd

_EPS = 1e-9  # supaya log(0) tidak error & pembagian 0 aman


def _minmax_normalize(X: pd.DataFrame) -> pd.DataFrame:
    """Normalisasi min-max ke [eps, 1] per kolom -- dibutuhkan biar entropy/critic
    bisa dihitung di skala yang sebanding antar indikator (mis. boolean 0/1 vs
    skor kontinu 0-1 sudah sebanding, tapi tetap dinormalisasi ulang untuk jaga-jaga
    kalau skala mentahnya beda)."""
    mn, mx = X.min(), X.max()
    rng = (mx - mn).replace(0, 1)  # kolom konstan -> tidak dibagi 0, hasil jadi 0.5 rata
    return ((X - mn) / rng).clip(lower=_EPS, upper=1.0)


def entropy_weight(X: pd.DataFrame) -> pd.Series:
    """Entropy klasik. Indikator dengan variasi besar antar-desa (informasinya
    'lebih mengejutkan/beragam') dapat bobot lebih besar. RISIKO YANG SUDAH KITA
    TEMUKAN: indikator langka-tapi-ekstrem (mis. artikel_ada_lokal yang cuma
    True di ~5% desa) bisa dapat bobot sangat besar -- itu sebabnya kita
    bandingkan dengan CRITIC & IEM di bawah, bukan langsung dipakai mentah."""
    Xn = _minmax_normalize(X)
    P = Xn / Xn.sum(axis=0)  # proporsi tiap desa terhadap total kolom
    n = len(X)
    e = -(P * np.log(P)).sum(axis=0) / np.log(n)  # entropi tiap kolom (0-1)
    d = 1 - e  # derajat diversifikasi/informasi (kebalikan entropi)
    w = d / d.sum()
    return w.rename("entropy")


def critic_weight(X: pd.DataFrame) -> pd.Series:
    """CRITIC -- mempertimbangkan DUA hal sekaligus: (1) kontras/variasi tiap
    indikator (std), dan (2) KONFLIK/korelasi antar-indikator (indikator yang
    mirip satu sama lain saling 'meredam' bobot masing-masing, tidak digandakan).
    Lebih pas dipakai kalau indikator-indikatornya berkorelasi moderat (persis
    situasi kita: personel/keaktifan/kelengkapan_usaha korelasi ~0.3)."""
    Xn = _minmax_normalize(X)
    std = Xn.std(axis=0, ddof=1)
    corr = Xn.corr()
    conflict = (1 - corr).sum(axis=0)  # makin mirip ke indikator lain, makin kecil nilainya
    C = std * conflict
    w = C / C.sum()
    return w.rename("critic")


def improved_entropy_weight(X: pd.DataFrame, alpha: float = 0.5) -> pd.Series:
    """Improved Entropy Method (IEM) -- versi disederhanakan dari prinsip yang
    dirujuk di rangkuman literatur kalian: MERATAKAN bobot Entropy klasik yang
    kadang terlalu ekstrem (satu indikator langka mendominasi >50% bobot),
    tanpa perlu pakar sungguhan.

    CATATAN JUJUR: ini bukan reproduksi rumus IEM dari satu paper spesifik
    (tidak ada satu formula IEM baku yang universal disepakati) -- ini
    implementasi praktis dari TUJUAN yang sama (moderasi bobot ekstrem) lewat
    power-transform: w_iem = w_entropy^alpha, dinormalisasi ulang. alpha<1
    menekan jarak antar-bobot (bobot besar jadi tidak sebesar itu, bobot kecil
    jadi tidak sekecil itu) -- semakin kecil alpha, semakin rata hasilnya.
    alpha=1 akan identik dengan entropy_weight() biasa (tidak ada moderasi).
    """
    w_entropy = entropy_weight(X)
    w_pow = w_entropy ** alpha
    w = w_pow / w_pow.sum()
    return w.rename("iem")


def compare_methods(X: pd.DataFrame, manual_weights: dict, alpha: float = 0.5) -> pd.DataFrame:
    """Bandingkan bobot manual vs Entropy vs CRITIC vs IEM dalam satu tabel."""
    manual = pd.Series(manual_weights, name="manual")
    result = pd.concat([
        manual,
        entropy_weight(X),
        critic_weight(X),
        improved_entropy_weight(X, alpha=alpha),
    ], axis=1)
    return result.round(4)


def composite_score(X: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Hitung skor komposit = jumlah berbobot, dipakai buat ranking/Spearman check."""
    Xn = _minmax_normalize(X)
    return (Xn * weights[X.columns]).sum(axis=1)
