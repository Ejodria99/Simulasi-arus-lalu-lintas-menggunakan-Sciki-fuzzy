
import numpy as np
import skfuzzy as fuzz
import matplotlib.pyplot as plt


# ==========================================================
# 1. INPUT CRISP
# ==========================================================

print("=== SISTEM FUZZY LALU LINTAS ===")

A_name = "Kepadatan kendaraan"
B_name = "Kecepatan rata-rata"

nilai_A = float(input(f"{A_name} = "))
nilai_B = float(input(f"{B_name} = "))


# ==========================================================
# 2. UNIVERSE
# ==========================================================

A_universe = np.arange(0, 101, 1)
B_universe = np.arange(0, 61, 1)
C_universe = np.arange(0, 81, 1)


# ==========================================================
# 3. MEMBERSHIP FUNCTION A
# ==========================================================

A = {

    "Longgar":
        fuzz.trapmf(A_universe, [0, 0, 15, 35]),

    "Sedang":
        fuzz.trimf(A_universe, [20, 50, 80]),

    "Padat":
        fuzz.trapmf(A_universe, [65, 85, 100, 100])

}


# ==========================================================
# 4. MEMBERSHIP FUNCTION B
# ==========================================================

B = {

    "Lambat":
        fuzz.trapmf(B_universe, [0, 0, 10, 25]),

    "Sedang":
        fuzz.trimf(B_universe, [20, 30, 40]),

    "Cepat":
        fuzz.trapmf(B_universe, [35, 50, 60, 60])

}


# ==========================================================
# 5. MEMBERSHIP FUNCTION C
# ==========================================================

C = {

    "Lancar":
        fuzz.trapmf(C_universe, [0, 0, 10, 20]),

    "Lancar Merayap":
        fuzz.trimf(C_universe, [15, 25, 45]),

    "Padat Merayap":
        fuzz.trimf(C_universe, [40, 60, 70]),

    "Macet":
        fuzz.trapmf(C_universe, [65, 70, 80, 80])

}


# ==========================================================
# 6. FUZZIFIKASI A
# ==========================================================

fuzzy_A = {}

print("\n=== FUZZIFIKASI A ===")

for nama, mf in A.items():

    mu = fuzz.interp_membership(
        A_universe,
        mf,
        nilai_A
    )

    fuzzy_A[nama] = mu

    print(f"{nama:<20} = {mu:.4f}")


# ==========================================================
# 7. FUZZIFIKASI B
# ==========================================================

fuzzy_B = {}

print("\n=== FUZZIFIKASI B ===")

for nama, mf in B.items():

    mu = fuzz.interp_membership(
        B_universe,
        mf,
        nilai_B
    )

    fuzzy_B[nama] = mu

    print(f"{nama:<20} = {mu:.4f}")


# ==========================================================
# 8. RULE BASE
# ==========================================================

rules = [

    ("Padat", "Cepat", "Lancar Merayap"),
    ("Padat", "Sedang", "Padat Merayap"),
    ("Padat", "Lambat", "Macet"),

    ("Sedang", "Cepat", "Lancar Merayap"),
    ("Sedang", "Sedang", "Lancar Merayap"),
    ("Sedang", "Lambat", "Padat Merayap"),

    ("Longgar", "Cepat", "Lancar"),
    ("Longgar", "Sedang", "Lancar Merayap"),
    ("Longgar", "Lambat", "Lancar Merayap")

]


# ==========================================================
# 9. INFERENSI
# ==========================================================

print("\n=== INFERENSI ===")

hasil_rule = []

for i, (a, b, c) in enumerate(rules, start=1):

    mu_A = fuzzy_A[a]
    mu_B = fuzzy_B[b]

    # AND = MIN
    alpha = min(mu_A, mu_B)

    hasil_rule.append((a, b, c, alpha))

    print(
        f"Rule {i:02d}: "
        f"IF {a} AND {b} "
        f"THEN {c} "
        f"-> alpha = {alpha:.4f}"
    )


# ==========================================================
# 10. AGREGASI OUTPUT C
# ==========================================================

print("\n=== AGREGASI C ===")

agregasi_C = np.zeros_like(C_universe, dtype=float)

for a, b, c, alpha in hasil_rule:

    # IMPLICATION = MIN
    output_rule = np.fmin(
        alpha,
        C[c]
    )

    # AGGREGATION = MAX
    agregasi_C = np.fmax(
        agregasi_C,
        output_rule
    )


print("Maksimum agregasi:", agregasi_C.max())
print("Total agregasi:", agregasi_C.sum())


# ==========================================================
# 11. DEFUZZIFIKASI
# ==========================================================

if agregasi_C.max() == 0:

    raise ValueError(
        "Agregasi C kosong. Periksa input dan rule base."
    )

nilai_C = fuzz.defuzz(
    C_universe,
    agregasi_C,
    'centroid'
)


# ==========================================================
# 12. HASIL AKHIR
# ==========================================================

print("\n=== HASIL AKHIR ===")

print(f"{A_name} = {nilai_A}")
print(f"{B_name} = {nilai_B}")

print(f"\nC (crisp) = {nilai_C:.4f}")

# MENCARI RULE DENGAN ALPHA TERTINGGI
rule_tertinggi = max(
    hasil_rule,
    key=lambda x: x[3]
)

kepadatan, kecepatan, kondisi, alfa = rule_tertinggi

print(f"\nKondisi jalanan sepertinya: {kondisi}")
print(f"Rule aktif tertinggi: {alfa:.4f}")
print(f"Berdasarkan: IF {kepadatan} AND {kecepatan} THEN {kondisi}")# 

#==========================================================
# 13. GRAFIK FUZZY A
# ==========================================================

plt.figure()

for nama, mf in A.items():
    plt.plot(A_universe, mf, label=nama)

plt.axvline(
    nilai_A,
    linestyle="--",
    label=f"A = {nilai_A:.2f}"
)

plt.xlabel("A (Kepadatan Kendaraan)")
plt.ylabel("Derajat Keanggotaan")
plt.title("Fungsi Keanggotaan Fuzzy A")
plt.legend()
plt.grid(True)


# ==========================================================
# 14. GRAFIK FUZZY B
# ==========================================================

plt.figure()

for nama, mf in B.items():
    plt.plot(B_universe, mf, label=nama)

plt.axvline(
    nilai_B,
    linestyle="--",
    label=f"B = {nilai_B:.2f}"
)

plt.xlabel("B (Kecepatan Rata-rata)")
plt.ylabel("Derajat Keanggotaan")
plt.title("Fungsi Keanggotaan Fuzzy B")
plt.legend()
plt.grid(True)


# ==========================================================
# 15. GRAFIK FUZZY C
# ==========================================================

plt.figure()

for nama, mf in C.items():
    plt.plot(C_universe, mf, label=nama)

plt.plot(
    C_universe,
    agregasi_C,
    linewidth=3,
    label="Agregasi"
)

plt.axvline(
    nilai_C,
    linestyle="--",
    label=f"C = {nilai_C:.2f}"
)

plt.xlabel("C (Kondisi Lalu Lintas)")
plt.ylabel("Derajat Keanggotaan")
plt.title("Agregasi Fuzzy C")
plt.legend()
plt.grid(True)


# ==========================================================
# 16. TAMPILKAN GRAFIK
# ==========================================================

plt.show()