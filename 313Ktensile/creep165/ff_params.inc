# ============================================================
# ff_params.inc
# OPLS-AA Force Field Parameters for PMMA
#
# Atom types (10):
#   1  C1     backbone CH2 carbon     (opls_136, q = -0.12)
#   2  C2     quaternary backbone C   (opls_139, q =  0.00)
#   3  C3     alpha-methyl carbon     (opls_135, q = -0.18)
#   4  C4     carbonyl carbon C=O     (opls_465, q = +0.51)
#   5  O1     carbonyl oxygen =O      (opls_466, q = -0.43)
#   6  O2     ester oxygen -O-        (opls_467, q = -0.33)
#   7  C5     methoxy carbon O-CH3    (opls_468, q = +0.16)
#   8  H1,H2  H on backbone CH2       (opls_140, q = +0.06)
#   9  H3-H5  H on alpha-methyl       (opls_140, q = +0.06)
#   10 H6-H8  H on methoxy            (charge of opls_469, q = +0.03;
#                                      LJ terms of opls_140)
#
# Charges (in e) are listed for reference. LAMMPS reads them from
# the restart file. Each 15-atom repeat unit is neutral.
#
# Include this file AFTER setting pair_style, bond_style,
# angle_style, dihedral_style, improper_style.
# ============================================================

# ---- Pair Coefficients (LJ: epsilon sigma) ----
pair_coeff  1  1   0.066  3.50   # C1  backbone CH2
pair_coeff  2  2   0.066  3.50   # C2  quaternary C
pair_coeff  3  3   0.066  3.50   # C3  alpha-methyl
pair_coeff  4  4   0.105  3.75   # C4  carbonyl C
pair_coeff  5  5   0.210  2.96   # O1  carbonyl O
pair_coeff  6  6   0.170  3.00   # O2  ester O
pair_coeff  7  7   0.066  3.50   # C5  methoxy C
pair_coeff  8  8   0.030  2.50   # H   backbone
pair_coeff  9  9   0.030  2.50   # H   methyl
pair_coeff 10 10   0.030  2.50   # H   methoxy

# ---- Bond Coefficients (harmonic: K r0) ----
# 7 bond types
bond_coeff  1   268.0  1.529    # C1-C2  backbone C-C
bond_coeff  2   268.0  1.529    # C2-C3  methyl C-C
bond_coeff  3   317.0  1.522    # C2-C4  C-C(=O)
bond_coeff  4   570.0  1.229    # C4=O1  carbonyl C=O
bond_coeff  5   214.0  1.327    # C4-O2  ester C-O
bond_coeff  6   320.0  1.410    # O2-C5  methoxy O-CH3
bond_coeff  7   340.0  1.090    # C-H    all C-H bonds

# ---- Angle Coefficients (harmonic: K theta0) ----
# 9 angle types
angle_coeff  1   33.0  107.8    # H-C-H     (sp3, all CH2/CH3)
angle_coeff  2   37.5  110.7    # H-C-C     (sp3)
angle_coeff  3   58.35 112.7    # C-C-C     (sp3, backbone)
angle_coeff  4   63.0  111.1    # C-C-C=O   (sp3-sp2)
angle_coeff  5   80.0  125.4    # C-C(=O)=O (CT-C-O)
angle_coeff  6   70.0  111.4    # C-C(=O)-O (CT-C-OS)
angle_coeff  7   83.0  123.4    # O=C-O     (O-C-OS)
angle_coeff  8   83.0  116.9    # C-O-C     (C-OS-CT, ester)
angle_coeff  9   35.0  109.5    # H-C-O     (HC-CT-OS)

# ---- Dihedral Coefficients (OPLS: K1 K2 K3 K4) ----
# 9 dihedral types
dihedral_coeff  1   0.000   0.000   0.366  0.000   # H-CT-CT-CT
dihedral_coeff  2   0.000   0.000   0.000  0.000   # H-CT-CT-C
dihedral_coeff  3   1.740  -0.157   0.279  0.000   # CT-CT-CT-CT (backbone)
dihedral_coeff  4   0.000   0.000  -0.372  0.000   # CT-CT-CT-C
dihedral_coeff  5   0.000   0.000   0.000  0.000   # CT-CT-C-O
dihedral_coeff  6   1.000   0.546   0.450  0.000   # CT-CT-C-OS
dihedral_coeff  7   0.650   6.800   0.000  0.000   # CT-C-OS-CT
dihedral_coeff  8   0.000   6.089   0.000  0.000   # O-C-OS-CT
dihedral_coeff  9   0.000   0.000   0.760  0.000   # C-OS-CT-H

# ---- Improper Coefficients (cvff: K d n) ----
# 1 improper type: C4 sp2 planarity
improper_coeff  1   10.5  -1  2   # C4 carbonyl planarity
