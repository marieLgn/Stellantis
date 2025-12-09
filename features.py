import numpy as np

def euclid(a, b):
    """Distance euclidienne entre deux points 2D."""
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    return np.linalg.norm(a - b)


# -----------------------------
#      Inter-Pupillary Dist
# -----------------------------

def ipd(landmarks):
    """
    Distance inter-pupillaire approximative (pixels)
    à partir des coins externes des yeux (33, 263).
    """
    L = landmarks
    left_outer  = L[33]
    right_outer = L[263]
    return euclid(left_outer, right_outer)


# -----------------------------
#           E A R
# -----------------------------

def get_eye_points(landmarks, side="right"):
    """
    Renvoie P1..P6 pour l'œil demandé (right/left) suivant le mapping:
    EAR = (||P2-P6|| + ||P3-P5||) / (2 ||P1-P4||)

    Right eye indices : [33, 160, 158, 133, 153, 144]
    Left eye  indices : [362, 385, 387, 263, 373, 380]
    """
    L = landmarks
    if side == "right":
        idx = [33, 160, 158, 133, 153, 144]
    else:  # left
        idx = [362, 385, 387, 263, 373, 380]

    P1, P2, P3, P4, P5, P6 = [L[i] for i in idx]
    return P1, P2, P3, P4, P5, P6


def eye_ear(landmarks):
    """Calcule le EAR moyen des deux yeux."""
    # œil droit
    R_P1, R_P2, R_P3, R_P4, R_P5, R_P6 = get_eye_points(landmarks, "right")
    right_h  = euclid(R_P1, R_P4)
    right_v1 = euclid(R_P2, R_P6)
    right_v2 = euclid(R_P3, R_P5)
    right_ear = (right_v1 + right_v2) / (2.0 * right_h + 1e-8)

    # œil gauche
    L_P1, L_P2, L_P3, L_P4, L_P5, L_P6 = get_eye_points(landmarks, "left")
    left_h  = euclid(L_P1, L_P4)
    left_v1 = euclid(L_P2, L_P6)
    left_v2 = euclid(L_P3, L_P5)
    left_ear = (left_v1 + left_v2) / (2.0 * left_h + 1e-8)

    return (right_ear + left_ear) / 2.0


# -----------------------------
#           M A R
# -----------------------------

def get_mouth_points(landmarks):
    """
    Renvoie les 6 points P1..P6 pour MAR.
    Mapping MediaPipe FaceMesh :
    - P6 = coin gauche (78)
    - P3 = coin droit  (308)
    - P1 = haut gauche (80)
    - P5 = bas gauche  (88)
    - P2 = haut droit  (310)
    - P4 = bas droit   (318)
    """
    L = landmarks

    P6 = L[78]     # coin gauche
    P3 = L[308]    # coin droit
    P1 = L[80]     # haut gauche
    P5 = L[88]     # bas gauche
    P2 = L[310]    # haut droit
    P4 = L[318]    # bas droit

    return P1, P2, P3, P4, P5, P6


def mouth_mar(landmarks):
    """
    MAR = (||P1-P5|| + ||P2-P4||) / (2 ||P6-P3||)
    """
    P1, P2, P3, P4, P5, P6 = get_mouth_points(landmarks)

    vertical_left  = euclid(P1, P5)
    vertical_right = euclid(P2, P4)
    horizontal     = euclid(P6, P3)

    return (vertical_left + vertical_right) / (2.0 * horizontal + 1e-8)


# -----------------------------
#        B R O W S  /  B F I
# -----------------------------

def get_brow_points(landmarks):
    """
    Retourne les points utiles pour les sourcils.
    """

    L = landmarks

    # ---- SOURCIL GAUCHE ----
    L_up_ext = L[70]
    L_up_int = L[105]
    L_dn_ext = L[46]
    L_dn_int = L[55]

    # ---- SOURCIL DROIT ----
    R_up_ext = L[300]
    R_up_int = L[334]
    R_dn_ext = L[276]
    R_dn_int = L[285]

    # points pour la distance entre sourcils (ligne bleue)
    mid_L = L[55]   # interne gauche (paupière/sourcil)
    mid_R = L[285]  # interne droit

    return {
        "L_up_ext": L_up_ext, "L_up_int": L_up_int,
        "L_dn_ext": L_dn_ext, "L_dn_int": L_dn_int,

        "R_up_ext": R_up_ext, "R_up_int": R_up_int,
        "R_dn_ext": R_dn_ext, "R_dn_int": R_dn_int,

        "mid_L": mid_L, "mid_R": mid_R
    }


def brow_bfi(landmarks):
    """
    Brow Furrow Intensity (BFI) simple :
    moyenne des deux distances verticales internes
    (sourcil -> paupière) normalisée par l'IPD.

    BFI grand  ≈ sourcils hauts
    BFI petit ≈ sourcils abaissés / froncés
    """
    B = get_brow_points(landmarks)
    ipd_val = ipd(landmarks)

    left_vert  = euclid(B["L_up_int"], B["L_dn_int"])
    right_vert = euclid(B["R_up_int"], B["R_dn_int"])

    mean_vert = (left_vert + right_vert) / 2.0
    return mean_vert / (ipd_val + 1e-8)
