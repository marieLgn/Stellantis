import time
import cv2
import mediapipe as mp
import numpy as np

from features import (
    eye_ear, mouth_mar, brow_bfi,
    get_eye_points, get_mouth_points, get_brow_points
)

# -----------------------------
#   PARAMÈTRES GLOBAUX
# -----------------------------
CALIB_SECONDS = 10
ALPHA = 0.2                   # lissage EWMA du score
W_EAR = 0.4                    # poids yeux (yeux plus fermés)
W_MAR = 0.3                    # poids bouche (plus ouverte)
W_BFI = 0.3                    # poids sourcils (plus froncés)
INCONF_IN = 1.0                # seuil entrée inconfort (z-score combiné)
INCONF_OUT = 0.7               # seuil sortie (hystérésis)


class EWMA:
    def __init__(self, alpha=0.2):
        self.alpha = alpha
        self.state = None
    def __call__(self, x):
        if self.state is None:
            self.state = x
        else:
            self.state = self.alpha * x + (1 - self.alpha) * self.state
        return self.state


def to_int(pt):
    return tuple(pt.astype(int))


mp_face = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Webcam non détectée")

# =============================
#      PHASE DE CALIBRATION
# =============================
print(f"Calibration NEUTRE pendant {CALIB_SECONDS} secondes...")
vals = []

t0 = time.time()
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = mp_face.process(rgb)

    remaining = max(0, CALIB_SECONDS - (time.time() - t0))

    if res.multi_face_landmarks:
        lm = res.multi_face_landmarks[0].landmark
        L = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)

        EAR = eye_ear(L)
        MAR = mouth_mar(L)
        BFI = brow_bfi(L)
        vals.append([EAR, MAR, BFI])

        cv2.putText(frame, "CALIBRATION NEUTRE",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
        cv2.putText(frame, f"Regarde la camera, visage neutre. Temps restant : {remaining:4.1f}s",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 2)
    else:
        cv2.putText(frame, "CALIBRATION - visage non detecte",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

    cv2.imshow("Calibration", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break
    if time.time() - t0 >= CALIB_SECONDS:
        break

cv2.destroyWindow("Calibration")

if len(vals) == 0:
    cap.release()
    cv2.destroyAllWindows()
    raise RuntimeError("Calibration impossible (aucun visage). Réessaie plus proche de la caméra :)")

vals = np.array(vals)
mu = vals.mean(axis=0)      # [mu_EAR, mu_MAR, mu_BFI]
sigma = vals.std(axis=0) + 1e-6
mu_EAR, mu_MAR, mu_BFI = mu
sd_EAR, sd_MAR, sd_BFI = sigma

print("Calibration terminee.")
print(f"EAR0={mu_EAR:.3f}, MAR0={mu_MAR:.3f}, BFI0={mu_BFI:.3f}")

# =============================
#      BOUCLE PRINCIPALE
# =============================
smooth_score = EWMA(ALPHA)
state = "NEUTRE"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = mp_face.process(rgb)

    if res.multi_face_landmarks:
        lm = res.multi_face_landmarks[0].landmark
        L = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)

        # ---- features ----
        EAR = eye_ear(L)
        MAR = mouth_mar(L)
        BFI = brow_bfi(L)

        # ---- z-scores dirigés ----
        # yeux plus fermés que neutre => inconfort
        z_ear_low  = max(0.0, (mu_EAR - EAR) / sd_EAR)
        # bouche plus ouverte que neutre
        z_mar_high = max(0.0, (MAR - mu_MAR) / sd_MAR)
        # sourcils plus bas/fronces que neutre
        z_bfi_low  = max(0.0, (mu_BFI - BFI) / sd_BFI)

        raw_score = (W_EAR * z_ear_low +
                     W_MAR * z_mar_high +
                     W_BFI * z_bfi_low)
        S = smooth_score(raw_score)

        # ---- decision NEUTRE / INCONFORT (hysteresis) ----
        if state == "NEUTRE" and S >= INCONF_IN:
            state = "INCONFORT"
        elif state == "INCONFORT" and S <= INCONF_OUT:
            state = "NEUTRE"

        # =======================
        #   DESSIN GEOMETRIE
        # =======================
        # yeux
        for side in ["right", "left"]:
            P1, P2, P3, P4, P5, P6 = get_eye_points(L, side)
            P1 = to_int(P1); P2 = to_int(P2)
            P3 = to_int(P3); P4 = to_int(P4)
            P5 = to_int(P5); P6 = to_int(P6)
            cv2.line(frame, P1, P4, (255,0,0), 1)
            cv2.line(frame, P2, P6, (0,255,0), 1)
            cv2.line(frame, P3, P5, (0,255,0), 1)
            for p in [P1,P2,P3,P4,P5,P6]:
                cv2.circle(frame, p, 2, (255,255,0), -1)

        # bouche
        M1, M2, M3, M4, M5, M6 = get_mouth_points(L)
        M1 = to_int(M1); M2 = to_int(M2); M3 = to_int(M3)
        M4 = to_int(M4); M5 = to_int(M5); M6 = to_int(M6)
        cv2.line(frame, M6, M3, (255,0,0), 1)
        cv2.line(frame, M1, M5, (0,255,0), 1)
        cv2.line(frame, M2, M4, (0,255,0), 1)

        # sourcils
        B = get_brow_points(L)
        def draw_brow(up, dn):
            up = to_int(up); dn = to_int(dn)
            cv2.circle(frame, up, 2, (0,255,255), -1)
            cv2.circle(frame, dn, 2, (0,0,255), -1)
            cv2.line(frame, up, dn, (0,255,0), 1)
        draw_brow(B["L_up_int"], B["L_dn_int"])
        draw_brow(B["R_up_int"], B["R_dn_int"])
        cv2.line(frame, to_int(B["mid_L"]), to_int(B["mid_R"]), (255,0,0), 1)

        # ---- textes ----
        cv2.putText(frame, f"EAR={EAR:.3f}  MAR={MAR:.3f}  BFI={BFI:.3f}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
        cv2.putText(frame, f"S_inconf={S:.2f}",
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

        color = (0,255,0) if state=="NEUTRE" else (0,0,255)
        cv2.putText(frame, f"ETAT : {state}",
                    (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    else:
        cv2.putText(frame, "Visage non detecte",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

    cv2.imshow("Thermal Neutral vs Discomfort (rules)", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
