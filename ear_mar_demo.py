import cv2
import mediapipe as mp
import numpy as np

from features import (
    eye_ear, mouth_mar, brow_bfi,
    get_eye_points, get_mouth_points, get_brow_points
)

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

def to_int(pt):
    return tuple(pt.astype(int))


# --------------------------------------------------------
#               L O O P   W E B C A M
# --------------------------------------------------------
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

        EAR = eye_ear(L)
        MAR = mouth_mar(L)
        BFI = brow_bfi(L)

        # -----------------------------
        #         D R A W   E Y E S
        # -----------------------------
        for side in ["right", "left"]:
            P1, P2, P3, P4, P5, P6 = get_eye_points(L, side)

            P1 = to_int(P1); P2 = to_int(P2)
            P3 = to_int(P3); P4 = to_int(P4)
            P5 = to_int(P5); P6 = to_int(P6)

            # horizontale (bleu)
            cv2.line(frame, P1, P4, (255, 0, 0), 1)
            cv2.circle(frame, P1, 3, (255,0,0), -1)
            cv2.circle(frame, P4, 3, (255,0,0), -1)

            # verticales (vert)
            cv2.line(frame, P2, P6, (0,255,0), 1)
            cv2.line(frame, P3, P5, (0,255,0), 1)

            # points haut (jaune)
            cv2.circle(frame, P2, 3, (0,255,255), -1)
            cv2.circle(frame, P3, 3, (0,255,255), -1)

            # points bas (rouge)
            cv2.circle(frame, P6, 3, (0,0,255), -1)
            cv2.circle(frame, P5, 3, (0,0,255), -1)

        # -----------------------------
        #         D R A W   M O U T H
        # -----------------------------
        P1, P2, P3, P4, P5, P6 = get_mouth_points(L)
        P1 = to_int(P1); P2 = to_int(P2); P3 = to_int(P3)
        P4 = to_int(P4); P5 = to_int(P5); P6 = to_int(P6)

        # horizontale bouche (bleu)
        cv2.line(frame, P6, P3, (255,0,0), 1)
        cv2.circle(frame, P6, 3, (255,0,0), -1)
        cv2.circle(frame, P3, 3, (255,0,0), -1)

        # verticales (vert)
        cv2.line(frame, P1, P5, (0,255,0), 1)
        cv2.line(frame, P2, P4, (0,255,0), 1)

        cv2.circle(frame, P1, 3, (0,255,255), -1)
        cv2.circle(frame, P5, 3, (0,0,255), -1)
        cv2.circle(frame, P2, 3, (0,255,255), -1)
        cv2.circle(frame, P4, 3, (0,0,255), -1)

        # -----------------------------
        #     D R A W   B R O W S
        # -----------------------------
        B = get_brow_points(L)

        def draw_brow(up, dn):
            up = to_int(up)
            dn = to_int(dn)
            cv2.circle(frame, up, 3, (0,255,255), -1)
            cv2.circle(frame, dn, 3, (0,0,255), -1)
            cv2.line(frame, up, dn, (0,255,0), 1)

        # sourcil gauche
        draw_brow(B["L_up_ext"], B["L_dn_ext"])
        draw_brow(B["L_up_int"], B["L_dn_int"])

        # sourcil droit
        draw_brow(B["R_up_ext"], B["R_dn_ext"])
        draw_brow(B["R_up_int"], B["R_dn_int"])

        # distance centrale entre sourcils (ligne bleue)
        cv2.circle(frame, to_int(B["mid_L"]), 3, (255,0,0), -1)
        cv2.circle(frame, to_int(B["mid_R"]), 3, (255,0,0), -1)
        cv2.line(frame, to_int(B["mid_L"]), to_int(B["mid_R"]), (255,0,0), 1)

        # -----------------------------
        #   T E X T E S   E A R / M A R / B F I
        # -----------------------------
        cv2.putText(frame, f"EAR : {EAR:.3f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(frame, f"MAR : {MAR:.3f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(frame, f"BFI : {BFI:.3f}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    cv2.imshow("EAR / MAR / BFI Demo", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
