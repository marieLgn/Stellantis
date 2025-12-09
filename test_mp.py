import cv2
import mediapipe as mp

mp_face = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = mp_face.process(rgb)

    if res.multi_face_landmarks:
        for lm in res.multi_face_landmarks:
            h, w, _ = frame.shape
            for p in lm.landmark:
                x, y = int(p.x * w), int(p.y * h)
                cv2.circle(frame, (x, y), 1, (0,255,0), -1)

    cv2.imshow("MediaPipe FaceMesh Test", frame)

    if cv2.waitKey(1) == 27:  # ESC pour quitter
        break

cap.release()
cv2.destroyAllWindows()
