import cv2
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True
)

cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()

    if not success:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    status = "Looking Forward"

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            nose = face_landmarks.landmark[1]

            x = int(nose.x * frame.shape[1])

            cv2.circle(frame, (x, int(nose.y * frame.shape[0])), 5, (0, 255, 0), -1)

            if nose.x < 0.40:
                status = "Looking Left"

            elif nose.x > 0.60:
                status = "Looking Right"

            else:
                status = "Looking Forward"

    cv2.putText(
        frame,
        status,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Attention Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()