import cv2
import sqlite3
from datetime import datetime
import numpy as np
from tensorflow.keras.models import load_model

# Load Model
model = load_model("models/face_model.keras")

# Since your model has only one class
LABELS = ["Partha"]

# Face Detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Attendance Function
def mark_attendance(name):

    conn = sqlite3.connect("classroom.db")
    cursor = conn.cursor()

    now = datetime.now()

    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    cursor.execute(
        """
        INSERT INTO attendance
        (student_name,date,time)
        VALUES (?,?,?)
        """,
        (name, date, time)
    )

    conn.commit()
    conn.close()


attendance_marked = False

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_cascade.detectMultiScale(
        gray,
        1.3,
        5
    )

    for (x, y, w, h) in faces:

        face = frame[y:y+h, x:x+w]

        face = cv2.resize(
            face,
            (128, 128)
        )

        face = face.astype("float32") / 255.0

        face = np.expand_dims(
            face,
            axis=0
        )

        prediction = model.predict(
            face,
            verbose=0
        )

        confidence = float(
            np.max(prediction)
        )

        predicted_name = LABELS[
            np.argmax(prediction)
        ]

        if confidence > 0.50:

            color = (0, 255, 0)

            if not attendance_marked:
                mark_attendance(
                    predicted_name
                )
                attendance_marked = True

        else:

            predicted_name = "Unknown"
            color = (0, 0, 255)

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            color,
            2
        )

        cv2.putText(
            frame,
            f"{predicted_name} {confidence:.2f}",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    cv2.imshow(
        "Face Recognition Attendance",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()