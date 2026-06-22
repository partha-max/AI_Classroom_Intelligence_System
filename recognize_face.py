import cv2
import numpy as np
import json
import sqlite3
from datetime import datetime
from tensorflow.keras.models import load_model

# ======================================
# LOAD MODEL
# ======================================

model = load_model("models/face_model.keras")

# ======================================
# LOAD LABELS
# ======================================

with open("models/labels.json", "r") as f:
    LABELS = json.load(f)

print("Loaded Labels:", LABELS)

# ======================================
# FACE DETECTOR
# ======================================

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# ======================================
# ATTENDANCE TABLE
# ======================================

conn = sqlite3.connect("classroom.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS attendance(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_name TEXT,
    date TEXT,
    time TEXT
)
""")

conn.commit()
conn.close()

# ======================================
# ATTENDANCE FUNCTION
# ======================================

marked_students = set()

def mark_attendance(name):

    if name in marked_students:
        return

    try:

        conn = sqlite3.connect("classroom.db")
        cursor = conn.cursor()

        now = datetime.now()

        cursor.execute(
            """
            INSERT INTO attendance
            (student_name,date,time)
            VALUES (?,?,?)
            """,
            (
                name,
                now.strftime("%Y-%m-%d"),
                now.strftime("%H:%M:%S")
            )
        )

        conn.commit()
        conn.close()

        marked_students.add(name)

        print(f"Attendance Marked: {name}")

    except Exception as e:

        print("Database Error:", e)

# ======================================
# CAMERA
# ======================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Cannot Open Camera")
    exit()

# ======================================
# MAIN LOOP
# ======================================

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
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(50, 50)
    )

    for (x, y, w, h) in faces:

        face = frame[y:y+h, x:x+w]

        try:

            face = cv2.resize(
                face,
                (128, 128)
            )

            face = face.astype(
                "float32"
            ) / 255.0

            face = np.expand_dims(
                face,
                axis=0
            )

            prediction = model.predict(
                face,
                verbose=0
            )

            predicted_class = int(
                np.argmax(prediction)
            )

            confidence = float(
                np.max(prediction)
            )

            predicted_name = LABELS.get(
                str(predicted_class),
                "Unknown"
            )

            # Confidence threshold
            if confidence < 0.50:
                predicted_name = "Unknown"
                color = (0, 0, 255)
            else:
                color = (0, 255, 0)
                mark_attendance(predicted_name)

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            cv2.putText(
                frame,
                f"{predicted_name} ({confidence:.2f})",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

        except Exception as e:

            print("Face Error:", e)

    cv2.imshow(
        "Face Recognition Attendance",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ======================================
# CLEANUP
# ======================================

cap.release()
cv2.destroyAllWindows()