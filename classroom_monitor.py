from ultralytics import YOLO
import cv2
import sqlite3
from datetime import datetime

TOTAL_SEATS = 40

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

last_saved_minute = None

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, verbose=False)

    person_count = 0

    for box in results[0].boxes:

        cls = int(box.cls[0])

        if cls == 0:
            person_count += 1

    present_students = person_count

    absent_students = max(
        TOTAL_SEATS - present_students,
        0
    )

    attendance_percentage = (
        present_students /
        TOTAL_SEATS
    ) * 100

    # Save once per minute
    now = datetime.now()

    current_minute = now.strftime("%Y-%m-%d %H:%M")

    if current_minute != last_saved_minute:

        conn = sqlite3.connect(
            "classroom.db"
        )

        cursor = conn.cursor()

        cursor.execute("""
        INSERT INTO classroom_stats
        (
        date,
        time,
        total_seats,
        present_students,
        absent_students,
        attendance_percentage
        )
        VALUES (?,?,?,?,?,?)
        """,
        (
            now.strftime("%Y-%m-%d"),
            now.strftime("%H:%M:%S"),
            TOTAL_SEATS,
            present_students,
            absent_students,
            attendance_percentage
        ))

        conn.commit()
        conn.close()

        last_saved_minute = current_minute

    annotated = results[0].plot()

    cv2.putText(
        annotated,
        f"Present: {present_students}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.putText(
        annotated,
        f"Absent: {absent_students}",
        (20,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,0,255),
        2
    )

    cv2.putText(
        annotated,
        f"Attendance: {attendance_percentage:.1f}%",
        (20,120),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,255,0),
        2
    )

    cv2.imshow(
        "AI Classroom Monitor",
        annotated
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()