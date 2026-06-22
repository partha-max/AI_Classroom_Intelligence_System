import sqlite3
from datetime import datetime

def mark_attendance(name):

    conn = sqlite3.connect("classroom.db")
    cursor = conn.cursor()

    now = datetime.now()

    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    cursor.execute("""
    INSERT INTO attendance
    (student_name, date, time)
    VALUES (?, ?, ?)
    """, (name, date, time))

    conn.commit()
    conn.close()

    print(f"{name} marked present")

if __name__ == "__main__":
    student_name = input("Enter Student Name: ")
    mark_attendance(student_name)