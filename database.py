import sqlite3

conn = sqlite3.connect("classroom.db")

cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS classroom_stats(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT,
    time TEXT,
    total_seats INTEGER,
    present_students INTEGER,
    absent_students INTEGER,
    attendance_percentage REAL
)
""")

conn.commit()
conn.close()

print("Database Created Successfully")