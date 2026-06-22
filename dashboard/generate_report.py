import sqlite3
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)
from reportlab.lib.styles import getSampleStyleSheet

conn = sqlite3.connect("classroom.db")

cursor = conn.cursor()

cursor.execute("""
SELECT *
FROM classroom_stats
""")

data = cursor.fetchall()

conn.close()

pdf = SimpleDocTemplate(
    "Classroom_Report.pdf"
)

styles = getSampleStyleSheet()

content = []

content.append(
    Paragraph(
        "AI Classroom Intelligence Report",
        styles["Title"]
    )
)

content.append(
    Spacer(1, 12)
)

for row in data:

    text = (
        f"Date: {row[1]} | "
        f"Time: {row[2]} | "
        f"Present: {row[4]} | "
        f"Absent: {row[5]} | "
        f"Attendance: {row[6]:.1f}%"
    )

    content.append(
        Paragraph(
            text,
            styles["BodyText"]
        )
    )

pdf.build(content)

print("PDF Report Generated Successfully")