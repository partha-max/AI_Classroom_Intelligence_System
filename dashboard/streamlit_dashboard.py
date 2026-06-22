import streamlit as st
import pandas as pd
import sqlite3

st.set_page_config(
    page_title="AI Classroom Intelligence",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 AI Classroom Intelligence System")

conn = sqlite3.connect(
    "classroom.db"
)

df = pd.read_sql_query(
    "SELECT * FROM classroom_stats",
    conn
)

conn.close()

if not df.empty:

    latest = df.iloc[-1]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Present Students",
        int(latest["present_students"])
    )

    col2.metric(
        "Absent Students",
        int(latest["absent_students"])
    )

    col3.metric(
        "Total Seats",
        int(latest["total_seats"])
    )

    col4.metric(
        "Attendance %",
        f"{latest['attendance_percentage']:.1f}%"
    )

    st.markdown("---")

    st.subheader(
        "Attendance Trend"
    )

    st.line_chart(
        df["attendance_percentage"]
    )

    st.subheader(
        "Classroom Logs"
    )

    st.dataframe(
        df,
        use_container_width=True
    )

else:

    st.warning(
        "No classroom data available."
    )