from __future__ import annotations

import html
import importlib.util
import io
import json
import os
import sqlite3
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd
import streamlit as st

try:
    import altair as alt
except ImportError:  # Streamlit can still render native charts without Altair.
    alt = None


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "classroom.db"
FACES_DIR = BASE_DIR / "data" / "faces"
MODELS_DIR = BASE_DIR / "models"

SCRIPT_REGISTRY = {
    "classroom_monitor.py": {
        "name": "Classroom Monitor",
        "kind": "YOLO person counter",
        "summary": "Counts students from the webcam and logs attendance percentage every minute.",
        "needs": ["yolov8n.pt", "classroom.db"],
    },
    "attention_detection.py": {
        "name": "Attention Detection",
        "kind": "Face mesh gaze signal",
        "summary": "Tracks face direction and shows whether the student is looking forward, left, or right.",
        "needs": ["mediapipe", "webcam"],
    },
    "emotion_detection.py": {
        "name": "Emotion Detection",
        "kind": "DeepFace emotion model",
        "summary": "Detects faces and displays the dominant emotion in a live OpenCV window.",
        "needs": ["deepface", "webcam"],
    },
    "hand_raise_detection.py": {
        "name": "Hand Raise Detection",
        "kind": "MediaPipe hand tracker",
        "summary": "Detects raised hands from live video for participation monitoring.",
        "needs": ["mediapipe", "webcam"],
    },
    "face_detection.py": {
        "name": "Face Detection",
        "kind": "OpenCV Haar cascade",
        "summary": "Shows a basic live face detector for quick camera checks.",
        "needs": ["opencv", "webcam"],
    },
    "recognize_face.py": {
        "name": "Face Recognition Attendance",
        "kind": "Trained face model",
        "summary": "Recognizes registered students and writes face attendance records to the database.",
        "needs": ["models/face_model.keras", "models/labels.json", "webcam"],
    },
}


st.set_page_config(
    page_title="AI Classroom Intelligence System",
    page_icon="AI",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    :root {
        --page: #f6f8fb;
        --panel: #ffffff;
        --ink: #111827;
        --muted: #667085;
        --soft: #eef2f6;
        --line: #d9e1ea;
        --teal: #0f766e;
        --teal-soft: #d9f5f0;
        --blue: #2563eb;
        --blue-soft: #dbeafe;
        --amber: #b45309;
        --amber-soft: #fef3c7;
        --rose: #be123c;
        --rose-soft: #ffe4e6;
        --green: #15803d;
        --green-soft: #dcfce7;
        --nav: #10231f;
    }

    .stApp {
        background: var(--page);
        color: var(--ink);
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    .main .block-container {
        max-width: 1360px;
        padding-top: 1.25rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        color: var(--ink) !important;
        letter-spacing: 0;
    }

    p, span, div, label {
        color: inherit;
    }

    section[data-testid="stSidebar"] {
        background: var(--nav);
        border-right: 1px solid rgba(255,255,255,0.08);
    }

    section[data-testid="stSidebar"] * {
        color: #ecfdf5 !important;
    }

    section[data-testid="stSidebar"] .stRadio label {
        border-radius: 8px;
        padding: 0.55rem 0.75rem;
        margin-bottom: 0.2rem;
        border: 1px solid rgba(255,255,255,0.08);
        background: rgba(255,255,255,0.04);
    }

    section[data-testid="stSidebar"] .stRadio label:hover {
        background: rgba(255,255,255,0.10);
    }

    .app-hero {
        background: linear-gradient(135deg, #10342f 0%, #0f766e 100%);
        border-radius: 8px;
        padding: 1.35rem 1.5rem;
        margin-bottom: 1.2rem;
        color: #f8fafc;
        border: 1px solid rgba(255,255,255,0.16);
    }

    .app-hero h1 {
        color: #ffffff !important;
        margin: 0;
        font-size: 2rem;
        line-height: 1.12;
    }

    .app-hero p {
        color: #d9f5f0;
        margin: 0.45rem 0 0;
        max-width: 840px;
    }

    .hero-row {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        align-items: flex-start;
        flex-wrap: wrap;
    }

    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        background: rgba(255,255,255,0.12);
        border: 1px solid rgba(255,255,255,0.2);
        color: #ffffff;
        padding: 0.35rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        white-space: nowrap;
    }

    .section-title {
        font-size: 1.05rem;
        font-weight: 800;
        color: var(--ink);
        margin: 1rem 0 0.65rem;
    }

    .muted {
        color: var(--muted);
    }

    .metric-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.8rem;
        margin-bottom: 1rem;
    }

    @media (max-width: 1050px) {
        .metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }

    @media (max-width: 640px) {
        .metric-grid { grid-template-columns: 1fr; }
        .app-hero h1 { font-size: 1.55rem; }
    }

    .metric-card,
    .panel-card,
    .module-card,
    .health-row,
    .empty-card {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 8px;
        box-shadow: 0 1px 2px rgba(16,24,40,0.05);
    }

    .metric-card {
        padding: 1rem;
        min-height: 132px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        border-top: 4px solid var(--teal);
    }

    .metric-card.blue { border-top-color: var(--blue); }
    .metric-card.amber { border-top-color: var(--amber); }
    .metric-card.rose { border-top-color: var(--rose); }
    .metric-card.green { border-top-color: var(--green); }

    .metric-label {
        color: var(--muted);
        font-size: 0.78rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }

    .metric-value {
        color: var(--ink);
        font-size: 2rem;
        font-weight: 850;
        line-height: 1.1;
        margin-top: 0.35rem;
    }

    .metric-note {
        color: var(--muted);
        font-size: 0.82rem;
        margin-top: 0.55rem;
    }

    .panel-card,
    .empty-card {
        padding: 1rem;
        margin-bottom: 1rem;
    }

    .module-card {
        padding: 1rem;
        min-height: 178px;
        margin-bottom: 0.65rem;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }

    .module-card h3 {
        margin: 0 0 0.35rem;
        font-size: 1.05rem;
    }

    .module-kind {
        color: var(--teal);
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 800;
        margin-bottom: 0.35rem;
    }

    .module-summary {
        color: var(--muted);
        font-size: 0.9rem;
        line-height: 1.45;
        margin-bottom: 0.7rem;
    }

    .tag-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem;
    }

    .tag {
        display: inline-flex;
        border-radius: 999px;
        padding: 0.22rem 0.5rem;
        font-size: 0.72rem;
        font-weight: 750;
        color: #0f513f;
        background: var(--teal-soft);
        border: 1px solid #b6ebe2;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        border-radius: 999px;
        padding: 0.25rem 0.55rem;
        font-size: 0.75rem;
        font-weight: 800;
        border: 1px solid var(--line);
        background: var(--soft);
        color: var(--ink);
    }

    .status-pill.ok {
        background: var(--green-soft);
        color: var(--green);
        border-color: #bbf7d0;
    }

    .status-pill.warn {
        background: var(--amber-soft);
        color: var(--amber);
        border-color: #fde68a;
    }

    .status-pill.bad {
        background: var(--rose-soft);
        color: var(--rose);
        border-color: #fecdd3;
    }

    .health-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        padding: 0.8rem 0.9rem;
        margin-bottom: 0.55rem;
    }

    .health-title {
        color: var(--ink);
        font-weight: 800;
    }

    .health-sub {
        color: var(--muted);
        font-size: 0.82rem;
        margin-top: 0.15rem;
    }

    .empty-card {
        border-style: dashed;
        background: #fbfdff;
        color: var(--muted);
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 8px;
        overflow: hidden;
    }

    .stButton > button,
    .stDownloadButton > button {
        border-radius: 8px !important;
        border: 1px solid #0d9488 !important;
        background: #0f766e !important;
        color: #ffffff !important;
        font-weight: 800 !important;
        min-height: 2.55rem;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background: #115e59 !important;
        border-color: #115e59 !important;
    }

    div[data-testid="stAlert"] {
        border-radius: 8px;
        border: 1px solid var(--line);
    }

    #MainMenu, footer {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def escape(value: object) -> str:
    return html.escape(str(value))


def ensure_database() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS classroom_stats(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT,
                time TEXT,
                total_seats INTEGER,
                present_students INTEGER,
                absent_students INTEGER,
                attendance_percentage REAL
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS attendance(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_name TEXT,
                date TEXT,
                time TEXT
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS students(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE
            )
            """
        )
        conn.commit()


@st.cache_data(ttl=5, show_spinner=False)
def load_table(table_name: str) -> pd.DataFrame:
    ensure_database()
    allowed = {"classroom_stats", "attendance", "students"}
    if table_name not in allowed:
        raise ValueError(f"Unsupported table: {table_name}")

    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(f"SELECT * FROM {table_name}", conn)


def load_classroom_stats() -> pd.DataFrame:
    df = load_table("classroom_stats")
    if df.empty:
        return df
    df = df.sort_values("id").copy()
    df["timestamp"] = pd.to_datetime(
        df["date"].astype(str) + " " + df["time"].astype(str),
        errors="coerce",
    )
    return df


def load_attendance() -> pd.DataFrame:
    df = load_table("attendance")
    if df.empty:
        return df
    df = df.sort_values("id").copy()
    df["timestamp"] = pd.to_datetime(
        df["date"].astype(str) + " " + df["time"].astype(str),
        errors="coerce",
    )
    return df


@st.cache_data(ttl=10, show_spinner=False)
def load_labels() -> dict[str, str]:
    labels_path = MODELS_DIR / "labels.json"
    if not labels_path.exists():
        return {}
    try:
        with labels_path.open("r", encoding="utf-8") as file:
            labels = json.load(file)
    except (OSError, json.JSONDecodeError):
        return {}
    return {str(key): str(value) for key, value in labels.items()}


@st.cache_data(ttl=10, show_spinner=False)
def load_registered_students() -> pd.DataFrame:
    labels = load_labels()
    names = set(labels.values())
    rows = {}

    if FACES_DIR.exists():
        for student_dir in sorted(path for path in FACES_DIR.iterdir() if path.is_dir()):
            names.add(student_dir.name)
            image_count = len(
                [
                    path
                    for path in student_dir.iterdir()
                    if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
                ]
            )
            rows[student_dir.name] = {
                "student_name": student_dir.name,
                "face_images": image_count,
                "in_model": "Yes" if student_dir.name in labels.values() else "No",
            }

    for name in names:
        rows.setdefault(
            name,
            {
                "student_name": name,
                "face_images": 0,
                "in_model": "Yes" if name in labels.values() else "No",
            },
        )

    if not rows:
        return pd.DataFrame(columns=["student_name", "face_images", "in_model"])

    return pd.DataFrame(rows.values()).sort_values("student_name")


def latest_classroom_row(df: pd.DataFrame) -> pd.Series | None:
    if df.empty:
        return None
    return df.iloc[-1]


def today_string() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def format_percent(value: object) -> str:
    try:
        return f"{float(value):.1f}%"
    except (TypeError, ValueError):
        return "0.0%"


def metric_card(label: str, value: object, note: str, color: str = "teal") -> None:
    st.markdown(
        f"""
        <div class="metric-card {escape(color)}">
            <div>
                <div class="metric-label">{escape(label)}</div>
                <div class="metric-value">{escape(value)}</div>
            </div>
            <div class="metric-note">{escape(note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hero(title: str, subtitle: str, badge: str = "Live control center") -> None:
    st.markdown(
        f"""
        <div class="app-hero">
            <div class="hero-row">
                <div>
                    <h1>{escape(title)}</h1>
                    <p>{escape(subtitle)}</p>
                </div>
                <span class="hero-badge">{escape(badge)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_title(title: str) -> None:
    st.markdown(f'<div class="section-title">{escape(title)}</div>', unsafe_allow_html=True)


def empty_state(message: str) -> None:
    st.markdown(f'<div class="empty-card">{escape(message)}</div>', unsafe_allow_html=True)


def table_preview(df: pd.DataFrame, columns: Iterable[str] | None = None, height: int = 310) -> None:
    if df.empty:
        empty_state("No records available yet.")
        return

    shown = df.copy()
    if columns:
        shown = shown[[column for column in columns if column in shown.columns]]
    st.dataframe(shown, use_container_width=True, hide_index=True, height=height)


def package_available(import_name: str) -> bool:
    return importlib.util.find_spec(import_name) is not None


def script_exists(script_name: str) -> bool:
    return (BASE_DIR / script_name).exists()


def asset_exists(relative_path: str) -> bool:
    return (BASE_DIR / relative_path).exists()


def status_pill(ok: bool, label: str | None = None) -> str:
    if ok:
        return f'<span class="status-pill ok">{escape(label or "Ready")}</span>'
    return f'<span class="status-pill bad">{escape(label or "Missing")}</span>'


def add_launch_event(name: str, command: list[str]) -> None:
    st.session_state.setdefault("launch_log", [])
    st.session_state["launch_log"].insert(
        0,
        {
            "time": datetime.now().strftime("%H:%M:%S"),
            "name": name,
            "command": " ".join(command),
        },
    )
    st.session_state["launch_log"] = st.session_state["launch_log"][:8]


def launch_script(script_name: str, args: list[str] | None = None) -> tuple[bool, str]:
    script_path = BASE_DIR / script_name
    if not script_path.exists():
        return False, f"{script_name} was not found."

    command = [sys.executable, str(script_path)]
    if args:
        command.extend(args)

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.CREATE_NEW_CONSOLE

    try:
        subprocess.Popen(
            command,
            cwd=str(BASE_DIR),
            env=env,
            creationflags=creationflags,
        )
    except Exception as exc:
        return False, f"Could not launch {script_name}: {exc}"

    add_launch_event(SCRIPT_REGISTRY.get(script_name, {}).get("name", script_name), command)
    return True, "Started. A camera or console window may open; press Q in that window to stop CV modules."


def launch_button(label: str, script_name: str, args: list[str] | None = None, key: str | None = None) -> None:
    if st.button(label, key=key or f"launch_{script_name}", use_container_width=True):
        ok, message = launch_script(script_name, args=args)
        if ok:
            st.success(message)
        else:
            st.error(message)


def render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.6rem 0 1rem;">
                <div style="font-size:1.35rem;font-weight:900;color:#ffffff;">AI Classroom</div>
                <div style="font-size:0.84rem;color:#bfeee6;">Intelligence System</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigation",
            [
                "Dashboard",
                "Live Modules",
                "Face Attendance",
                "Analytics",
                "Reports",
                "System Health",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        if st.button("Refresh data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        st.caption("Tip: OpenCV windows close with Q.")
    return page


def render_kpis(classroom_df: pd.DataFrame, attendance_df: pd.DataFrame, students_df: pd.DataFrame) -> None:
    latest = latest_classroom_row(classroom_df)
    today_marks = 0
    if not attendance_df.empty and "date" in attendance_df.columns:
        today_marks = int((attendance_df["date"] == today_string()).sum())

    if latest is None:
        present = absent = seats = 0
        attendance_percent = "0.0%"
        note = "Run Classroom Monitor to collect data"
    else:
        present = int(latest.get("present_students", 0))
        absent = int(latest.get("absent_students", 0))
        seats = int(latest.get("total_seats", 0))
        attendance_percent = format_percent(latest.get("attendance_percentage", 0))
        note = f"Last update {latest.get('date', '')} {latest.get('time', '')}".strip()

    st.markdown('<div class="metric-grid">', unsafe_allow_html=True)
    cols = st.columns(4)
    with cols[0]:
        metric_card("Present now", present, note, "green")
    with cols[1]:
        metric_card("Absent now", absent, f"Capacity: {seats}", "rose")
    with cols[2]:
        metric_card("Attendance rate", attendance_percent, "Latest classroom scan", "blue")
    with cols[3]:
        metric_card("Face marks today", today_marks, f"{len(students_df)} registered students", "amber")
    st.markdown("</div>", unsafe_allow_html=True)


def attendance_chart(df: pd.DataFrame) -> None:
    if df.empty or "timestamp" not in df.columns:
        empty_state("No trend yet. Start the Classroom Monitor to record attendance over time.")
        return

    chart_df = df.dropna(subset=["timestamp"]).copy()
    if chart_df.empty:
        empty_state("Attendance rows exist, but timestamps could not be parsed.")
        return

    if alt:
        chart = (
            alt.Chart(chart_df)
            .mark_line(color="#0f766e", strokeWidth=3, point=True)
            .encode(
                x=alt.X("timestamp:T", title="Time"),
                y=alt.Y("attendance_percentage:Q", title="Attendance %", scale=alt.Scale(domain=[0, 100])),
                tooltip=[
                    alt.Tooltip("date:N", title="Date"),
                    alt.Tooltip("time:N", title="Time"),
                    alt.Tooltip("present_students:Q", title="Present"),
                    alt.Tooltip("absent_students:Q", title="Absent"),
                    alt.Tooltip("attendance_percentage:Q", title="Attendance %", format=".1f"),
                ],
            )
            .properties(height=310)
        )
        st.altair_chart(chart, use_container_width=True)
    else:
        st.line_chart(chart_df.set_index("timestamp")["attendance_percentage"], use_container_width=True)


def present_absent_chart(df: pd.DataFrame) -> None:
    if df.empty or not {"timestamp", "present_students", "absent_students"}.issubset(df.columns):
        empty_state("No present/absent comparison is available yet.")
        return

    chart_df = df.dropna(subset=["timestamp"])[["timestamp", "present_students", "absent_students"]].tail(30)
    melted = chart_df.melt("timestamp", var_name="Metric", value_name="Students")
    melted["Metric"] = melted["Metric"].map(
        {"present_students": "Present", "absent_students": "Absent"}
    )

    if alt:
        chart = (
            alt.Chart(melted)
            .mark_bar()
            .encode(
                x=alt.X("timestamp:T", title="Session"),
                y=alt.Y("Students:Q", title="Students"),
                color=alt.Color(
                    "Metric:N",
                    scale=alt.Scale(domain=["Present", "Absent"], range=["#15803d", "#be123c"]),
                    legend=alt.Legend(title=None),
                ),
                tooltip=["timestamp:T", "Metric:N", "Students:Q"],
            )
            .properties(height=300)
        )
        st.altair_chart(chart, use_container_width=True)
    else:
        st.bar_chart(melted, x="timestamp", y="Students", color="Metric", use_container_width=True)


def render_dashboard() -> None:
    hero(
        "AI Classroom Intelligence System",
        "A clean control center for classroom counting, attention, emotion, participation, and face attendance.",
        "Dashboard",
    )

    classroom_df = load_classroom_stats()
    attendance_df = load_attendance()
    students_df = load_registered_students()

    render_kpis(classroom_df, attendance_df, students_df)

    left, right = st.columns([2, 1])
    with left:
        section_title("Attendance trend")
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        attendance_chart(classroom_df)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        section_title("Quick launch")
        st.markdown(
            """
            <div class="panel-card">
                <div style="font-weight:800;margin-bottom:0.35rem;">Start a live module</div>
                <div class="muted" style="font-size:0.9rem;margin-bottom:0.8rem;">
                    Modules run in separate OpenCV windows so the dashboard stays responsive.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        launch_button("Start Classroom Monitor", "classroom_monitor.py", key="quick_monitor")
        launch_button("Start Face Recognition", "recognize_face.py", key="quick_recognize")

        if st.session_state.get("launch_log"):
            section_title("Recent launches")
            for item in st.session_state["launch_log"][:3]:
                st.caption(f"{item['time']} - {item['name']}")

    section_title("Recent classroom records")
    table_preview(
        classroom_df.tail(15).sort_values("id", ascending=False),
        columns=[
            "id",
            "date",
            "time",
            "total_seats",
            "present_students",
            "absent_students",
            "attendance_percentage",
        ],
        height=320,
    )


def module_card(script_name: str) -> None:
    item = SCRIPT_REGISTRY[script_name]
    needs = "".join(f'<span class="tag">{escape(need)}</span>' for need in item["needs"])
    script_ready = script_exists(script_name)
    st.markdown(
        f"""
        <div class="module-card">
            <div>
                <div class="module-kind">{escape(item["kind"])}</div>
                <h3>{escape(item["name"])}</h3>
                <div class="module-summary">{escape(item["summary"])}</div>
            </div>
            <div class="tag-row">{needs}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if script_ready:
        launch_button(f"Launch {item['name']}", script_name, key=f"module_{script_name}")
    else:
        st.error(f"{script_name} is missing.")


def render_live_modules() -> None:
    hero(
        "Live AI Modules",
        "Start the camera-based detectors from one place. Each module opens its own live OpenCV window.",
        "Press Q to stop",
    )

    st.info("Use one webcam module at a time if your camera can only be opened by one process.")

    scripts = [
        "classroom_monitor.py",
        "attention_detection.py",
        "emotion_detection.py",
        "hand_raise_detection.py",
        "face_detection.py",
        "recognize_face.py",
    ]

    for row_start in range(0, len(scripts), 3):
        cols = st.columns(3)
        for col, script_name in zip(cols, scripts[row_start : row_start + 3]):
            with col:
                module_card(script_name)


def render_face_attendance() -> None:
    hero(
        "Face Attendance",
        "Register students, train the face model, and run recognition-based attendance from the dashboard.",
        "Student workflow",
    )

    students_df = load_registered_students()
    attendance_df = load_attendance()

    action_cols = st.columns([1.1, 0.9, 0.9])

    with action_cols[0]:
        section_title("Register a student")
        student_name = st.text_input("Student name", placeholder="Example: Ananya Sharma")
        samples = st.slider("Face samples", min_value=20, max_value=150, value=100, step=10)
        if st.button("Start Face Registration", use_container_width=True):
            clean_name = student_name.strip()
            if not clean_name:
                st.error("Enter a student name first.")
            else:
                ok, message = launch_script(
                    "face_registration.py",
                    args=["--name", clean_name, "--samples", str(samples)],
                )
                if ok:
                    st.success(message)
                else:
                    st.error(message)

    with action_cols[1]:
        section_title("Train model")
        st.markdown(
            '<div class="panel-card"><div class="muted">Train after adding new face samples. The console shows accuracy and saves labels.</div></div>',
            unsafe_allow_html=True,
        )
        launch_button("Train Face Model", "train_face_model.py", key="train_face_model")

    with action_cols[2]:
        section_title("Mark attendance")
        st.markdown(
            '<div class="panel-card"><div class="muted">Runs the trained face model and records recognized students once per session.</div></div>',
            unsafe_allow_html=True,
        )
        launch_button("Start Recognition", "recognize_face.py", key="start_recognition")

    left, right = st.columns([1, 1])
    with left:
        section_title("Registered students")
        table_preview(students_df, height=280)

    with right:
        section_title("Latest face attendance")
        table_preview(
            attendance_df.tail(12).sort_values("id", ascending=False),
            columns=["id", "student_name", "date", "time"],
            height=280,
        )


def render_analytics() -> None:
    hero(
        "Analytics",
        "Review attendance patterns, capacity usage, and student recognition activity.",
        "Insights",
    )

    classroom_df = load_classroom_stats()
    attendance_df = load_attendance()

    section_title("Attendance percentage")
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    attendance_chart(classroom_df)
    st.markdown("</div>", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        section_title("Present vs absent")
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        present_absent_chart(classroom_df)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_b:
        section_title("Face attendance by student")
        if attendance_df.empty:
            empty_state("No face attendance records yet.")
        else:
            counts = (
                attendance_df.groupby("student_name", dropna=False)
                .size()
                .reset_index(name="records")
                .sort_values("records", ascending=False)
            )
            if alt:
                chart = (
                    alt.Chart(counts)
                    .mark_bar(color="#2563eb")
                    .encode(
                        x=alt.X("records:Q", title="Attendance records"),
                        y=alt.Y("student_name:N", title="Student", sort="-x"),
                        tooltip=["student_name:N", "records:Q"],
                    )
                    .properties(height=300)
                )
                st.altair_chart(chart, use_container_width=True)
            else:
                st.bar_chart(counts, x="student_name", y="records", use_container_width=True)

    section_title("Summary statistics")
    summary = build_summary_table(classroom_df, attendance_df, load_registered_students())
    table_preview(summary, height=250)


def build_summary_table(
    classroom_df: pd.DataFrame,
    attendance_df: pd.DataFrame,
    students_df: pd.DataFrame,
) -> pd.DataFrame:
    rows = [
        {"Metric": "Registered students", "Value": len(students_df)},
        {"Metric": "Classroom sessions logged", "Value": len(classroom_df)},
        {"Metric": "Face attendance records", "Value": len(attendance_df)},
    ]

    if not classroom_df.empty:
        rows.extend(
            [
                {
                    "Metric": "Average classroom attendance",
                    "Value": format_percent(classroom_df["attendance_percentage"].mean()),
                },
                {
                    "Metric": "Highest classroom attendance",
                    "Value": format_percent(classroom_df["attendance_percentage"].max()),
                },
                {
                    "Metric": "Lowest classroom attendance",
                    "Value": format_percent(classroom_df["attendance_percentage"].min()),
                },
                {
                    "Metric": "Max present students",
                    "Value": int(classroom_df["present_students"].max()),
                },
            ]
        )

    if not attendance_df.empty and "date" in attendance_df.columns:
        rows.append(
            {
                "Metric": "Face attendance records today",
                "Value": int((attendance_df["date"] == today_string()).sum()),
            }
        )

    return pd.DataFrame(rows)


def dataframe_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def build_pdf_report(
    classroom_df: pd.DataFrame,
    attendance_df: pd.DataFrame,
    students_df: pd.DataFrame,
) -> bytes | None:
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError:
        return None

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, title="AI Classroom Intelligence Report")
    styles = getSampleStyleSheet()
    story = [
        Paragraph("AI Classroom Intelligence Report", styles["Title"]),
        Paragraph(datetime.now().strftime("Generated on %Y-%m-%d at %H:%M"), styles["Normal"]),
        Spacer(1, 14),
    ]

    summary = build_summary_table(classroom_df, attendance_df, students_df)
    table_data = [["Metric", "Value"]] + summary.astype(str).values.tolist()
    table = Table(table_data, hAlign="LEFT", colWidths=[250, 180])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#d9e1ea")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f8fb")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(table)

    if not classroom_df.empty:
        story.extend([Spacer(1, 16), Paragraph("Latest Classroom Records", styles["Heading2"])])
        latest = classroom_df.tail(10)[
            ["date", "time", "present_students", "absent_students", "attendance_percentage"]
        ].copy()
        latest["attendance_percentage"] = latest["attendance_percentage"].map(lambda value: f"{value:.1f}%")
        latest_table = Table(
            [["Date", "Time", "Present", "Absent", "Attendance"]] + latest.astype(str).values.tolist(),
            hAlign="LEFT",
        )
        latest_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#111827")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#d9e1ea")),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(latest_table)

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def render_reports() -> None:
    hero(
        "Reports",
        "Export classroom logs, face attendance records, summary statistics, and a printable PDF.",
        "Export center",
    )

    classroom_df = load_classroom_stats()
    attendance_df = load_attendance()
    students_df = load_registered_students()
    summary_df = build_summary_table(classroom_df, attendance_df, students_df)

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        section_title("Classroom CSV")
        st.markdown('<div class="panel-card"><div class="muted">Raw YOLO attendance records.</div></div>', unsafe_allow_html=True)
        st.download_button(
            "Download Classroom CSV",
            data=dataframe_csv(classroom_df),
            file_name="classroom_attendance.csv",
            mime="text/csv",
            use_container_width=True,
            disabled=classroom_df.empty,
        )

    with col_b:
        section_title("Face CSV")
        st.markdown('<div class="panel-card"><div class="muted">Recognized student attendance records.</div></div>', unsafe_allow_html=True)
        st.download_button(
            "Download Face Attendance CSV",
            data=dataframe_csv(attendance_df),
            file_name="face_attendance.csv",
            mime="text/csv",
            use_container_width=True,
            disabled=attendance_df.empty,
        )

    with col_c:
        section_title("Summary CSV")
        st.markdown('<div class="panel-card"><div class="muted">Current system summary and averages.</div></div>', unsafe_allow_html=True)
        st.download_button(
            "Download Summary CSV",
            data=dataframe_csv(summary_df),
            file_name="classroom_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )

    section_title("Printable report")
    pdf_bytes = build_pdf_report(classroom_df, attendance_df, students_df)
    if pdf_bytes:
        st.download_button(
            "Download PDF Report",
            data=pdf_bytes,
            file_name="classroom_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    else:
        st.warning("Install reportlab to enable PDF generation.")

    section_title("Report preview")
    table_preview(summary_df, height=260)


def health_row(title: str, subtitle: str, ok: bool, ok_label: str = "Ready", bad_label: str = "Missing") -> None:
    st.markdown(
        f"""
        <div class="health-row">
            <div>
                <div class="health-title">{escape(title)}</div>
                <div class="health-sub">{escape(subtitle)}</div>
            </div>
            {status_pill(ok, ok_label if ok else bad_label)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_system_health() -> None:
    hero(
        "System Health",
        "Check scripts, models, packages, datasets, and database tables before running a live session.",
        "Readiness",
    )

    classroom_df = load_classroom_stats()
    attendance_df = load_attendance()
    students_df = load_registered_students()
    labels = load_labels()

    col_a, col_b = st.columns(2)

    with col_a:
        section_title("Core assets")
        health_row("Database", str(DB_PATH), DB_PATH.exists(), "Found")
        health_row("YOLO model", "yolov8n.pt", asset_exists("yolov8n.pt"), "Found")
        health_row("Face model", "models/face_model.keras", asset_exists("models/face_model.keras"), "Found")
        health_row("Face labels", f"{len(labels)} model labels", asset_exists("models/labels.json"), "Found")
        health_row("Face dataset", f"{len(students_df)} students discovered", FACES_DIR.exists(), "Found")

    with col_b:
        section_title("Python packages")
        package_checks = {
            "Streamlit": "streamlit",
            "Pandas": "pandas",
            "OpenCV": "cv2",
            "MediaPipe": "mediapipe",
            "Ultralytics": "ultralytics",
            "DeepFace": "deepface",
            "TensorFlow": "tensorflow",
            "Scikit-learn": "sklearn",
            "ReportLab": "reportlab",
        }
        for title, import_name in package_checks.items():
            health_row(title, f"import {import_name}", package_available(import_name), "Installed")

    section_title("Module scripts")
    cols = st.columns(2)
    for index, script_name in enumerate(SCRIPT_REGISTRY):
        with cols[index % 2]:
            item = SCRIPT_REGISTRY[script_name]
            health_row(item["name"], script_name, script_exists(script_name), "Ready")

    section_title("Database tables")
    db_summary = pd.DataFrame(
        [
            {"table": "classroom_stats", "rows": len(classroom_df)},
            {"table": "attendance", "rows": len(attendance_df)},
            {"table": "registered_students", "rows": len(students_df)},
        ]
    )
    table_preview(db_summary, height=160)


def route(page: str) -> None:
    ensure_database()
    if page == "Dashboard":
        render_dashboard()
    elif page == "Live Modules":
        render_live_modules()
    elif page == "Face Attendance":
        render_face_attendance()
    elif page == "Analytics":
        render_analytics()
    elif page == "Reports":
        render_reports()
    elif page == "System Health":
        render_system_health()


selected_page = render_sidebar()
route(selected_page)
