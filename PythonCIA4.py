from __future__ import annotations

import re
import sqlite3
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import streamlit as st


DATABASE_PATH = Path(__file__).with_name("student_performance.db")
STUDENT_COLUMNS = [
    "student_id",
    "gender",
    "age",
    "hours_studied",
    "attendance",
    "parental_involvement",
    "access_to_resources",
    "extracurricular_activities",
    "sleep_hours",
    "previous_scores",
    "motivation_level",
    "internet_access",
    "tutoring_sessions",
    "family_income",
    "teacher_quality",
    "school_type",
    "peer_influence",
    "physical_activity",
    "learning_disabilities",
    "parental_education_level",
    "distance_from_home",
    "exam_score",
]
NUMERIC_COLUMNS = [
    "age",
    "hours_studied",
    "attendance",
    "sleep_hours",
    "previous_scores",
    "tutoring_sessions",
    "physical_activity",
    "exam_score",
]
REQUIRED_NUMERIC_COLUMNS = ["hours_studied", "attendance", "exam_score"]
CATEGORICAL_COLUMNS = [
    column for column in STUDENT_COLUMNS if column not in NUMERIC_COLUMNS + ["student_id"]
]
ALIASES = {
    "id": "student_id",
    "studentid": "student_id",
    "student_id": "student_id",
    "hoursstudied": "hours_studied",
    "study_hours": "hours_studied",
    "parentalinvolvement": "parental_involvement",
    "parent_involvement": "parental_involvement",
    "accesstoresources": "access_to_resources",
    "resources": "access_to_resources",
    "motivation": "motivation_level",
    "examscore": "exam_score",
    "score": "exam_score",
}


def show_table(data: pd.DataFrame) -> None:
    """Show a table full-width on both new and old Streamlit versions."""
    try:
        st.dataframe(data, width="stretch")
    except TypeError:
        st.dataframe(data, use_container_width=True)


def connect_database() -> sqlite3.Connection:
    return sqlite3.connect(DATABASE_PATH)


@contextmanager
def database_session() -> Iterator[sqlite3.Connection]:
    connection = connect_database()
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database() -> None:
    definitions = []
    for column in STUDENT_COLUMNS:
        if column == "student_id":
            definitions.append("student_id TEXT PRIMARY KEY")
        else:
            data_type = "REAL" if column in NUMERIC_COLUMNS else "TEXT"
            definitions.append(f"{column} {data_type}")
    with database_session() as connection:
        # If an old database has a different table layout, rebuild the table
        existing = [row[1] for row in connection.execute("PRAGMA table_info(students)")]
        if existing and existing != STUDENT_COLUMNS:
            connection.execute("DROP TABLE students")
        connection.execute(
            f"CREATE TABLE IF NOT EXISTS students ({', '.join(definitions)})"
        )


def normalize_column_name(value: object) -> str:
    name = re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")
    compact_name = name.replace("_", "")
    return ALIASES.get(name, ALIASES.get(compact_name, name))


def prepare_csv(uploaded_file: object) -> tuple[pd.DataFrame, pd.Series]:
    # Streamlit reruns the script, so always read the file from the start
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    frame = pd.read_csv(uploaded_file, dtype="string")
    frame.columns = [normalize_column_name(column) for column in frame.columns]

    if frame.columns.duplicated().any():
        duplicates = frame.columns[frame.columns.duplicated()].tolist()
        raise ValueError(f"CSV has duplicate columns after normalization: {duplicates}")
    if frame.empty:
        raise ValueError("The uploaded CSV contains no student records.")

    # Treat blank / whitespace-only cells as missing, then count them
    for column in frame.columns:
        frame[column] = frame[column].str.strip().replace("", pd.NA)
    missing_values = frame.isna().sum()

    missing_columns = set(REQUIRED_NUMERIC_COLUMNS).difference(frame.columns)
    if missing_columns:
        raise ValueError(
            "The CSV must include these columns: "
            + ", ".join(sorted(missing_columns))
            + "."
        )

    if "student_id" not in frame.columns:
        frame.insert(0, "student_id", [str(index + 1) for index in range(len(frame))])
    else:
        missing_ids = frame["student_id"].isna()
        frame.loc[missing_ids, "student_id"] = [
            f"csv-{index + 1}" for index in frame.index[missing_ids]
        ]
    frame["student_id"] = frame["student_id"].astype(str)
    if frame["student_id"].duplicated().any():
        raise ValueError("The CSV contains duplicate student IDs.")

    for column in STUDENT_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA

    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    for column in CATEGORICAL_COLUMNS:
        frame[column] = frame[column].astype("string")

    for column in NUMERIC_COLUMNS:
        if frame[column].notna().any():
            frame[column] = frame[column].fillna(frame[column].median())
        elif column in REQUIRED_NUMERIC_COLUMNS:
            raise ValueError(f"Column '{column}' has no usable numeric values.")

    for column in CATEGORICAL_COLUMNS:
        mode = frame[column].mode(dropna=True)
        fill_value = mode.iloc[0] if not mode.empty else "Unknown"
        frame[column] = frame[column].fillna(fill_value)

    return frame[STUDENT_COLUMNS], missing_values


def records_from_frame(frame: pd.DataFrame) -> list[tuple[object, ...]]:
    records: list[tuple[object, ...]] = []
    for row in frame[STUDENT_COLUMNS].itertuples(index=False, name=None):
        record = tuple(None if pd.isna(value) else value for value in row)
        records.append(record)
    return records


def import_records(frame: pd.DataFrame) -> None:
    placeholders = ", ".join("?" for _ in STUDENT_COLUMNS)
    columns = ", ".join(STUDENT_COLUMNS)
    with database_session() as connection:
        connection.execute("DELETE FROM students")
        connection.executemany(
            f"INSERT INTO students ({columns}) VALUES ({placeholders})",
            records_from_frame(frame),
        )


def read_students() -> pd.DataFrame:
    with database_session() as connection:
        frame = pd.read_sql_query(
            f"SELECT {', '.join(STUDENT_COLUMNS)} FROM students ORDER BY student_id",
            connection,
        )
    # Old or manually edited databases may hold text in numeric columns
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def next_student_id(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "1"
    numeric_ids = pd.to_numeric(frame["student_id"], errors="coerce").dropna()
    if len(numeric_ids) == len(frame):
        return str(int(numeric_ids.max()) + 1)
    index = 1
    existing_ids = set(frame["student_id"].astype(str))
    while f"new-{index}" in existing_ids:
        index += 1
    return f"new-{index}"


def add_student(values: tuple[object, ...]) -> None:
    columns = ", ".join(STUDENT_COLUMNS)
    placeholders = ", ".join("?" for _ in STUDENT_COLUMNS)
    with database_session() as connection:
        connection.execute(
            f"INSERT INTO students ({columns}) VALUES ({placeholders})", values
        )


def update_student(student_id: str, values: tuple[object, ...]) -> None:
    assignments = ", ".join(f"{column} = ?" for column in STUDENT_COLUMNS[1:])
    with database_session() as connection:
        connection.execute(
            f"UPDATE students SET {assignments} WHERE student_id = ?",
            (*values[1:], student_id),
        )


def delete_student(student_id: str) -> None:
    with database_session() as connection:
        connection.execute("DELETE FROM students WHERE student_id = ?", (student_id,))


def render_student_fields(
    existing: pd.Series | None, key_prefix: str
) -> dict[str, object]:
    fields: dict[str, object] = {}
    columns = st.columns(2)
    for index, column in enumerate(STUDENT_COLUMNS[1:]):
        label = column.replace("_", " ").title()
        widget_column = columns[index % 2]
        current_value = existing[column] if existing is not None else None
        if column in NUMERIC_COLUMNS:
            default = float(current_value) if pd.notna(current_value) else 0.0
            fields[column] = widget_column.number_input(
                label,
                min_value=0.0,
                value=default,
                key=f"{key_prefix}_{column}",
            )
        else:
            default = str(current_value) if pd.notna(current_value) else "Unknown"
            fields[column] = widget_column.text_input(
                label,
                value=default,
                key=f"{key_prefix}_{column}",
            )
    return fields


def show_dataset_information(frame: pd.DataFrame) -> None:
    info = StringIO()
    frame.info(buf=info)
    st.text(info.getvalue())


def show_analysis(frame: pd.DataFrame) -> None:
    st.subheader("NumPy and pandas analysis")
    st.caption("First 10 student records")
    show_table(frame.head(10))
    with st.expander("Dataset information"):
        show_dataset_information(frame)
        st.caption("Missing values in the imported CSV are imputed before analysis.")

    scores = pd.to_numeric(frame["exam_score"], errors="coerce").dropna().to_numpy(dtype=float)
    study_hours = pd.to_numeric(frame["hours_studied"], errors="coerce").dropna().to_numpy(dtype=float)
    if len(scores) == 0 or len(study_hours) == 0:
        st.warning("No valid numeric exam scores or study hours found in the data.")
        return

    col1, col2, col3 = st.columns(3)
    col1.metric("Exam score mean", f"{np.mean(scores):.2f}")
    col2.metric("Exam score median", f"{np.median(scores):.2f}")
    col3.metric("Exam score standard deviation", f"{np.std(scores):.2f}")
    col1, col2, col3 = st.columns(3)
    col1.metric("Minimum study hours", f"{np.min(study_hours):.2f}")
    col2.metric("Maximum study hours", f"{np.max(study_hours):.2f}")
    col3.metric("Students scoring above 80", int(np.count_nonzero(scores > 80)))


def show_dashboard(frame: pd.DataFrame) -> None:
    st.subheader("Performance dashboard")

    # Skip rows whose key numbers are not usable, so charts never crash
    usable = frame.dropna(subset=REQUIRED_NUMERIC_COLUMNS)
    skipped = len(frame) - len(usable)
    if skipped:
        st.caption(
            f"{skipped} record(s) with invalid exam score, study hours or attendance "
            "are skipped in the dashboard."
        )
    if usable.empty:
        st.info("No records with valid numeric data to show.")
        return
    frame = usable

    filter_columns = [
        ("gender", "Gender"),
        ("parental_involvement", "Parental involvement"),
        ("access_to_resources", "Access to resources"),
        ("motivation_level", "Motivation level"),
    ]
    filtered = frame.copy()
    filter_columns_ui = st.columns(4)
    for column_ui, (column, label) in zip(filter_columns_ui, filter_columns):
        options = sorted(frame[column].dropna().astype(str).unique().tolist())
        # The key depends on the options, so the filter resets when the data changes
        # (otherwise new values, e.g. a newly added student, would stay hidden)
        selected = column_ui.multiselect(
            label,
            options,
            default=options,
            key=f"filter_{column}_{abs(hash(tuple(options)))}",
        )
        filtered = filtered[filtered[column].astype(str).isin(selected)]

    if filtered.empty:
        st.info("No students match the selected filters.")
        return

    metric_columns = st.columns(4)
    metric_columns[0].metric("Students", len(filtered))
    metric_columns[1].metric("Average exam score", f"{filtered['exam_score'].mean():.2f}")
    metric_columns[2].metric("Average attendance", f"{filtered['attendance'].mean():.2f}")
    metric_columns[3].metric("Average study hours", f"{filtered['hours_studied'].mean():.2f}")

    filtered = filtered.copy()
    # right=False so the bins match the labels exactly: <50, 50-69, 70-79, 80+
    filtered["performance_category"] = pd.cut(
        filtered["exam_score"],
        bins=[-np.inf, 50, 70, 80, np.inf],
        labels=["1 Needs improvement (<50)", "2 Average (50-69)", "3 Good (70-79)", "4 Excellent (80+)"],
        right=False,
    )

    # Row 1: average score by gender and students per performance category
    chart_columns = st.columns(2)

    gender_scores = filtered.groupby("gender")["exam_score"].mean()
    gender_scores.index = gender_scores.index.astype(str)
    chart_columns[0].markdown("**Average exam score by gender**")
    chart_columns[0].bar_chart(gender_scores)

    category_counts = filtered["performance_category"].value_counts(sort=False)
    category_counts.index = category_counts.index.astype(str)
    chart_columns[1].markdown("**Students by performance category**")
    chart_columns[1].bar_chart(category_counts)

    # Row 2: score distribution and study hours vs exam score
    chart_columns = st.columns(2)

    counts, edges = np.histogram(filtered["exam_score"], bins=10)
    labels = [f"{edges[i]:05.1f} - {edges[i + 1]:05.1f}" for i in range(len(counts))]
    chart_columns[0].markdown("**Distribution of exam scores**")
    chart_columns[0].bar_chart(pd.Series(counts, index=labels))

    chart_columns[1].markdown("**Study hours and exam scores**")
    chart_columns[1].scatter_chart(
        filtered[["hours_studied", "exam_score"]],
        x="hours_studied",
        y="exam_score",
    )


def render_add_form(frame: pd.DataFrame) -> None:
    st.markdown("#### Add student")
    with st.form("add_student_form", clear_on_submit=True):
        student_id = st.text_input("Student ID (leave blank to generate one)")
        fields = render_student_fields(None, "add")
        submitted = st.form_submit_button("Add student")

    if submitted:
        new_id = student_id.strip() or next_student_id(frame)
        values = (new_id,) + tuple(fields[column] for column in STUDENT_COLUMNS[1:])
        try:
            add_student(values)
        except sqlite3.IntegrityError:
            st.error(f"Student ID '{new_id}' already exists.")
        else:
            st.success(f"Student '{new_id}' added.")
            st.rerun()


def render_update_form(frame: pd.DataFrame) -> None:
    st.markdown("#### Update student")
    student_ids = frame["student_id"].astype(str).tolist()
    selected_id = st.selectbox("Student ID to update", student_ids, key="update_student_id")
    student = frame.loc[frame["student_id"].astype(str) == selected_id].iloc[0]
    with st.form("update_student_form"):
        # The student ID is part of the widget keys, so the form fields show the
        # newly selected student's data instead of the previous student's values
        fields = render_student_fields(student, f"update_{selected_id}")
        submitted = st.form_submit_button("Save changes")

    if submitted:
        values = (selected_id,) + tuple(fields[column] for column in STUDENT_COLUMNS[1:])
        update_student(selected_id, values)
        st.success(f"Student '{selected_id}' updated.")
        st.rerun()


def render_database_tools(frame: pd.DataFrame) -> None:
    st.subheader("SQLite student records")
    search_id = st.text_input("Search by student ID", key="search_student_id")
    if search_id.strip():
        matches = frame[frame["student_id"].astype(str) == search_id.strip()]
        if matches.empty:
            st.info(f"No student found with ID '{search_id.strip()}'.")
        else:
            show_table(matches)

    show_table(frame)
    if frame.empty:
        st.info("Import the CSV before using student record management.")
        return

    add_tab, update_tab, delete_tab = st.tabs(["Create", "Update", "Delete"])
    with add_tab:
        render_add_form(frame)
    with update_tab:
        render_update_form(frame)
    with delete_tab:
        selected_id = st.selectbox(
            "Student ID to delete", frame["student_id"].astype(str).tolist(), key="delete_student_id"
        )
        confirm = st.checkbox(f"Confirm deletion of student '{selected_id}'")
        if st.button("Delete student", disabled=not confirm):
            delete_student(selected_id)
            st.success(f"Student '{selected_id}' deleted.")
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="Student Performance Analytics", layout="wide")
    st.title("Student Performance Analytics and Management System")
    initialize_database()

    with st.sidebar:
        st.header("CSV dataset")
        uploaded_file = st.file_uploader("Upload the provided student CSV", type=["csv"])
        prepared_frame: pd.DataFrame | None = None
        missing_values: pd.Series | None = None
        if uploaded_file is not None:
            try:
                prepared_frame, missing_values = prepare_csv(uploaded_file)
            except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
                st.error(f"Could not load the CSV: {error}")
            else:
                st.success(f"Loaded {len(prepared_frame)} student records.")
                if st.button("Import CSV to database (replace existing records)"):
                    try:
                        import_records(prepared_frame)
                    except sqlite3.Error as error:
                        st.error(f"Database import failed: {error}")
                    else:
                        st.success("CSV records imported into SQLite.")
                        st.rerun()

    students = read_students()
    if prepared_frame is not None:
        if missing_values is not None:
            st.markdown("**Missing values found in the uploaded CSV**")
            show_table(missing_values.rename("Missing values").to_frame())
        show_analysis(prepared_frame)
    elif students.empty:
        st.info("Upload the provided CSV in the sidebar to preview, analyze, and import student records.")
    else:
        show_analysis(students)

    if not students.empty:
        show_dashboard(students)
    render_database_tools(students)


if __name__ == "__main__":
    main()
