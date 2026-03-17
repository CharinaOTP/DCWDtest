# ============================================================
# VEMS - Vehicle & Equipment Monitoring System
# Full Professional Implementation (Part 1 of 5)
# ============================================================

import os
from datetime import date, datetime
import bcrypt
import pandas as pd
import numpy as np
import streamlit as st
from sqlalchemy import (
    create_engine, Column, Integer, String, Float,
    Date, DateTime, ForeignKey, LargeBinary, select, Text
)
from sqlalchemy.orm import declarative_base, relationship, Session
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from PyPDF2 import PdfMerger
import zipfile

# ============================================================
# ==== CONFIG & FOLDERS ======================================
# ============================================================

APP_TITLE = "DCWD: VEHICLE & EQUIPMENT MONITORING SYSTEM (VEMS)"
DB_FOLDER = "data"
DB_FILE = os.path.join(DB_FOLDER, "vems_nt.sqlite")
DEFAULT_TOLERANCE = 0.10  # ±10%

if not os.path.exists(DB_FOLDER):
    os.makedirs(DB_FOLDER)

Base = declarative_base()
engine = create_engine(f"sqlite:///{DB_FILE}", echo=False, future=True)

# ============================================================
# ==== DATABASE MODELS =======================================
# ============================================================

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    username = Column(String, unique=True, nullable=False)
    password_hash = Column(String, nullable=False)
    role = Column(String, default="Viewer")  # Admin or Viewer
    created_at = Column(DateTime, default=datetime.now)


class Vehicle(Base):
    __tablename__ = "vehicles"
    id = Column(Integer, primary_key=True)
    plate = Column(String, unique=True, nullable=False)
    name = Column(String, nullable=True)
    created_by = Column(String)
    created_at = Column(DateTime, default=datetime.now)
    trips = relationship(
        "Trip", back_populates="vehicle",
        cascade="all, delete-orphan"
    )


class Trip(Base):
    __tablename__ = "trips"
    id = Column(Integer, primary_key=True)
    vehicle_id = Column(Integer, ForeignKey("vehicles.id"), nullable=False)
    trip_date = Column(Date, nullable=False)
    odo_start = Column(Integer, nullable=False)
    odo_end = Column(Integer, nullable=False)
    fuel_liters = Column(Float, nullable=False)
    created_by = Column(String)
    created_at = Column(DateTime, default=datetime.now)
    vehicle = relationship("Vehicle", back_populates="trips")


class FileUpload(Base):
    __tablename__ = "files"
    id = Column(Integer, primary_key=True)
    filename = Column(String, nullable=False)
    data = Column(LargeBinary, nullable=False)
    uploaded_by = Column(String)
    uploaded_at = Column(DateTime, default=datetime.now)


class SystemLog(Base):
    __tablename__ = "system_logs"
    id = Column(Integer, primary_key=True)
    action_type = Column(String, nullable=False)  # Vehicle, Trip, File, User
    description = Column(Text, nullable=False)
    actor = Column(String, nullable=True)
    timestamp = Column(DateTime, default=datetime.now)


Base.metadata.create_all(engine)

# ============================================================
# ==== DB SESSION ============================================
# ============================================================

def get_session():
    return Session(bind=engine, future=True)

# ============================================================
# ==== AUTH & USER MGMT ======================================
# ============================================================

def seed_admin():
    """Seed default admin user if DB is empty"""
    with get_session() as s:
        if not s.query(User).count():
            pw_hash = bcrypt.hashpw("admin123".encode(), bcrypt.gensalt()).decode()
            s.add(User(username="admin", password_hash=pw_hash, role="Admin"))
            s.commit()
seed_admin()

def login_user(username, password):
    """Login validation"""
    with get_session() as s:
        user = s.query(User).filter(User.username == username).first()
        if user and bcrypt.checkpw(password.encode(), user.password_hash.encode()):
            return {"id": user.id, "username": user.username, "role": user.role}
    return None

def add_user(username, password, role="Viewer", actor="system"):
    """Add new user"""
    with get_session() as s:
        if s.query(User).filter(User.username == username).first():
            return False, "❌ Username already exists"
        pw_hash = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
        s.add(User(username=username, password_hash=pw_hash, role=role))
        s.add(SystemLog(
            action_type="User",
            description=f"User {username} added with role {role}",
            actor=actor
        ))
        s.commit()
    return True, f"✅ User {username} created"

def delete_user(user_id, actor="system"):
    """Delete user by ID"""
    with get_session() as s:
        u = s.get(User, int(user_id))
        if u:
            uname = u.username
            s.delete(u)
            s.add(SystemLog(
                action_type="User",
                description=f"User {uname} deleted",
                actor=actor
            ))
            s.commit()
            return True
    return False

# ============================================================
# ==== SYSTEM LOGGING ========================================
# ============================================================

def add_log(action_type, desc, actor="system"):
    """Centralized logging"""
    with get_session() as s:
        s.add(SystemLog(
            action_type=action_type,
            description=desc,
            actor=actor
        ))
        s.commit()

# ============================================================
# ==== HELPERS ===============================================
# ============================================================

def compute_trip_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute distance and ratio per trip with full precision (no rounding off)."""
    if df.empty:
        return df
    out = df.copy()
    out["distance_km"] = (out["odo_end"] - out["odo_start"]).astype(float)
    out["ratio_km_per_l"] = np.where(
        out["fuel_liters"] > 0,
        out["distance_km"] / out["fuel_liters"],
        np.nan
    )
    # Keep up to 6 decimal precision but never round down automatically
    out["ratio_km_per_l"] = out["ratio_km_per_l"].astype(float).map(lambda x: round(x, 6) if not pd.isna(x) else x)
    return out

def trimmed_mean(values):
    """Trimmed mean excluding min/max"""
    s = pd.Series(values).dropna().astype(float)
    if len(s) >= 3:
        s = s.sort_values().iloc[1:-1]
    return s.mean() if not s.empty else None

def generate_pdf_report(vehicle_name, df, nt, low, high, tol_pct):
    """Generate a PDF report for a vehicle"""
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    # Title
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, height - 50, f"Normal Travel Report: {vehicle_name}")

    # Summary
    c.setFont("Helvetica", 11)
    c.drawString(50, height - 80, f"Total of Normal Ratios: {df['ratio_km_per_l'].sum():.3f}")
    c.drawString(50, height - 100, f"Number of Samples: {len(df)}")
    c.drawString(50, height - 120, f"Average Fuel Consumption Ratio (NT): {nt:.3f} km/L")
    c.drawString(50, height - 140, f"Tolerance: ±{tol_pct*100:.1f}%")
    c.drawString(50, height - 160, f"High Range: {high:.3f}")
    c.drawString(50, height - 180, f"Low Range: {low:.3f}")
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, height - 210, f"Fuel Consumption Range {low:.2f} to {high:.2f}")

    # Table header
    c.setFont("Helvetica-Bold", 10)
    y = height - 250
    c.drawString(50, y, "Fuel Liters")
    c.drawString(120, y, "Odo Start")
    c.drawString(190, y, "Odo End")
    c.drawString(260, y, "Distance")
    c.drawString(330, y, "Ratio")
    c.drawString(420, y, "Notes")

    # Table rows
    c.setFont("Helvetica", 9)
    y -= 20
    for _, row in df.iterrows():
        c.drawString(50, y, str(row["fuel_liters"]))
        c.drawString(120, y, str(row["odo_start"]))
        c.drawString(190, y, str(row["odo_end"]))
        c.drawString(260, y, str(row["distance_km"]))
        c.drawString(330, y, f"{row['ratio_km_per_l']:.2f}" if pd.notna(row["ratio_km_per_l"]) else "")
        c.drawString(420, y, str(row.get("Notes", "")))
        y -= 15
        if y < 100:
            c.showPage()
            y = height - 50

    c.showPage()
    c.save()
    buffer.seek(0)
    return buffer

# ============================================================
# ==== STREAMLIT PAGE CONFIG =================================
# ============================================================

st.set_page_config(page_title=APP_TITLE, layout="wide")
if "user" not in st.session_state:
    st.session_state.user = None

# ============================================================
# ==== LOGIN PAGE ============================================
# ============================================================

if not st.session_state.user:
    st.title(APP_TITLE)
    st.subheader("Login Required")

    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login")
        if submitted:
            user = login_user(username, password)
            if user:
                st.session_state.user = user
                st.success(f"✅ Welcome {user['username']}!")
                st.rerun()
            else:
                st.error("❌ Invalid username or password")
    st.stop()

# END OF PART 1
# ============================================================
# ==== SIDEBAR NAVIGATION ====================================
# ============================================================

user = st.session_state.user
st.sidebar.title("Navigation")
menu = ["Trips", "NT Report", "File Uploads", "System Logs", "User Management", "Logout"]
if user["role"] == "Admin":
    menu.insert(0, "Vehicles")
choice = st.sidebar.radio("Go to", menu)

if choice == "Logout":
    st.session_state.user = None
    st.rerun()

# ============================================================
# ==== VEHICLE MANAGEMENT ====================================
# ============================================================

if choice == "Vehicles" and user["role"] == "Admin":
    st.subheader("🚐 Vehicle Management")

    with get_session() as s:
        vdf = pd.read_sql(select(Vehicle.id, Vehicle.plate, Vehicle.name, Vehicle.created_by, Vehicle.created_at), s.bind)

    col1, col2 = st.columns([3, 1])
    with col1:
        with st.form("add_vehicle_form"):
            plate = st.text_input("Plate *").upper()
            name = st.text_input("Name / Description")
            if st.form_submit_button("➕ Add Vehicle"):
                if plate.strip():
                    with get_session() as s:
                        if s.query(Vehicle).filter(Vehicle.plate == plate).first():
                            st.error("❌ Vehicle already exists")
                        else:
                            s.add(Vehicle(
                                plate=plate,
                                name=name.strip() or None,
                                created_by=user["username"]
                            ))
                            s.add(SystemLog(
                                action_type="Vehicle",
                                description=f"Vehicle {plate} added",
                                actor=user["username"]
                            ))
                            s.commit()
                            st.success(f"✅ Vehicle {plate} added")
                            st.rerun()
                else:
                    st.error("Plate is required")
    with col2:
        with st.form("delete_vehicle_form"):
            del_plate = st.text_input("Plate to Delete").upper()
            if st.form_submit_button("🗑️ Delete Vehicle"):
                if del_plate.strip():
                    with get_session() as s:
                        v = s.query(Vehicle).filter(Vehicle.plate == del_plate).first()
                        if v:
                            s.delete(v)
                            s.add(SystemLog(
                                action_type="Vehicle",
                                description=f"Vehicle {del_plate} deleted",
                                actor=user["username"]
                            ))
                            s.commit()
                            st.warning(f"🚨 Vehicle {del_plate} and its trips deleted")
                            st.rerun()
                        else:
                            st.error("❌ Vehicle not found")

    st.markdown("### Vehicle List")
    if vdf.empty:
        st.info("⚠️ No vehicles found")
    else:
        st.dataframe(vdf, use_container_width=True)


# ============================================================
# ==== MULTI-ROW TRIP ENTRY (Precision Safe Version) =========
# ============================================================

if choice == "Trips":
    st.subheader("📝 Encode Multiple Trips")

    with get_session() as s:
        vdf = pd.read_sql(select(Vehicle.id, Vehicle.plate, Vehicle.name), s.bind)

    if vdf.empty:
        st.warning("⚠️ No vehicles available. Add a vehicle first.")
    else:
        # Vehicle selection dropdown
        label_to_id = {f"{r.plate} — {r.name or ''}": int(r.id) for _, r in vdf.iterrows()}
        veh_label = st.selectbox("Select Vehicle", list(label_to_id.keys()))
        vid = label_to_id[veh_label]

        st.info("💡 Tip: You can edit fuel, odometer, and trip date before saving. "
                "All values are stored with full precision (no rounding).")

        # Editable trip table
        trips_input = st.data_editor(
            pd.DataFrame([
                {
                    "Trip Date": date.today(),
                    "Fuel Liters": 0.0000,
                    "Odo Start": 0.0000,
                    "Odo End": 0.0000
                } for _ in range(5)
            ]),
            num_rows="dynamic",
            use_container_width=True,
            key=f"trip_editor_{vid}"
        )

        # Save trips
        if st.button("💾 Save Trips"):
            saved = 0
            failed = 0
            with get_session() as s:
                for _, row in trips_input.dropna().iterrows():
                    try:
                        odo_start = float(row["Odo Start"])
                        odo_end = float(row["Odo End"])
                        fuel = float(row["Fuel Liters"])
                        t_date = pd.to_datetime(row["Trip Date"]).date()

                        if odo_end > odo_start and fuel > 0:
                            s.add(Trip(
                                vehicle_id=vid,
                                trip_date=t_date,
                                odo_start=odo_start,
                                odo_end=odo_end,
                                fuel_liters=fuel,
                                created_by=user["username"]
                            ))
                            saved += 1
                        else:
                            failed += 1
                    except Exception as e:
                        failed += 1
                        st.warning(f"⚠️ Skipped invalid row ({str(e)})")

                if saved > 0:
                    s.add(SystemLog(
                        action_type="Trip",
                        description=f"{saved} trip(s) saved for vehicle {veh_label} "
                                    f"({failed} invalid entries skipped)",
                        actor=user["username"]
                    ))
                s.commit()

            st.success(f"✅ {saved} trips successfully saved for {veh_label}")
            if failed:
                st.warning(f"⚠️ {failed} invalid entries were skipped.")
            st.rerun()
# END OF PART 2
# ============================================================
# ==== NT REPORT (Precise + Dynamic Column Control) ==========
# ============================================================

if choice == "NT Report":
    st.subheader("📊 Normal Travel Report (NT Report)")

    # unique key fixes duplicate slider errors
    tol_pct = st.slider("Tolerance (±%)", 5, 25, int(DEFAULT_TOLERANCE * 100),
                        key="tolerance_slider_nt") / 100
    search_term = st.text_input("🔍 Search by Plate or Vehicle Name", key="search_nt")

    # Load all trip + vehicle data
    query = """
      SELECT t.id, t.trip_date, v.plate, v.name,
             t.odo_start, t.odo_end, t.fuel_liters, v.id as vehicle_id
      FROM trips t
      JOIN vehicles v ON v.id = t.vehicle_id
      ORDER BY v.plate, t.trip_date
    """
    df = pd.read_sql(query, engine, parse_dates=["trip_date"])
    df = compute_trip_metrics(df)

    if df.empty:
        st.info("⚠️ No trips available yet.")
    else:
        pdf_buffers = []

        for plate, g in df.groupby("plate"):
            # Filter by search term
            if search_term and search_term.lower() not in plate.lower() and search_term.lower() not in str(g["name"].iloc[0]).lower():
                continue

            g = g.sort_values("trip_date").reset_index(drop=True)
            ratios = g["ratio_km_per_l"].dropna()
            nt = trimmed_mean(ratios)
            if nt is None:
                continue

            low, high = nt * (1 - tol_pct), nt * (1 + tol_pct)
            max_row = g.loc[g["ratio_km_per_l"].idxmax()]
            min_row = g.loc[g["ratio_km_per_l"].idxmin()]

            # Format precision
            g["Normal"] = g["ratio_km_per_l"].apply(lambda x: f"{x:.6f}" if pd.notna(x) else "")
            g["Highest & Lowest"] = ""
            g.loc[g["id"] == max_row["id"], ["Normal", "Highest & Lowest"]] = [None, f"🔵 HIGH {max_row['ratio_km_per_l']:.6f}"]
            g.loc[g["id"] == min_row["id"], ["Normal", "Highest & Lowest"]] = [None, f"🔴 LOW {min_row['ratio_km_per_l']:.6f}"]

            # Section Title + Inline Controls
            st.markdown(f"### 🚐 {plate} — {g['name'].iloc[0]}")
            control_cols = st.columns([1, 1, 1, 5])
            with control_cols[0]:
                st.markdown("**Add Column**")
                if st.button("➕", key=f"add_col_{plate}"):
                    g[f"Custom_{len(g.columns)+1}"] = ""
                    st.success("🟩 Column added.")
                    st.rerun()
            with control_cols[1]:
                st.markdown("**Delete Column**")
                if st.button("➖", key=f"del_col_{plate}"):
                    extra_cols = [c for c in g.columns if c.startswith("Custom_")]
                    if extra_cols:
                        g.drop(columns=extra_cols[-1], inplace=True)
                        st.warning("🟥 Last custom column deleted.")
                        st.rerun()
                    else:
                        st.info("ℹ️ No custom columns to delete.")
            with control_cols[2]:
                if st.button(f"🗑️ Delete ALL Trips for {plate}", key=f"del_trips_{plate}"):
                    with get_session() as s:
                        trips = s.query(Trip).filter(Trip.vehicle_id == int(g["vehicle_id"].iloc[0])).all()
                        for tr in trips:
                            s.delete(tr)
                        s.add(SystemLog(
                            action_type="Trip Delete",
                            description=f"All trips deleted for {plate}",
                            actor=user["username"]
                        ))
                        s.commit()
                    st.warning(f"🚨 All trips for {plate} deleted")
                    st.rerun()

            # Editable Table
            if user["role"] == "Admin":
                edited = st.data_editor(
                    g[["id", "trip_date", "fuel_liters", "odo_start", "odo_end", "distance_km", "Normal", "Highest & Lowest"] + 
                      [c for c in g.columns if c.startswith("Custom_")]],
                    num_rows="fixed",
                    use_container_width=True,
                    key=f"editor_nt_{plate}"
                )

                if st.button(f"💾 Save Changes for {plate}", key=f"save_nt_{plate}"):
                    with get_session() as s:
                        updated = 0
                        for _, row in edited.iterrows():
                            try:
                                tr = s.get(Trip, int(row["id"]))
                                if tr:
                                    tr.odo_start = float(row["odo_start"])
                                    tr.odo_end = float(row["odo_end"])
                                    tr.fuel_liters = float(row["fuel_liters"])
                                    tr.trip_date = pd.to_datetime(row["trip_date"]).date()
                                    tr.created_at = datetime.now()
                                    updated += 1
                            except Exception as e:
                                st.warning(f"⚠️ Could not update row: {str(e)}")
                        if updated > 0:
                            s.add(SystemLog(
                                action_type="Trip Update",
                                description=f"{updated} trip(s) updated for {plate}",
                                actor=user["username"]
                            ))
                        s.commit()
                    st.success(f"✅ {updated} trip(s) updated for {plate}")
                    st.rerun()
            else:
                st.dataframe(
                    g[["trip_date", "fuel_liters", "odo_start", "odo_end", "distance_km", "Normal", "Highest & Lowest"]],
                    use_container_width=True
                )

            # Summary Section
            st.markdown(f"**Total of Normal Ratios:** {g['ratio_km_per_l'].sum():.6f}")
            st.markdown(f"**Number of Samples:** {len(g)}")
            st.markdown(f"**Average Fuel Consumption Ratio (NT):** {nt:.6f} km/L")
            st.markdown(f"**Tolerance:** ±{tol_pct*100:.1f}%")
            st.markdown(f"**High Range:** {high:.6f}")
            st.markdown(f"**Low Range:** {low:.6f}")
            st.markdown(f"### Range {low:.6f} → {high:.6f}")

            # Download per vehicle as PDF
            pdf_buffer = generate_pdf_report(f"{plate} — {g['name'].iloc[0]}", g, nt, low, high, tol_pct)
            pdf_buffers.append(pdf_buffer.getvalue())
            st.download_button(
                label=f"📄 Download {plate} Report (PDF)",
                data=pdf_buffer,
                file_name=f"NT_Report_{plate}_{date.today()}.pdf",
                mime="application/pdf",
                key=f"pdf_{plate}"
            )

        # Download all combined
        if pdf_buffers:
            merger = PdfMerger()
            for buf in pdf_buffers:
                merger.append(BytesIO(buf))
            merged_output = BytesIO()
            merger.write(merged_output)
            merger.close()
            merged_output.seek(0)
            st.download_button(
                label="📘 Download ALL Reports (Merged PDF)",
                data=merged_output,
                file_name=f"NT_AllReports_{date.today()}.pdf",
                mime="application/pdf",
                key="merged_nt_report"
            )
# END OF PART 3
# ============================================================
# ==== FILE UPLOADS (DB Stored, Download + Delete) ============
# ============================================================

if choice == "File Uploads":
    st.subheader("📂 File Uploads")

    uploaded = st.file_uploader("Upload file(s)", type=None, accept_multiple_files=True)
    if uploaded:
        for file in uploaded:
            with get_session() as s:
                s.add(FileUpload(
                    filename=file.name,
                    data=file.getvalue(),
                    uploaded_by=user["username"]
                ))
                s.add(SystemLog(
                    action_type="File Upload",
                    description=f"Uploaded {file.name}",
                    actor=user["username"]
                ))
                s.commit()
        st.success(f"✅ {len(uploaded)} file(s) uploaded successfully")

    with get_session() as s:
        fdf = pd.read_sql(
            select(FileUpload.id, FileUpload.filename, FileUpload.uploaded_by, FileUpload.uploaded_at),
            s.bind
        )

    if fdf.empty:
        st.info("⚠️ No files uploaded yet")
    else:
        for _, row in fdf.iterrows():
            cols = st.columns([6, 1, 1])  # filename, download, delete
            with cols[0]:
                st.write(f"📄 {row['filename']} (by {row['uploaded_by']} at {row['uploaded_at']:%Y-%m-%d %H:%M})")
            with cols[1]:
                with get_session() as s:
                    f = s.get(FileUpload, int(row["id"]))
                    if f:
                        st.download_button("⬇️", data=f.data, file_name=row["filename"], key=f"dl_{row['id']}")
            with cols[2]:
                if st.button("❌", key=f"del_{row['id']}"):
                    with get_session() as s:
                        f = s.get(FileUpload, int(row["id"]))
                        if f:
                            s.delete(f)
                            s.add(SystemLog(
                                action_type="File Delete",
                                description=f"Deleted file {row['filename']}",
                                actor=user["username"]
                            ))
                            s.commit()
                    st.warning(f"File {row['filename']} deleted")
                    st.rerun()


# ============================================================
# ==== USER MANAGEMENT (Admins only) =========================
# ============================================================

if choice == "User Management" and user["role"] == "Admin":
    st.subheader("👤 User Management")

    with get_session() as s:
        udf = pd.read_sql(select(User.id, User.username, User.role), s.bind)

    with st.form("add_user_form"):
        new_user = st.text_input("Username")
        new_pass = st.text_input("Password", type="password")
        new_role = st.selectbox("Role", ["Admin", "Viewer"])
        if st.form_submit_button("Add User"):
            if new_user.strip() and new_pass.strip():
                pw_hash = bcrypt.hashpw(new_pass.encode(), bcrypt.gensalt()).decode()
                with get_session() as s:
                    if s.query(User).filter(User.username == new_user.strip()).first():
                        st.error("❌ Username already exists")
                    else:
                        s.add(User(username=new_user.strip(), password_hash=pw_hash, role=new_role))
                        s.add(SystemLog(
                            action_type="User Add",
                            description=f"User {new_user} added with role {new_role}",
                            actor=user["username"]
                        ))
                        s.commit()
                        st.success(f"✅ User {new_user} added")
                        st.rerun()

    if udf.empty:
        st.info("⚠️ No users in the system")
    else:
        st.write("### Existing Users")
        for _, row in udf.iterrows():
            cols = st.columns([5, 1])  # user info, delete
            with cols[0]:
                st.write(f"👤 {row['username']} — {row['role']}")
            with cols[1]:
                if st.button("❌", key=f"userdel_{row['id']}"):
                    with get_session() as s:
                        u = s.get(User, int(row["id"]))
                        if u:
                            s.delete(u)
                            s.add(SystemLog(
                                action_type="User Delete",
                                description=f"Deleted user {row['username']}",
                                actor=user["username"]
                            ))
                            s.commit()
                    st.warning(f"User {row['username']} deleted")
                    st.rerun()


# ============================================================
# ==== SYSTEM LOGS (View + Delete) ===========================
# ============================================================

if choice == "System Logs" and user["role"] == "Admin":
    st.subheader("📝 System Logs")

    with get_session() as s:
        logs = pd.read_sql(
            select(SystemLog.id, SystemLog.action_type, SystemLog.description, SystemLog.actor, SystemLog.timestamp),
            s.bind
        )

    if logs.empty:
        st.info("⚠️ No logs available")
    else:
        for _, row in logs.iterrows():
            cols = st.columns([6, 1])  # log text, delete
            with cols[0]:
                st.write(f"📝 [{row['timestamp']:%Y-%m-%d %H:%M}] {row['actor']} → {row['action_type']} — {row['description']}")
            with cols[1]:
                if st.button("❌", key=f"logdel_{row['id']}"):
                    with get_session() as s:
                        l = s.get(SystemLog, int(row["id"]))
                        if l:
                            s.delete(l)
                            s.commit()
                    st.warning("Log entry deleted")
                    st.rerun()

# END OF PART 4
# ============================================================
# ==== VEHICLE MANAGEMENT (with Delete Inline Option) =========
# ============================================================

# if choice == "Vehicles" and user["role"] == "Admin":
#     st.subheader("🚗 Vehicle Management")

#     with get_session() as s:
#         vdf = pd.read_sql(select(Vehicle.id, Vehicle.plate, Vehicle.name), s.bind)

#     cols = st.columns([3, 2])
#     with cols[0]:
#         with st.form("add_vehicle_form"):
#             plate = st.text_input("Plate *")
#             name = st.text_input("Name / Description")
#             if st.form_submit_button("Add Vehicle"):
#                 if plate.strip():
#                     with get_session() as s:
#                         if s.query(Vehicle).filter(Vehicle.plate == plate.strip().upper()).first():
#                             st.error("❌ Vehicle already exists")
#                         else:
#                             s.add(Vehicle(
#                                 plate=plate.strip().upper(),
#                                 name=name.strip() or None,
#                                 created_by=user["username"]
#                             ))
#                             s.add(SystemLog(
#                                 action_type="Vehicle Add",
#                                 description=f"Vehicle {plate.strip().upper()} added",
#                                 actor=user["username"]
#                             ))
#                             s.commit()
#                             st.success("✅ Vehicle added")
#                             st.rerun()
#                 else:
#                     st.error("Plate is required")
#     with cols[1]:
#         st.write("### Delete Vehicle")
#         del_plate = st.text_input("Enter Plate to Delete")
#         if st.button("❌ Delete Vehicle"):
#             with get_session() as s:
#                 v = s.query(Vehicle).filter(Vehicle.plate == del_plate.strip().upper()).first()
#                 if v:
#                     s.delete(v)  # cascades trips
#                     s.add(SystemLog(
#                         action_type="Vehicle Delete",
#                         description=f"Vehicle {del_plate} deleted (with trips)",
#                         actor=user["username"]
#                     ))
#                     s.commit()
#                     st.warning(f"Vehicle {del_plate} deleted with all trips")
#                     st.rerun()
#                 else:
#                     st.info("⚠️ Vehicle not found")

#     if not vdf.empty:
#         st.dataframe(vdf, use_container_width=True)
#     else:
#         st.info("⚠️ No vehicles in the system")


# ============================================================
# ==== NT REPORT (with Column Add/Delete & PDF Export) ========
# ============================================================

if choice == "NT Report":
    st.subheader("Normal Travel Report")

    tol_pct = st.slider("Tolerance (±%)", 5, 25, int(DEFAULT_TOLERANCE*100)) / 100
    search_term = st.text_input("🔍 Search by Plate or Vehicle Name")

    q = """
      SELECT t.id, t.trip_date, v.plate, v.name,
             t.odo_start, t.odo_end, t.fuel_liters, v.id as vehicle_id
      FROM trips t JOIN vehicles v ON v.id = t.vehicle_id
      ORDER BY v.plate, t.trip_date
    """
    df = pd.read_sql(q, engine, parse_dates=["trip_date"])
    df = compute_trip_metrics(df)

    if df.empty:
        st.info("⚠️ No trips available")
    else:
        pdf_buffers = []
        for plate, g in df.groupby("plate"):
            if search_term and search_term.lower() not in plate.lower() and search_term.lower() not in str(g["name"].iloc[0]).lower():
                continue

            g = g.sort_values("trip_date").reset_index(drop=True)
            ratios = g["ratio_km_per_l"].dropna()
            nt = trimmed_mean(ratios)
            if nt is None:
                continue

            low, high = nt*(1-tol_pct), nt*(1+tol_pct)
            max_row = g.loc[g["ratio_km_per_l"].idxmax()]
            min_row = g.loc[g["ratio_km_per_l"].idxmin()]

            g["Normal"] = g["ratio_km_per_l"]
            g["Highest & Lowest"] = ""
            g.loc[g["id"] == max_row["id"], ["Normal","Highest & Lowest"]] = [None, f"🔵 HIGH {max_row['ratio_km_per_l']:.2f}"]
            g.loc[g["id"] == min_row["id"], ["Normal","Highest & Lowest"]] = [None, f"🔴 LOW {min_row['ratio_km_per_l']:.2f}"]

            st.markdown(f"### {plate} — {g['name'].iloc[0]}")

            # Add/Delete Columns controls
            col_ops = st.columns([1,1,6])
            with col_ops[0]:
                new_col = st.text_input(f"➕ Column name ({plate})", key=f"addcol_{plate}")
                if st.button(f"Add Column {plate}"):
                    g[new_col] = ""
                    st.info(f"Column '{new_col}' added (temporary, not saved in DB)")
            with col_ops[1]:
                del_col = st.text_input(f"➖ Column to delete ({plate})", key=f"delcol_{plate}")
                if st.button(f"Delete Column {plate}"):
                    if del_col in g.columns:
                        g = g.drop(columns=[del_col])
                        st.warning(f"Column '{del_col}' deleted (temporary view only)")
                    else:
                        st.error("Column not found")

            # Editable trips
            if user["role"] == "Admin":
                edited = st.data_editor(
                    g[["id","trip_date","fuel_liters","odo_start","odo_end","distance_km","Normal","Highest & Lowest"]],
                    num_rows="fixed",
                    use_container_width=True,
                    key=f"editor_{plate}"
                )
                if st.button(f"💾 Save Changes for {plate}"):
                    try:
                        with get_session() as s:
                            updated = 0
                            for _, row in edited.iterrows():
                                tr = s.get(Trip, int(row["id"]))
                                if tr:
                                    tr.odo_start = int(row["odo_start"])
                                    tr.odo_end = int(row["odo_end"])
                                    tr.fuel_liters = float(row["fuel_liters"])
                                    tr.trip_date = row["trip_date"].date()
                                    updated += 1
                            s.commit()
                        st.success(f"✅ {updated} trip(s) updated for {plate}")
                        st.rerun()
                    except Exception as e:
                        st.error(f"⚠️ Could not save changes: {str(e)}")
            else:
                st.dataframe(g, use_container_width=True)

            # Download PDF per vehicle
            pdf_buffer = generate_pdf_report(f"{plate} — {g['name'].iloc[0]}", g, nt, low, high, tol_pct)
            pdf_buffers.append(pdf_buffer.getvalue())
            st.download_button(
                label="📄 Download Report",
                data=pdf_buffer,
                file_name=f"NT_Report_{plate}_{date.today()}.pdf",
                mime="application/pdf"
            )

            # Delete this vehicle’s trips only
            if user["role"] == "Admin":
                if st.button(f"❌ Delete All Trips for {plate}"):
                    with get_session() as s:
                        s.query(Trip).filter(Trip.vehicle_id == int(g["vehicle_id"].iloc[0])).delete()
                        s.commit()
                    st.warning(f"All trips for {plate} deleted")
                    st.rerun()

        # Merge all PDFs into one file
        if pdf_buffers:
            merger = PdfMerger()
            for buf in pdf_buffers:
                merger.append(BytesIO(buf))
            merged_output = BytesIO()
            merger.write(merged_output)
            merger.close()
            merged_output.seek(0)
            st.download_button(
                label="Download ALL Reports (Merged)",
                data=merged_output,
                file_name=f"NT_AllReports_{date.today()}.pdf",
                mime="application/pdf"
            )

# ============================================================
# ==== END OF SYSTEM =========================================
# ============================================================

st.sidebar.info("VEMS fully loaded. Use the sidebar to navigate.")

