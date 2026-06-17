"""Streamlit demo UI.

The UI is fully decoupled from the API — it only knows the API base URL
(env var ``API_URL``, default ``http://localhost:8000``). Run it with:

    streamlit run ui/streamlit_app.py
"""
from __future__ import annotations

import os
import pandas as pd
from urllib.parse import urljoin

import requests
import streamlit as st


API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")


def main() -> None:
    st.set_page_config(
        page_title="AetherFire AI | Hazard Detection Suite",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Injected Custom CSS for rich aesthetics and modern dark styling
    st.markdown(
        """
        <style>
        /* Modern Fonts & Global Styles */
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
        
        .stApp {
            background-color: #0d0e12;
            color: #e2e8f0;
            font-family: 'Outfit', sans-serif;
        }
        
        /* Custom card styling */
        .premium-card {
            background: rgba(30, 41, 59, 0.35);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            padding: 24px;
            box-shadow: 0 4px 30px rgba(0, 0, 0, 0.2);
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
            margin-bottom: 24px;
        }
        
        /* Header styling */
        .header-container {
            padding: 20px 0;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
            margin-bottom: 24px;
        }
        
        .gradient-title {
            background: linear-gradient(135deg, #ff4b4b 0%, #ff8f3d 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 700;
            font-size: 2.5rem;
            margin: 0;
            letter-spacing: -0.02em;
        }
        
        .subtitle {
            color: #94a3b8;
            font-size: 1.1rem;
            margin-top: 6px;
            font-weight: 300;
        }

        /* Metric styling */
        .metric-container {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }
        .custom-metric {
            background: rgba(255, 255, 255, 0.02);
            border: 1px solid rgba(255, 255, 255, 0.06);
            border-radius: 12px;
            padding: 16px;
            text-align: center;
            transition: all 0.3s ease;
        }
        .custom-metric:hover {
            background: rgba(255, 255, 255, 0.04);
            border-color: rgba(255, 75, 75, 0.3);
            transform: translateY(-2px);
            box-shadow: 0 4px 20px rgba(255, 75, 75, 0.05);
        }
        .metric-label {
            font-size: 0.8rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 6px;
        }
        .metric-val {
            font-size: 1.6rem;
            font-weight: 600;
            color: #f8fafc;
        }
        
        /* Alert banner styling */
        .alert-banner {
            display: flex;
            align-items: center;
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.12) 0%, rgba(249, 115, 22, 0.12) 100%);
            border: 1px solid rgba(239, 68, 68, 0.35);
            border-radius: 12px;
            padding: 16px;
            margin-bottom: 24px;
            animation: pulse-border 2.5s infinite;
        }
        
        @keyframes pulse-border {
            0% { border-color: rgba(239, 68, 68, 0.35); box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.1); }
            50% { border-color: rgba(239, 68, 68, 0.7); box-shadow: 0 0 15px rgba(239, 68, 68, 0.2); }
            100% { border-color: rgba(239, 68, 68, 0.35); box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.1); }
        }
        
        /* Alert badges */
        .badge-none { background: rgba(34, 197, 94, 0.15); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.3); padding: 4px 12px; border-radius: 9999px; font-weight: 600; display: inline-block; }
        .badge-low { background: rgba(234, 179, 8, 0.15); color: #facc15; border: 1px solid rgba(234, 179, 8, 0.3); padding: 4px 12px; border-radius: 9999px; font-weight: 600; display: inline-block; }
        .badge-medium { background: rgba(249, 115, 22, 0.15); color: #fb923c; border: 1px solid rgba(249, 115, 22, 0.3); padding: 4px 12px; border-radius: 9999px; font-weight: 600; display: inline-block; }
        .badge-high { background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.5); padding: 4px 12px; border-radius: 9999px; font-weight: 600; display: inline-block; }
        
        /* Sidebar styling custom */
        [data-testid="stSidebar"] {
            background-color: #08090d;
            border-right: 1px solid rgba(255, 255, 255, 0.05);
        }
        
        /* Tab styling overrides */
        .stTabs [data-baseweb="tab-list"] {
            gap: 12px;
            background-color: rgba(30, 41, 59, 0.2);
            padding: 6px;
            border-radius: 14px;
            border: 1px solid rgba(255, 255, 255, 0.06);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 10px;
            padding: 10px 20px;
            color: #94a3b8;
            font-weight: 500;
            transition: all 0.25s ease;
        }
        .stTabs [data-baseweb="tab"]:hover {
            color: #f8fafc;
            background-color: rgba(255, 255, 255, 0.03);
        }
        .stTabs [aria-selected="true"] {
            color: #f8fafc !important;
            background-color: rgba(255, 75, 75, 0.18) !important;
            border: 1px solid rgba(255, 75, 75, 0.3) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # 1. Header Section
    st.markdown(
        """
        <div class="header-container">
            <h1 class="gradient-title">🔥 AetherFire AI</h1>
            <div class="subtitle">Next-Generation Hazard Detection & Temporal Segmentation Suite</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Sidebar Control Panel
    with st.sidebar:
        st.markdown("### 🛠️ System Control Panel")
        
        # Connection Health Check
        api_online = False
        try:
            health_check = requests.get(f"{API_URL}/health", timeout=3)
            if health_check.status_code == 200:
                api_online = True
        except requests.RequestException:
            pass
            
        if api_online:
            st.markdown(
                """
                <div style="background: rgba(34, 197, 94, 0.08); border: 1px solid rgba(34, 197, 94, 0.25); border-radius: 10px; padding: 12px; margin-bottom: 20px;">
                    <div style="font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em;">Edge Pipeline Status</div>
                    <div style="font-size: 1rem; color: #4ade80; font-weight: 600; display: flex; align-items: center; margin-top: 4px;">
                        <span style="height: 8px; width: 8px; background-color: #22c55e; border-radius: 50%; display: inline-block; margin-right: 8px; box-shadow: 0 0 8px #22c55e;"></span>
                        ONLINE
                    </div>
                    <div style="font-size: 0.75rem; color: #64748b; margin-top: 4px;">Connected to API at target url</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                """
                <div style="background: rgba(239, 68, 68, 0.08); border: 1px solid rgba(239, 68, 68, 0.25); border-radius: 10px; padding: 12px; margin-bottom: 20px;">
                    <div style="font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em;">Edge Pipeline Status</div>
                    <div style="font-size: 1rem; color: #f87171; font-weight: 600; display: flex; align-items: center; margin-top: 4px;">
                        <span style="height: 8px; width: 8px; background-color: #ef4444; border-radius: 50%; display: inline-block; margin-right: 8px; box-shadow: 0 0 8px #ef4444;"></span>
                        OFFLINE
                    </div>
                    <div style="font-size: 0.75rem; color: #64748b; margin-top: 4px;">Could not contact local endpoint</div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
        st.markdown(f"**Endpoint URL:** `{API_URL}`")
        st.markdown("---")
        st.markdown("#### ⚙️ Pipeline Specifications")
        st.markdown(
            """
            *   **Target Video FPS:** `5.0 Hz`
            *   **Decision Buffer (N):** `5 frames`
            *   **Min Confirm Vote (K):** `3 frames`
            *   **Motion Threshold:** `20`
            *   **Min Component Size:** `200 px²`
            """
        )
        st.markdown("---")
        st.markdown("#### 📝 Pipeline Processing")
        st.markdown(
            """
            1. **Enhance**: Local contrast normalization
            2. **Segment**: HSV dual-band masking
            3. **Clean**: Morphology Open/Close filter
            4. **Gating**: Frame diffing (Video only)
            5. **Detect**: Contour structural analysis
            6. **Smoother**: Sliding voting window
            """
        )

    tab_img, tab_vid, tab_audit = st.tabs(["🖼️ Batch Image Analyzer", "🎥 Video Flow Inspector", "📋 Historical Audit Logs"])

    with tab_img:
        uploaded_files = st.file_uploader(
            "Select one or more input images for hazard verification",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="image_uploader",
        )
        if not uploaded_files:
            st.info("💡 Upload images to trigger the AetherFire batch segmenter.")
        else:
            files_payload = [
                ("files", (f.name, f.getvalue(), f.type))
                for f in uploaded_files
            ]

            with st.spinner("Processing batch pipeline…"):
                try:
                    response = requests.post(
                        f"{API_URL}/detect/batch",
                        files=files_payload,
                        timeout=120,
                    )
                except requests.RequestException as exc:
                    st.error(f"Could not reach API: {exc}")
                    return

            if response.status_code != 200:
                st.error(f"API error {response.status_code}: {response.text}")
                return

            results = response.json()

            # ---- Summary table for batch run
            st.subheader("Batch Run Analytics")
            summary_data = []
            for f, payload in zip(uploaded_files, results):
                decision = payload["decision"]
                risk = decision["risk_level"]
                risk_emoji = {"none": "🟢", "low": "🟡", "medium": "🟠", "high": "🔴"}.get(risk, "⚪")
                summary_data.append({
                    "Filename": f.name,
                    "Fire Detected": "Yes" if decision["fire_detected"] else "No",
                    "Smoke Detected": "Yes" if decision["smoke_detected"] else "No",
                    "Risk Level": f"{risk_emoji} {risk.upper()}",
                    "Confidence": f"{decision['confidence'] * 100:.1f}%",
                })
            st.table(summary_data)

            st.markdown("---")
            st.subheader("Individual File Insights")

            # Create tabs for each processed file
            tab_names = [f.name for f in uploaded_files]
            tabs = st.tabs(tab_names)

            for tab, f, payload in zip(tabs, uploaded_files, results):
                with tab:
                    decision = payload["decision"]
                    artifacts = payload["artifacts"]
                    detections = payload["detections"]
                    timings = payload.get("timings_ms", {})

                    # ---- Alert Banner if Hazard
                    if decision["fire_detected"] or decision["smoke_detected"]:
                        st.markdown(
                            f"""
                            <div class="alert-banner">
                                <span style="font-size: 1.5rem; margin-right: 12px; line-height: 1;">🚨</span>
                                <div>
                                    <strong style="color: #f87171;">HAZARD STATE ENCOUNTERED:</strong> 
                                    Active fire or smoke contours identified in the frame. Proceed with safety protocols.
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    # ---- Decision panel
                    risk_level = decision["risk_level"].upper()
                    risk_badge = ""
                    if risk_level == "NONE":
                        risk_badge = '<span class="badge-none">NONE</span>'
                    elif risk_level == "LOW":
                        risk_badge = '<span class="badge-low">LOW</span>'
                    elif risk_level == "MEDIUM":
                        risk_badge = '<span class="badge-medium">MEDIUM</span>'
                    elif risk_level == "HIGH":
                        risk_badge = '<span class="badge-high">HIGH</span>'

                    st.markdown(
                        f"""
                        <div class="metric-container">
                            <div class="custom-metric">
                                <div class="metric-label">Fire Confirmed</div>
                                <div class="metric-val">{"🔴 YES" if decision["fire_detected"] else "🟢 NO"}</div>
                            </div>
                            <div class="custom-metric">
                                <div class="metric-label">Smoke Confirmed</div>
                                <div class="metric-val">{"💨 YES" if decision["smoke_detected"] else "🟢 NO"}</div>
                            </div>
                            <div class="custom-metric">
                                <div class="metric-label">Threat Level</div>
                                <div class="metric-val">{risk_badge}</div>
                            </div>
                            <div class="custom-metric">
                                <div class="metric-label">Confidence</div>
                                <div class="metric-val">{decision["confidence"] * 100:.1f}%</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # ---- Primary Visualizer (Side-by-side)
                    st.markdown("### 🔍 Primary Outputs")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.caption("🖼️ Input Source")
                        st.image(urljoin(API_URL + "/", artifacts["original"].lstrip("/")), use_container_width=True)
                    with col2:
                        st.caption("🎯 Detection Overlay")
                        st.image(urljoin(API_URL + "/", artifacts["detection_visualization"].lstrip("/")), use_container_width=True)

                    # ---- Diagnostics Masks
                    with st.expander("🔬 Intermediate Diagnostic Masks", expanded=False):
                        stage_specs = [
                            ("Enhanced Image", artifacts["enhanced"]),
                            ("Raw Fire Mask", artifacts["fire_mask"]),
                            ("Cleaned Fire Mask", artifacts["cleaned_fire_mask"]),
                            ("Raw Smoke Mask", artifacts["smoke_mask"]),
                            ("Cleaned Smoke Mask", artifacts["cleaned_smoke_mask"]),
                        ]
                        grid = st.columns(len(stage_specs))
                        for i, (label, rel_url) in enumerate(stage_specs):
                            with grid[i]:
                                st.caption(label)
                                st.image(urljoin(API_URL + "/", rel_url.lstrip("/")), use_container_width=True)

                    # ---- Detections + timings
                    left, right = st.columns(2)
                    with left:
                        st.subheader("📋 Class Detections")
                        if detections:
                            st.dataframe(detections, use_container_width=True)
                        else:
                            st.info("No bounding box contours triggered detection limits.")
                    with right:
                        st.subheader("⏱️ Step-by-Step Timings")
                        if timings:
                            timing_df = pd.DataFrame(
                                [{"Stage": k.capitalize(), "Time (ms)": v} for k, v in timings.items()]
                            )
                            st.bar_chart(timing_df.set_index("Stage"))
                            st.json(timings)

                    with st.expander("📄 Raw API Response Payload"):
                        st.json(payload)

    with tab_vid:
        uploaded_video = st.file_uploader(
            "Select input video flow for temporal analysis",
            type=["mp4", "avi", "mov", "mkv"],
            key="video_uploader",
        )
        if not uploaded_video:
            st.info("💡 Upload a video file to trigger the AetherFire temporal smoother.")
        else:
            with st.spinner("Processing video frame-by-frame (applying motion differencing)…"):
                try:
                    response = requests.post(
                        f"{API_URL}/detect_video",
                        files={"file": (uploaded_video.name, uploaded_video.getvalue(), uploaded_video.type)},
                        timeout=300,
                    )
                except requests.RequestException as exc:
                    st.error(f"Could not reach API: {exc}")
                    return

            if response.status_code != 200:
                st.error(f"API error {response.status_code}: {response.text}")
                return

            payload = response.json()
            decision = payload["decision"]
            artifacts = payload["artifacts"]
            timings = payload.get("timings_ms", {})

            # ---- Alert Banner if Hazard
            if decision["fire_detected"] or decision["smoke_detected"]:
                st.markdown(
                    f"""
                    <div class="alert-banner">
                        <span style="font-size: 1.5rem; margin-right: 12px; line-height: 1;">🚨</span>
                        <div>
                            <strong style="color: #f87171;">TEMPORAL HAZARD CONFIRMED:</strong> 
                            Hazardous motion-gated fire or smoke signatures sustained over temporal voting windows.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # ---- Decision panel
            risk_level = decision["risk_level"].upper()
            risk_badge = ""
            if risk_level == "NONE":
                risk_badge = '<span class="badge-none">NONE</span>'
            elif risk_level == "LOW":
                risk_badge = '<span class="badge-low">LOW</span>'
            elif risk_level == "MEDIUM":
                risk_badge = '<span class="badge-medium">MEDIUM</span>'
            elif risk_level == "HIGH":
                risk_badge = '<span class="badge-high">HIGH</span>'

            st.markdown(
                f"""
                <div class="metric-container">
                    <div class="custom-metric">
                        <div class="metric-label">Fire Confirmed</div>
                        <div class="metric-val">{"🔴 YES" if decision["fire_detected"] else "🟢 NO"}</div>
                    </div>
                    <div class="custom-metric">
                        <div class="metric-label">Smoke Confirmed</div>
                        <div class="metric-val">{"💨 YES" if decision["smoke_detected"] else "🟢 NO"}</div>
                    </div>
                    <div class="custom-metric">
                        <div class="metric-label">Risk Level</div>
                        <div class="metric-val">{risk_badge}</div>
                    </div>
                    <div class="custom-metric">
                        <div class="metric-label">Overall Confidence</div>
                        <div class="metric-val">{decision["confidence"] * 100:.1f}%</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("---")
            st.subheader("📺 Video Stream Playback")

            left_col, right_col = st.columns(2)
            with left_col:
                st.caption("🎥 Original Source Video")
                st.video(urljoin(API_URL + "/", artifacts["original_video"].lstrip("/")))
            with right_col:
                st.caption("🎯 Motion-Gated Detections (Annotated)")
                st.video(urljoin(API_URL + "/", artifacts["annotated_video"].lstrip("/")))

            # ---- High-Confidence Threat Previews
            best_fire = artifacts.get("best_fire_frame")
            best_smoke = artifacts.get("best_smoke_frame")

            if best_fire or best_smoke:
                st.markdown("---")
                st.subheader("🖼️ High-Confidence Threat Previews")
                
                cols_previews = st.columns(2)
                
                with cols_previews[0]:
                    if best_fire:
                        st.caption("🔥 Highest Confidence Fire Frame")
                        st.image(urljoin(API_URL + "/", best_fire.lstrip("/")), use_container_width=True)
                    else:
                        st.info("No active fire threat frames detected to preview.")
                        
                with cols_previews[1]:
                    if best_smoke:
                        st.caption("💨 Highest Confidence Smoke Frame")
                        st.image(urljoin(API_URL + "/", best_smoke.lstrip("/")), use_container_width=True)
                    else:
                        st.info("No active smoke threat frames detected to preview.")

            # Fetch detailed frame stats for time series chart
            frames_data = []
            try:
                res_url = urljoin(API_URL + "/", artifacts["result_json"].lstrip("/"))
                res_data = requests.get(res_url, timeout=10).json()
                frames_data = res_data.get("frames", [])
            except Exception as e:
                st.warning(f"Could not retrieve frame analytics: {e}")

            if frames_data:
                st.markdown("---")
                st.subheader("📈 Temporal Analytics")
                
                chart_rows = []
                for frame in frames_data:
                    f_dec = frame["decision"]
                    chart_rows.append({
                        "Frame Index": frame["frame_index"],
                        "Smoothed Confidence": f_dec["confidence"],
                        "Fire Threat": 1.0 if f_dec["fire_detected"] else 0.0,
                        "Smoke Threat": 1.0 if f_dec["smoke_detected"] else 0.0,
                    })
                df_frames = pd.DataFrame(chart_rows)
                
                chart_col, table_col = st.columns([2, 1])
                with chart_col:
                    st.caption("Confidence Timeline")
                    st.line_chart(df_frames.set_index("Frame Index")[["Smoothed Confidence"]])
                with table_col:
                    st.caption("Threat Timeline")
                    st.area_chart(df_frames.set_index("Frame Index")[["Fire Threat", "Smoke Threat"]])

            st.markdown("---")
            st.subheader("⏱️ Processing Stats")
            st.json(timings)

            with st.expander("📄 Raw API Response Payload"):
                st.json(payload)

    with tab_audit:
        st.subheader("📊 Operational Analytics & Audit Logs")
        
        # 1. Fetch Stats
        stats = {}
        try:
            res_stats = requests.get(f"{API_URL}/audit_logs/stats", timeout=10)
            if res_stats.status_code == 200:
                stats = res_stats.json()
        except Exception as e:
            st.error(f"Could not load audit stats: {e}")
            
        total_runs = stats.get("total_runs", 0)
        fire_alerts = stats.get("fire_detections", 0)
        smoke_alerts = stats.get("smoke_detections", 0)
        avg_latency = stats.get("avg_processing_time_ms", 0.0)
        
        # Display KPIs
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        with kpi1:
            st.markdown(
                f"""
                <div class="custom-metric">
                    <div class="metric-label">Total Pipeline Runs</div>
                    <div class="metric-val" style="color: #6366f1;">{total_runs}</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        with kpi2:
            st.markdown(
                f"""
                <div class="custom-metric">
                    <div class="metric-label">Fire Detections</div>
                    <div class="metric-val" style="color: #ef4444;">🔥 {fire_alerts}</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        with kpi3:
            st.markdown(
                f"""
                <div class="custom-metric">
                    <div class="metric-label">Smoke Detections</div>
                    <div class="metric-val" style="color: #3b82f6;">💨 {smoke_alerts}</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        with kpi4:
            st.markdown(
                f"""
                <div class="custom-metric">
                    <div class="metric-label">Avg Latency</div>
                    <div class="metric-val" style="color: #10b981;">⏱️ {avg_latency} ms</div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
        st.markdown("---")
        
        # 2. Search & Filters
        st.markdown("### 🔍 Filter History")
        filter_col1, filter_col2, filter_col3 = st.columns(3)
        with filter_col1:
            search_query = st.text_input("Search Filename:", key="audit_search_input", placeholder="Enter part of filename...")
        with filter_col2:
            risk_filter = st.selectbox(
                "Risk Level:",
                options=["All", "None", "Low", "Medium", "High"],
                index=0,
                key="audit_risk_filter"
            )
        with filter_col3:
            type_filter = st.selectbox(
                "Source Type:",
                options=["All", "Image", "Video"],
                index=0,
                key="audit_type_filter"
            )
            
        # 3. Fetch logs
        logs = []
        try:
            params = {
                "limit": 100,
                "offset": 0
            }
            if search_query:
                params["search"] = search_query
            if risk_filter != "All":
                params["risk_level"] = risk_filter
            if type_filter != "All":
                params["type"] = type_filter
                
            res_logs = requests.get(f"{API_URL}/audit_logs", params=params, timeout=10)
            if res_logs.status_code == 200:
                logs = res_logs.json()
        except Exception as e:
            st.error(f"Could not load audit logs: {e}")
            
        if not logs:
            st.info("No audit logs found matching the filter criteria.")
        else:
            # Format and display logs table
            formatted_logs = []
            for entry in logs:
                risk = entry["risk_level"].upper()
                risk_badge = {"NONE": "🟢 NONE", "LOW": "🟡 LOW", "MEDIUM": "🟠 MEDIUM", "HIGH": "🔴 HIGH"}.get(risk, risk)
                
                preview_path = entry.get("preview_url")
                preview_url = urljoin(API_URL + "/", preview_path.lstrip("/")) if preview_path else None
                
                formatted_logs.append({
                    "Preview": preview_url,
                    "Timestamp": entry["timestamp"],
                    "Filename": entry["filename"],
                    "Run ID": entry["run_id"],
                    "Source Type": entry["type"].upper(),
                    "Fire Detected": "Yes" if entry["fire_detected"] else "No",
                    "Smoke Detected": "Yes" if entry["smoke_detected"] else "No",
                    "Risk Level": risk_badge,
                    "Confidence": f"{entry['confidence'] * 100:.1f}%",
                    "Latency (ms)": f"{entry['processing_time_ms']:.1f} ms"
                })
                
            df_logs = pd.DataFrame(formatted_logs)
            st.dataframe(
                df_logs,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Preview": st.column_config.ImageColumn(
                        "Preview",
                        help="Visual threat preview of the fire/smoke run",
                    )
                }
            )
            
            # Threat Preview Inspector Section
            st.markdown("---")
            st.markdown("### 🔍 Threat Preview Inspector")
            
            previewable_logs = [e for e in logs if e.get("preview_url")]
            if not previewable_logs:
                st.info("No run logs with threat preview images are available yet.")
            else:
                run_options = [e["run_id"] for e in previewable_logs]
                
                def make_option_label(rid: str) -> str:
                    e = next(item for item in previewable_logs if item["run_id"] == rid)
                    fire_status = "🔥" if e["fire_detected"] else ""
                    smoke_status = "💨" if e["smoke_detected"] else ""
                    threats = f" ({fire_status}{smoke_status})" if (fire_status or smoke_status) else " (No Threat)"
                    return f"{e['timestamp']} - {e['filename']}{threats} [{rid}]"
                
                selected_run_id = st.selectbox(
                    "Select a past Run to inspect:",
                    options=run_options,
                    format_func=make_option_label,
                    key="audit_inspector_run_select"
                )
                
                if selected_run_id:
                    selected_entry = next(e for e in previewable_logs if e["run_id"] == selected_run_id)
                    p_path = selected_entry["preview_url"]
                    full_p_url = urljoin(API_URL + "/", p_path.lstrip("/"))
                    
                    st.image(
                        full_p_url,
                        caption=f"Run Details: {selected_entry['filename']} (ID: {selected_run_id}) | Risk Level: {selected_entry['risk_level'].upper()} | Confidence: {selected_entry['confidence']*100:.1f}%",
                        use_container_width=True
                    )
            
            # 4. Simple Visualizations
            if stats.get("risk_distribution"):
                st.markdown("---")
                st.markdown("### 📊 Analytics Overview")
                chart_col1, chart_col2 = st.columns(2)
                
                with chart_col1:
                    st.caption("Distribution of Risk Levels")
                    risk_dist = stats["risk_distribution"]
                    # Map keys to nice labels
                    clean_dist = {k.upper(): v for k, v in risk_dist.items()}
                    df_dist = pd.DataFrame(list(clean_dist.items()), columns=["Risk Level", "Count"])
                    st.bar_chart(df_dist.set_index("Risk Level"))
                    
                with chart_col2:
                    st.caption("Runs by Type (Image vs Video)")
                    img_count = sum(1 for log in logs if log["type"] == "image")
                    vid_count = sum(1 for log in logs if log["type"] == "video")
                    df_types = pd.DataFrame({
                        "Type": ["Image", "Video"],
                        "Count": [img_count, vid_count]
                    })
                    st.bar_chart(df_types.set_index("Type"))
                    
        # 5. Clear Database
        st.markdown("---")
        with st.expander("⚠️ Danger Zone - Clear Historical Data"):
            st.write("Wiping the database is permanent and cannot be undone. All audit log history will be deleted.")
            confirm_clear = st.checkbox("I understand and want to permanently clear the audit logs database.")
            if st.button("Clear Historical Logs", type="primary", disabled=not confirm_clear):
                try:
                    res_clear = requests.delete(f"{API_URL}/audit_logs", timeout=10)
                    if res_clear.status_code == 200:
                        st.success("Historical logs cleared successfully!")
                        st.rerun()
                    else:
                        st.error(f"Failed to clear logs: {res_clear.text}")
                except Exception as e:
                    st.error(f"Error communicating with API: {e}")


if __name__ == "__main__":
    main()

