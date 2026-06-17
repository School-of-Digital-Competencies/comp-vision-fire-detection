"""Streamlit demo UI.

The UI is fully decoupled from the API — it only knows the API base URL
(env var ``API_URL``, default ``http://localhost:8000``). Run it with:

    streamlit run ui/streamlit_app.py
"""

from __future__ import annotations

import os
from urllib.parse import urljoin

import requests
import streamlit as st


API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")


def main() -> None:
    st.set_page_config(page_title="Fire/Smoke Detection", layout="wide")
    st.title("🔥 Fire / Smoke Detection")
    st.caption(f"API: `{API_URL}`")

    tab_img, tab_vid = st.tabs(["🖼️ Image Mode", "🎥 Video Mode"])

    with tab_img:
        uploaded_files = st.file_uploader(
            "Upload one or more images (jpg / jpeg / png)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="image_uploader",
        )
        if not uploaded_files:
            st.info("Upload one or more images to run the detection pipeline.")
        else:
            files_payload = [
                ("files", (f.name, f.getvalue(), f.type))
                for f in uploaded_files
            ]

            with st.spinner("Running batch pipeline…"):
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
            st.subheader("Batch Run Summary")
            summary_data = []
            for f, payload in zip(uploaded_files, results):
                decision = payload["decision"]
                risk = decision["risk_level"]
                risk_color = {"none": "🟢", "low": "🟡", "medium": "🟠", "high": "🔴"}.get(risk, "⚪")
                summary_data.append({
                    "Filename": f.name,
                    "Fire Detected": "Yes" if decision["fire_detected"] else "No",
                    "Smoke Detected": "Yes" if decision["smoke_detected"] else "No",
                    "Risk Level": f"{risk_color} {risk.upper()}",
                    "Confidence": f"{decision['confidence']:.4f}",
                })
            st.table(summary_data)

            st.markdown("---")
            st.subheader("Detailed Stage Visualization")

            # Create tabs for each processed file
            tab_names = [f.name for f in uploaded_files]
            tabs = st.tabs(tab_names)

            for tab, f, payload in zip(tabs, uploaded_files, results):
                with tab:
                    decision = payload["decision"]
                    artifacts = payload["artifacts"]
                    detections = payload["detections"]
                    timings = payload.get("timings_ms", {})

                    # ---- Decision panel
                    risk = decision["risk_level"]
                    risk_color = {"none": "🟢", "low": "🟡", "medium": "🟠", "high": "🔴"}.get(risk, "⚪")
                    cols = st.columns(4)
                    cols[0].metric("Fire detected", "Yes" if decision["fire_detected"] else "No")
                    cols[1].metric("Smoke detected", "Yes" if decision["smoke_detected"] else "No")
                    cols[2].metric("Risk level", f"{risk_color} {risk.upper()}")
                    cols[3].metric("Confidence", f"{decision['confidence']:.2f}")

                    # ---- Pipeline stages grid
                    st.markdown("### Pipeline stages")
                    stage_specs = [
                        ("Original", artifacts["original"]),
                        ("Enhanced", artifacts["enhanced"]),
                        ("Detections", artifacts["detection_visualization"]),
                        ("Fire mask", artifacts["fire_mask"]),
                        ("Smoke mask", artifacts["smoke_mask"]),
                        ("Cleaned fire", artifacts["cleaned_fire_mask"]),
                        ("Cleaned smoke", artifacts["cleaned_smoke_mask"]),
                    ]
                    grid = st.columns(4)
                    for i, (label, rel_url) in enumerate(stage_specs):
                        with grid[i % 4]:
                            st.caption(label)
                            st.image(urljoin(API_URL + "/", rel_url.lstrip("/")), use_container_width=True)

                    # ---- Detections + timings
                    left, right = st.columns(2)
                    with left:
                        st.subheader("Detections")
                        if detections:
                            st.dataframe(detections, use_container_width=True)
                        else:
                            st.write("No detections.")
                    with right:
                        st.subheader("Stage timings (ms)")
                        if timings:
                            st.json(timings)

                    with st.expander("Raw response"):
                        st.json(payload)

    with tab_vid:
        uploaded_video = st.file_uploader(
            "Upload a video file (mp4 / avi / mov / mkv)",
            type=["mp4", "avi", "mov", "mkv"],
            key="video_uploader",
        )
        if not uploaded_video:
            st.info("Upload a video file to run the detection pipeline.")
        else:
            with st.spinner("Processing video frame-by-frame…"):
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

            # ---- Decision panel
            risk = decision["risk_level"]
            risk_color = {"none": "🟢", "low": "🟡", "medium": "🟠", "high": "🔴"}.get(risk, "⚪")
            cols = st.columns(4)
            cols[0].metric("Fire detected", "Yes" if decision["fire_detected"] else "No")
            cols[1].metric("Smoke detected", "Yes" if decision["smoke_detected"] else "No")
            cols[2].metric("Risk level", f"{risk_color} {risk.upper()}")
            cols[3].metric("Confidence", f"{decision['confidence']:.2f}")

            st.markdown("---")
            st.subheader("Video Playback")

            left_col, right_col = st.columns(2)
            with left_col:
                st.markdown("#### Original Video")
                st.video(urljoin(API_URL + "/", artifacts["original_video"].lstrip("/")))
            with right_col:
                st.markdown("#### Annotated Detections")
                st.video(urljoin(API_URL + "/", artifacts["annotated_video"].lstrip("/")))

            st.markdown("---")
            st.subheader("Processing Stats")
            st.json(timings)

            with st.expander("Raw response"):
                st.json(payload)


if __name__ == "__main__":
    main()
