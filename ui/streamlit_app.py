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

    uploaded = st.file_uploader(
        "Upload an image (jpg / jpeg / png)",
        type=["jpg", "jpeg", "png"],
    )
    if uploaded is None:
        st.info("Upload an image to run the detection pipeline.")
        return

    with st.spinner("Running pipeline…"):
        try:
            response = requests.post(
                f"{API_URL}/detect",
                files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                timeout=60,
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
    st.subheader("Pipeline stages")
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


if __name__ == "__main__":
    main()
