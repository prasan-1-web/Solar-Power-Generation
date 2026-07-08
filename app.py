import streamlit as st
import numpy as np
import joblib
import pandas as pd
from io import BytesIO


# --------------------------------------------------
# Page config 
# --------------------------------------------------
st.set_page_config(
    page_title="Solar Power Generation Prediction",
    layout="wide"
)

st.markdown("""
<style>
.predicted-power {
    margin-top: 8px;
    margin-bottom: 14px;
    padding: 14px 18px;
    border-radius: 12px;
    background: linear-gradient(
        135deg,
        rgba(255,255,255,0.08),
        rgba(255,255,255,0.03)
    );
    border: 1px solid rgba(255,255,255,0.15);
    font-size: 28px;
    font-weight: 700;
    color: #ffffff;
}
.predicted-power span {
    font-size: 16px;
    font-weight: 500;
    opacity: 0.8;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Load model & scaler
# --------------------------------------------------
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# --------------------------------------------------
# Title
# --------------------------------------------------
st.title("☀️ Solar Power Generation Prediction")
st.write("Predict solar energy output based on environmental inputs via data.")

st.markdown("---")

# --------------------------------------------------
# Layout columns
# --------------------------------------------------
left_col, right_col = st.columns(2, gap="large")

# ==================================================
# LEFT SIDE – INPUTS
# ==================================================
with left_col:
    st.subheader("Input Environmental Conditions")

    distance = st.slider(
        "Distance to Solar Noon",
        min_value=0.0,
        max_value=1.5,
        value=0.5,
        step=0.01
    )

    temperature = st.selectbox(
        "Temperature (°C)",
        options=list(range(0, 51)),
        index=25
    )

    c1, c2 = st.columns(2)
    with c1:
        wind_direction = st.selectbox(
            "Wind Direction (degrees)",
            options=list(range(0, 361))
        )
    with c2:
        wind_speed = st.selectbox(
            "Wind Speed (m/s)",
            options=[round(x, 1) for x in np.arange(0, 20.1, 0.5)],
            index=10
        )

    sky_cover = st.radio(
        "Sky Cover",
        ["Clear", "Partly Cloudy", "Cloudy"],
        horizontal=True
    )

    c3, c4 = st.columns(2)
    with c3:
        visibility = st.selectbox(
            "Visibility (km)",
            options=[round(x, 1) for x in np.arange(0, 20.1, 0.5)],
            index=20
        )
    with c4:
        humidity = st.selectbox(
            "Humidity (%)",
            options=list(range(0, 101)),
            index=50
        )

    c5, c6 = st.columns(2)
    with c5:
        avg_wind_speed = st.selectbox(
            "Average Wind Speed (period)",
            options=[round(x, 1) for x in np.arange(0, 50.1, 0.5)],
            index=60
        )
    with c6:
        avg_pressure = st.selectbox(
            "Average Pressure (period)",
            options=list(range(950, 1051)),
            index=60
        )

    predict_btn = st.button("Predict Power Generated")

# ==================================================
# RIGHT SIDE – OUTPUT
# ==================================================
with right_col:
    st.subheader("Predicted Solar Power Generation")

    if predict_btn:
        sky_map = {"Clear": 0, "Partly Cloudy": 2, "Cloudy": 4}

        input_data = np.array([[
            distance,
            temperature,
            wind_direction,
            wind_speed,
            sky_map[sky_cover],
            visibility,
            humidity,
            avg_wind_speed,
            avg_pressure
        ]])

        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]

        st.markdown(
            f"""
            <div class="predicted-power">
                Predicted Power: {prediction:,.4f} <span>Joules</span>
            </div>
            """,
            unsafe_allow_html=True
        )

        c7, c8 = st.columns(2)
        with c7:
            st.info("**Model Used**\n\nRandom Forest")
        with c8:
            st.info("**Accuracy**\n\nR² Score: 0.91")

        st.markdown("### 📊 Prediction Details")
        st.write(f"- Distance to Solar Noon: {distance}")
        st.write(f"- Temperature: {temperature} °C")
        st.write(f"- Wind Speed: {wind_speed} m/s")
        st.write(f"- Sky Cover: {sky_cover}")
        st.write(f"- Humidity: {humidity} %")

        # ================= Visualization =================
        st.markdown("### 📊 Visualization Insights")

        input_df = pd.DataFrame({
            "Value": [
                distance,
                temperature,
                wind_speed,
                visibility,
                humidity
            ]
        }, index=[
            "Solar Noon Distance",
            "Temperature (°C)",
            "Wind Speed (m/s)",
            "Visibility (km)",
            "Humidity (%)"
        ])

        st.bar_chart(input_df, height=220)
        # =================================================

        # Download report
        report_df = pd.DataFrame({
            "Parameter": [
                "Distance to Solar Noon",
                "Temperature (°C)",
                "Wind Direction (degrees)",
                "Wind Speed (m/s)",
                "Sky Cover",
                "Visibility (km)",
                "Humidity (%)",
                "Average Wind Speed",
                "Average Pressure",
                "Predicted Power (Joules)"
            ],
            "Value": [
                distance,
                temperature,
                wind_direction,
                wind_speed,
                sky_cover,
                visibility,
                humidity,
                avg_wind_speed,
                avg_pressure,
                round(prediction, 2)
            ]
        })

        buffer = BytesIO()
        report_df.to_csv(buffer, index=False)
        buffer.seek(0)

        st.download_button(
            label="Download Prediction Report",
            data=buffer,
            file_name="solar_power_prediction_report.csv",
            mime="text/csv"
        )
