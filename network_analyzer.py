# ============================================================
# NETWORK TRAFFIC ANALYZER - COMPLETE IMPLEMENTATION
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import random
from datetime import datetime
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(page_title="Advanced Network Traffic Analyzer", layout="wide")
st.title("🌐 Advanced Network Traffic Analyzer System")
st.markdown("Complete Implementation of Traffic Monitoring and Anomaly Detection")

# ============================================================
# MODULE 1: DATA COLLECTION MODULE
# ============================================================

st.header("1️⃣ Data Collection Module")

def generate_network_traffic(records=500):
    traffic_data = []
    for _ in range(records):
        traffic_data.append([
            f"192.168.1.{random.randint(1, 254)}",
            f"10.0.0.{random.randint(1, 50)}",
            random.choice(["TCP", "UDP", "ICMP"]),
            random.randint(40, 2500),     # packets
            random.randint(10, 5000),     # bytes (KB)
            random.randint(1, 60),        # duration (seconds)
            datetime.now()
        ])
    
    return pd.DataFrame(traffic_data, columns=[
        "Source IP",
        "Destination IP",
        "Protocol",
        "Packets",
        "Bytes (KB)",
        "Duration",
        "Timestamp"
    ])

traffic_df = generate_network_traffic()

st.write("Raw Captured Traffic Data")
st.dataframe(traffic_df.head())

# ============================================================
# MODULE 2: DATA PREPROCESSING MODULE
# ============================================================

st.header("2️⃣ Data Preprocessing Module")

# Remove duplicates
traffic_df.drop_duplicates(inplace=True)

# Handle missing values
traffic_df.fillna(0, inplace=True)

# Encode categorical protocol data
protocol_mapping = {"TCP": 0, "UDP": 1, "ICMP": 2}
traffic_df["Protocol_Code"] = traffic_df["Protocol"].map(protocol_mapping)

# Feature Selection
features = traffic_df[["Packets", "Bytes (KB)", "Duration", "Protocol_Code"]]

# Normalize features
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

st.write("Preprocessed & Scaled Features")
st.dataframe(pd.DataFrame(scaled_features, columns=features.columns).head())

# ============================================================
# MODULE 3: STATISTICAL TRAFFIC ANALYSIS
# ============================================================

st.header("3️⃣ Statistical Traffic Analysis")

total_packets = traffic_df["Packets"].sum()
avg_packet_size = traffic_df["Bytes (KB)"].mean()
max_packets = traffic_df["Packets"].max()

col1, col2, col3 = st.columns(3)
col1.metric("Total Packets", total_packets)
col2.metric("Average Bytes (KB)", round(avg_packet_size, 2))
col3.metric("Maximum Packets in Flow", max_packets)

# ============================================================
# MODULE 4: MACHINE LEARNING ANOMALY DETECTION
# ============================================================

st.header("4️⃣ Machine Learning - Isolation Forest")

model = IsolationForest(contamination=0.05, random_state=42)
traffic_df["ML_Prediction"] = model.fit_predict(scaled_features)

traffic_df["ML_Prediction"] = traffic_df["ML_Prediction"].map({
    1: "Normal",
    -1: "Anomaly"
})

ml_anomalies = traffic_df[traffic_df["ML_Prediction"] == "Anomaly"]

# ============================================================
# MODULE 5: THRESHOLD-BASED DETECTION
# ============================================================

st.header("5️⃣ Threshold-Based Detection")

traffic_df["Threshold_Alert"] = np.where(
    traffic_df["Packets"] > 2000,
    "High Traffic",
    "Normal"
)

threshold_alerts = traffic_df[traffic_df["Threshold_Alert"] == "High Traffic"]

# ============================================================
# MODULE 6: ALERT GENERATION
# ============================================================

st.header("6️⃣ Alert Generation")

if len(ml_anomalies) > 0:
    st.warning(f"⚠ Machine Learning detected {len(ml_anomalies)} anomalies.")
    st.dataframe(ml_anomalies.head())
else:
    st.success("No ML-based anomalies detected.")

if len(threshold_alerts) > 0:
    st.warning(f"⚠ {len(threshold_alerts)} High Traffic Alerts detected.")
    st.dataframe(threshold_alerts.head())

# ============================================================
# MODULE 7: VISUALIZATION DASHBOARD
# ============================================================

st.header("7️⃣ Traffic Visualization Dashboard")

col1, col2 = st.columns(2)

# Protocol Distribution
with col1:
    st.subheader("Protocol Distribution")
    st.bar_chart(traffic_df["Protocol"].value_counts())

# Packet Volume Trend
with col2:
    st.subheader("Packet Volume Trend")
    st.line_chart(traffic_df["Packets"])

# Bytes Distribution
st.subheader("Traffic Volume (Bytes)")
st.area_chart(traffic_df["Bytes (KB)"])

# ============================================================
# MODULE 8: LOGGING & SUMMARY REPORT
# ============================================================

st.header("8️⃣ System Summary Report")

col1, col2, col3 = st.columns(3)
col1.metric("Total Records", len(traffic_df))
col2.metric("ML Anomalies", len(ml_anomalies))
col3.metric("Threshold Alerts", len(threshold_alerts))

st.success("✅ Network Traffic Monitoring & Analysis Completed Successfully")
