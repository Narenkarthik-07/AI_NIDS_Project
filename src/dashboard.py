#!/usr/bin/env python3
"""
AI-Powered NIDS - Streamlit Dashboard
Real-time network monitoring and threat detection dashboard
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import time
from datetime import datetime
import yaml
import logging

from src.packet_capture import PacketCapture
from src.ml_models import NIDSMLModels
from src.alerts import AlertSystem

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configure Streamlit page
st.set_page_config(
    page_title="AI-Powered NIDS Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for alerts
st.markdown("""
<style>
.metric-container {
    background-color: #f0f2f6;
    padding: 10px;
    border-radius: 10px;
    margin: 5px 0;
}
.alert-high {
    background-color: #ffebee;
    border-left: 5px solid #f44336;
    padding: 10px;
    margin: 5px 0;
}
.alert-medium {
    background-color: #fff3e0;
    border-left: 5px solid #ff9800;
    padding: 10px;
    margin: 5px 0;
}
.alert-low {
    background-color: #e8f5e8;
    border-left: 5px solid #4caf50;
    padding: 10px;
    margin: 5px 0;
}
</style>
""", unsafe_allow_html=True)

class NIDSDashboard:
    def __init__(self):
        self.load_config()
        self.init_components()

    def load_config(self):
        try:
            with open('config/config.yaml', 'r') as file:
                self.config = yaml.safe_load(file)
        except FileNotFoundError:
            st.error("Config file not found! Please add config/config.yaml")
            self.config = {}

    def init_components(self):
        if 'packet_capture' not in st.session_state:
            st.session_state.packet_capture = PacketCapture()
        if 'ml_models' not in st.session_state:
            st.session_state.ml_models = NIDSMLModels()
        if 'alert_system' not in st.session_state:
            st.session_state.alert_system = AlertSystem()
        if 'threats_detected' not in st.session_state:
            st.session_state.threats_detected = []

    def sidebar_controls(self):
        st.sidebar.title("🛡️ NIDS Control Panel")

        st.sidebar.header("📡 Packet Capture")
        interface = st.sidebar.selectbox("Network Interface", ["any", "eth0", "wlan0", "lo"], index=0)
        max_packets = st.sidebar.slider("Max Packets to Capture", 100, 10000, 1000, step=100)
        col1, col2 = st.sidebar.columns(2)
        with col1:
            if st.button("▶️ Start Capture"):
                st.session_state.packet_capture.start_capture(interface=interface, max_packets=max_packets)
                st.success(f"Started packet capture on interface: {interface}")
        with col2:
            if st.button("⏹️ Stop Capture"):
                st.session_state.packet_capture.stop_capture()
                st.success("Stopped packet capture")

        st.sidebar.header("🤖 ML Models")
        model_choice = st.sidebar.selectbox("Select Detection Model", ["XGBoost", "Random Forest", "SVM", "Neural Network"])
        st.session_state.current_model = model_choice
        if st.sidebar.button("🔄 Load Models"):
            st.session_state.ml_models.load_models()
            st.success("ML models loaded successfully!")

        st.sidebar.header("🚨 Alert Settings")
        enable_email = st.sidebar.checkbox("Email Alerts", value=True)
        enable_telegram = st.sidebar.checkbox("Telegram Alerts", value=True)
        alert_threshold = st.sidebar.slider("Alert Probability Threshold", 0.0, 1.0, 0.7, step=0.1)
        st.session_state.alert_settings = {
            'email': enable_email,
            'telegram': enable_telegram,
            'threshold': alert_threshold
        }

    def main_dashboard(self):
        st.title("🛡️ AI-Powered Network Intrusion Detection System")

        self.display_metrics()

        col1, col2 = st.columns(2)

        with col1:
            self.display_traffic_chart()
            self.display_threat_timeline()
        with col2:
            self.display_protocol_distribution()
            self.display_threat_severity()

        self.display_recent_packets()
        self.display_threat_alerts()

    def display_metrics(self):
        packet_stats = st.session_state.packet_capture.get_statistics()
        total_packets = packet_stats.get('total_packets', 0)
        threats_count = len(st.session_state.threats_detected)
        capture_status = "🟢 Active" if packet_stats.get('is_capturing', False) else "🔴 Inactive"
        model_status = "✅ Loaded" if st.session_state.ml_models.is_trained else "❌ Not Loaded"
        detection_rate = (threats_count / total_packets * 100) if total_packets > 0 else 0

        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("📊 Total Packets", total_packets)
        col2.metric("🚨 Threats Detected", threats_count)
        col3.metric("📡 Capture Status", capture_status)
        col4.metric("🤖 ML Models", model_status)
        col5.metric("📈 Detection Rate", f"{detection_rate:.2f}%")

    def display_traffic_chart(self):
        st.subheader("📈 Network Traffic Timeline")
        df = st.session_state.packet_capture.get_dataframe()
        if not df.empty:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df_grouped = df.groupby(df['timestamp'].dt.floor('10s')).size().reset_index(name='packet_count')
            fig = px.line(df_grouped, x='timestamp', y='packet_count', labels={'timestamp': 'Time', 'packet_count': 'Packets'})
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No packet data available. Start packet capture.")

    def display_protocol_distribution(self):
        st.subheader("🔍 Protocol Distribution")
        protocol_dist = st.session_state.packet_capture.get_statistics().get('protocol_distribution', {})
        if protocol_dist:
            fig = px.pie(values=list(protocol_dist.values()), names=list(protocol_dist.keys()), title="Protocol Distribution")
            fig.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No protocol data available. Start packet capture.")

    def display_threat_timeline(self):
        st.subheader("🚨 Threat Detection Timeline")
        if st.session_state.threats_detected:
            df = pd.DataFrame(st.session_state.threats_detected)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            hourly_counts = df.groupby(df['timestamp'].dt.floor('H')).size().reset_index(name='threat_count')
            fig = px.bar(hourly_counts, x='timestamp', y='threat_count', labels={'timestamp': 'Hour', 'threat_count': 'Threats Detected'})
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No threats detected yet.")

    def display_threat_severity(self):
        st.subheader("⚠️ Threat Severity Levels")
        if st.session_state.threats_detected:
            df = pd.DataFrame(st.session_state.threats_detected)
            severity_counts = df['severity'].value_counts()
            colors = {'High': '#f44336', 'Medium': '#ff9800', 'Low': '#4caf50'}
            fig = go.Figure(go.Bar(x=severity_counts.index, y=severity_counts.values,
                                   marker_color=[colors.get(x, '#666666') for x in severity_counts.index]))
            fig.update_layout(xaxis_title='Severity Level', yaxis_title='Count')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No threat severity data available.")

    def display_recent_packets(self):
        st.subheader("📦 Recent Network Packets")
        df = st.session_state.packet_capture.get_dataframe()
        if not df.empty:
            recent = df.tail(20).copy()
            recent['timestamp'] = recent['timestamp'].dt.strftime('%H:%M:%S')
            st.dataframe(recent[['timestamp','protocol','src_ip','dst_ip','src_port','dst_port','length']], height=300)
        else:
            st.info("No packets captured yet.")

    def display_threat_alerts(self):
        st.subheader("🚨 Recent Threat Alerts")
        if st.session_state.threats_detected:
            recent = st.session_state.threats_detected[-10:]
            for t in reversed(recent):
                severity = t.get('severity','Low')
                style = {
                    'High':'alert-high',
                    'Medium':'alert-medium',
                    'Low':'alert-low'
                }.get(severity, 'alert-low')
                st.markdown(f"""
                <div class="{style}">
                <strong>{severity} Severity Alert</strong><br>
                <small>{t.get('timestamp')}</small><br>
                {t.get('description')}<br>
                <em>Threat Probability: {t.get('probability',0):.2%}</em>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No threats detected yet.")

def main():
    dashboard = NIDSDashboard()
    dashboard.sidebar_controls()
    dashboard.main_dashboard()
    time.sleep(3)

if __name__ == "__main__":
    main()
