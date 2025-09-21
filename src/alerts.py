#!/usr/bin/env python3
"""
Alert system for email and Telegram notifications.
"""

import smtplib
import ssl
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import requests
import yaml
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

class AlertSystem:
    def __init__(self, config_path="config/config.yaml"):
        try:
            with open(config_path, 'r') as file:
                self.config = yaml.safe_load(file)
        except FileNotFoundError:
            logger.error("Config file not found")
            self.config = {}

    def send_email_alert(self, subject, body, threat_level="Medium"):
        try:
            email_config = self.config.get('alerts', {}).get('email', {})
            smtp_server = email_config.get('smtp_server', 'smtp.gmail.com')
            smtp_port = email_config.get('smtp_port', 587)
            sender_email = email_config.get('sender_email')
            sender_password = email_config.get('sender_password')
            recipient_emails = email_config.get('recipient_emails', [])
            if not sender_email or not sender_password or not recipient_emails:
                logger.warning("Email configuration incomplete")
                return False
            message = MIMEMultipart()
            message["From"] = sender_email
            message["To"] = ", ".join(recipient_emails)
            message["Subject"] = f"🚨 NIDS Alert - {threat_level} Severity: {subject}"
            html_body = f"""
            <html><body>
            <h2>🛡️ AI-Powered NIDS Security Alert</h2>
            <p><strong>Threat Level:</strong> <span style='color: {"red" if threat_level=="High" else "orange" if threat_level=="Medium" else "green"};'>{threat_level}</span></p>
            <p><strong>Timestamp:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p><strong>Details:</strong></p>
            <div style='background:#f0f0f0; padding:10px; border-left:4px solid #ccc;'>{body}</div>
            <hr>
            <p><em>This is an automated alert from your AI-Powered NIDS.</em></p>
            </body></html>"""
            message.attach(MIMEText(html_body, "html"))
            context = ssl.create_default_context()
            with smtplib.SMTP(smtp_server, smtp_port) as server:
                server.starttls(context=context)
                server.login(sender_email, sender_password)
                server.send_message(message)
            logger.info(f"Email alert sent to {len(recipient_emails)} recipients")
            return True
        except Exception as e:
            logger.error(f"Failed to send email alert: {e}")
            return False

    def send_telegram_alert(self, message, threat_level="Medium"):
        try:
            telegram_config = self.config.get('alerts', {}).get('telegram', {})
            bot_token = telegram_config.get('bot_token')
            chat_ids = telegram_config.get('chat_ids', [])
            if not bot_token or not chat_ids:
                logger.warning("Telegram configuration incomplete")
                return False
            emoji_map = {'High': '🔴', 'Medium': '🟡', 'Low': '🟢'}
            emoji = emoji_map.get(threat_level, '⚠️')
            formatted_message = (
                f"{emoji} *AI-Powered NIDS Alert*\n\n"
                f"*Threat Level:* {threat_level}\n"
                f"*Timestamp:* {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                f"*Details:*\n{message}\n\n"
                f"_Automated alert from your Network Intrusion Detection System_"
            )
            success_count = 0
            for chat_id in chat_ids:
                url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
                payload = {'chat_id': chat_id, 'text': formatted_message, 'parse_mode': 'Markdown'}
                response = requests.post(url, json=payload, timeout=10)
                if response.status_code == 200:
                    success_count += 1
                else:
                    logger.error(f"Telegram alert failed for {chat_id}: {response.text}")
            return success_count > 0
        except Exception as e:
            logger.error(f"Failed to send Telegram alert: {e}")
            return False

    def send_alert(self, threat_data, alert_methods=['email', 'telegram']):
        threat_level = self.get_threat_level(threat_data.get('probability', 0))
        alert_message = self.create_threat_alert(threat_data)
        subject = f"Network Intrusion Detected - {threat_data.get('type', 'Unknown Attack')}"
        results = {}
        if 'email' in alert_methods:
            results['email'] = self.send_email_alert(subject, alert_message, threat_level)
        if 'telegram' in alert_methods:
            results['telegram'] = self.send_telegram_alert(alert_message, threat_level)
        return results

    def create_threat_alert(self, threat_data):
        return (
            f"Network Intrusion Detected!\n\n"
            f"Attack Type: {threat_data.get('type', 'Unknown')}\n"
            f"Source IP: {threat_data.get('source_ip', 'Unknown')}\n"
            f"Destination IP: {threat_data.get('destination_ip', 'Unknown')}\n"
            f"Protocol: {threat_data.get('protocol', 'Unknown')}\n"
            f"Threat Probability: {threat_data.get('probability', 0):.2%}\n"
            f"Immediate action may be required to secure your network."
        )

    def get_threat_level(self, probability):
        thresholds = self.config.get('thresholds', {})
        if probability >= thresholds.get('high_severity', 0.9):
            return 'High'
        elif probability >= thresholds.get('medium_severity', 0.7):
            return 'Medium'
        else:
            return 'Low'
