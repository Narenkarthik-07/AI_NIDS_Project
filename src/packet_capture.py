#!/usr/bin/env python3
"""
Packet capture module using Scapy for real-time network traffic capturing.
"""

import scapy.all as scapy
import pandas as pd
import threading
import time
from datetime import datetime
from collections import defaultdict
import yaml
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class PacketCapture:
    def __init__(self, config_path="config/config.yaml"):
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)

        self.packets = []
        self.packet_count = 0
        self.is_capturing = False
        self.capture_thread = None
        self.packet_stats = defaultdict(int)

    def packet_handler(self, packet):
        try:
            packet_info = {
                'timestamp': datetime.now(),
                'length': len(packet),
                'protocol': self.get_protocol(packet),
                'src_ip': self.get_src_ip(packet),
                'dst_ip': self.get_dst_ip(packet),
                'src_port': self.get_src_port(packet),
                'dst_port': self.get_dst_port(packet),
                'flags': self.get_flags(packet)
            }
            self.packets.append(packet_info)
            self.packet_count += 1
            self.packet_stats[packet_info['protocol']] += 1
            if self.packet_count % 100 == 0:
                logger.info(f"Captured {self.packet_count} packets")
        except Exception as e:
            logger.error(f"Error processing packet: {e}")

    def get_protocol(self, packet):
        if packet.haslayer(scapy.TCP):
            return 'TCP'
        elif packet.haslayer(scapy.UDP):
            return 'UDP'
        elif packet.haslayer(scapy.ICMP):
            return 'ICMP'
        elif packet.haslayer(scapy.ARP):
            return 'ARP'
        else:
            return 'OTHER'

    def get_src_ip(self, packet):
        if packet.haslayer(scapy.IP):
            return packet[scapy.IP].src
        return None

    def get_dst_ip(self, packet):
        if packet.haslayer(scapy.IP):
            return packet[scapy.IP].dst
        return None

    def get_src_port(self, packet):
        if packet.haslayer(scapy.TCP):
            return packet[scapy.TCP].sport
        elif packet.haslayer(scapy.UDP):
            return packet[scapy.UDP].sport
        return None

    def get_dst_port(self, packet):
        if packet.haslayer(scapy.TCP):
            return packet[scapy.TCP].dport
        elif packet.haslayer(scapy.UDP):
            return packet[scapy.UDP].dport
        return None

    def get_flags(self, packet):
        if packet.haslayer(scapy.TCP):
            return str(packet[scapy.TCP].flags)
        return None

    def start_capture(self, interface="any", filter_str="", max_packets=1000):
        if self.is_capturing:
            logger.warning("Capture already running!")
            return
        self.is_capturing = True
        logger.info(f"Starting packet capture on interface: {interface}")

        def capture_worker():
            try:
                scapy.sniff(
                    iface=interface if interface != "any" else None,
                    prn=self.packet_handler,
                    filter=filter_str,
                    count=max_packets,
                    store=False
                )
            except Exception as e:
                logger.error(f"Capture error: {e}")
            finally:
                self.is_capturing = False

        self.capture_thread = threading.Thread(target=capture_worker)
        self.capture_thread.daemon = True
        self.capture_thread.start()

    def stop_capture(self):
        if self.is_capturing:
            logger.info("Stopping packet capture...")
            self.is_capturing = False
            if self.capture_thread:
                self.capture_thread.join(timeout=5)

    def get_dataframe(self):
        if not self.packets:
            return pd.DataFrame()
        return pd.DataFrame(self.packets)

    def get_statistics(self):
        return {
            'total_packets': self.packet_count,
            'protocol_distribution': dict(self.packet_stats),
            'is_capturing': self.is_capturing
        }
