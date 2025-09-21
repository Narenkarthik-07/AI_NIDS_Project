import argparse
import sys
import os
import yaml
from src.packet_capture import PacketCapture
from src.ml_models import NIDSMLModels
from src.alerts import AlertSystem

class AIPoweredNIDS:
    def __init__(self, config_path="config/config.yaml"):
        with open(config_path) as file:
            self.config = yaml.safe_load(file)
        self.packet_capture = PacketCapture(config_path)
        self.ml_models = NIDSMLModels(config_path)
        self.alert_system = AlertSystem(config_path)

    def setup(self):
        os.makedirs(self.config['data']['nsl_kdd_path'], exist_ok=True)
        os.makedirs(self.config['data']['cicids2017_path'], exist_ok=True)
        os.makedirs(self.config['data']['model_save_path'], exist_ok=True)
        print("Directories set up.")

    def train(self, dataset):
        if dataset == "nsl-kdd":
            df = self.ml_models.load_nsl_kdd_dataset()
        else:
            df = self.ml_models.load_cicids2017_dataset()
        X, y = self.ml_models.preprocess_data(df, dataset)
        results, _, _ = self.ml_models.train_models(X, y)
        self.ml_models.save_models()
        for name, res in results.items():
            print(f"{name} accuracy: {res['accuracy']:.4f}")

    def monitor(self, interface, max_packets):
        # Start packet capture and real-time detection (simplified)
        self.ml_models.load_models()
        self.packet_capture.start_capture(interface=interface, max_packets=max_packets)
        print("Monitoring started... (Press Ctrl+C to stop)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['setup', 'train', 'monitor'], required=True)
    parser.add_argument('--dataset', choices=['nsl-kdd', 'cicids2017'], default='nsl-kdd')
    parser.add_argument('--interface', default='any')
    parser.add_argument('--max_packets', type=int, default=10000)
    args = parser.parse_args()

    nids = AIPoweredNIDS()

    if args.mode == 'setup':
        nids.setup()
    elif args.mode == 'train':
        nids.train(args.dataset)
    elif args.mode == 'monitor':
        nids.monitor(args.interface, args.max_packets)
