#!/usr/bin/env python3
"""
Machine learning model implementations for NIDS.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import xgboost as xgb
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
import joblib
import yaml
import logging
from imblearn.over_sampling import SMOTE

logger = logging.getLogger(__name__)

class NIDSMLModels:
    def __init__(self, config_path="config/config.yaml"):
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.is_trained = False

    def load_nsl_kdd_dataset(self):
        logger.info("Loading NSL-KDD dataset...")
        columns = [
            'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
            'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
            'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
            'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
            'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
            'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
            'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
            'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
            'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
            'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label', 'difficulty'
        ]
        try:
            train_path = f"{self.config['data']['nsl_kdd_path']}KDDTrain+.txt"
            test_path = f"{self.config['data']['nsl_kdd_path']}KDDTest+.txt"
            train_df = pd.read_csv(train_path, names=columns, header=None)
            test_df = pd.read_csv(test_path, names=columns, header=None)
            df = pd.concat([train_df, test_df], ignore_index=True)
            df = df.drop('difficulty', axis=1)
            logger.info(f"Loaded {len(df)} samples from NSL-KDD dataset")
            return df
        except FileNotFoundError:
            logger.error("NSL-KDD dataset not found. Please download and place in data/NSL-KDD/")
            return None

    def preprocess_data(self, df, dataset_type="nsl-kdd"):
        logger.info(f"Preprocessing {dataset_type} dataset...")
        df = df.dropna()
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        if dataset_type == "nsl-kdd":
            df['binary_label'] = df['label'].apply(lambda x: 0 if x == 'normal' else 1)
            categorical_columns = ['protocol_type', 'service', 'flag']
        else:
            df['binary_label'] = df['Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)
            categorical_columns = []
        for col in categorical_columns:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
        if dataset_type == "nsl-kdd":
            X = df.drop(['label', 'binary_label'], axis=1)
        else:
            X = df.drop(['Label', 'binary_label'], axis=1)
        y = df['binary_label']
        self.feature_names = X.columns.tolist()
        logger.info(f"Features: {len(X.columns)}, Samples: {len(X)}")
        return X, y

    def train_models(self, X, y, use_smote=True):
        logger.info("Training ML models...")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        if use_smote:
            logger.info("Applying SMOTE for balanced training...")
            smote = SMOTE(random_state=42)
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
        else:
            X_train_balanced, y_train_balanced = X_train, y_train
        X_train_scaled = self.scaler.fit_transform(X_train_balanced)
        X_test_scaled = self.scaler.transform(X_test)
        models_config = {
            'Random Forest': RandomForestClassifier(
                n_estimators=self.config['ml_models']['random_forest']['n_estimators'],
                max_depth=self.config['ml_models']['random_forest']['max_depth'],
                random_state=self.config['ml_models']['random_forest']['random_state'],
                n_jobs=-1
            ),
            'XGBoost': xgb.XGBClassifier(
                n_estimators=self.config['ml_models']['xgboost']['n_estimators'],
                max_depth=self.config['ml_models']['xgboost']['max_depth'],
                learning_rate=self.config['ml_models']['xgboost']['learning_rate'],
                random_state=self.config['ml_models']['xgboost']['random_state'],
                eval_metric='logloss'
            )
        }
        results = {}
        for name, model in models_config.items():
            logger.info(f"Training {name}...")
            try:
                if name in ['Random Forest', 'XGBoost']:
                    model.fit(X_train_balanced, y_train_balanced)
                    y_pred = model.predict(X_test)
                else:
                    model.fit(X_train_scaled, y_train_balanced)
                    y_pred = model.predict(X_test_scaled)
                accuracy = accuracy_score(y_test, y_pred)
                self.models[name] = model
                results[name] = {
                    'accuracy': accuracy,
                    'classification_report': classification_report(y_test, y_pred, output_dict=True)
                }
                logger.info(f"{name} - Accuracy: {accuracy:.4f}")
            except Exception as e:
                logger.error(f"Error training {name}: {e}")
        self.is_trained = True
        return results, X_test, y_test

    def predict_threat(self, features, model_name="XGBoost"):
        if not self.is_trained or model_name not in self.models:
            logger.error(f"Model {model_name} not trained or not found")
            return None
        model = self.models[model_name]
        if isinstance(features, pd.DataFrame):
            features_array = features.values
        else:
            features_array = np.array(features).reshape(1, -1)
        if model_name in ['SVM', 'Neural Network']:
            features_array = self.scaler.transform(features_array)
        prediction = model.predict(features_array)[0]
        probability = model.predict_proba(features_array)[0]
        return {
            'prediction': int(prediction),
            'threat_probability': float(probability[1]),
            'normal_probability': float(probability[0])
        }

    def save_models(self):
        if self.is_trained:
            for name, model in self.models.items():
                filename = f"{self.config['data']['model_save_path']}{name.replace(' ', '_').lower()}_model.joblib"
                joblib.dump(model, filename)
            joblib.dump(self.scaler, f"{self.config['data']['model_save_path']}scaler.joblib")
            joblib.dump(self.feature_names, f"{self.config['data']['model_save_path']}feature_names.joblib")

    def load_models(self):
        model_names = ['random_forest', 'xgboost', 'svm', 'neural_network']
        for name in model_names:
            filename = f"{self.config['data']['model_save_path']}{name}_model.joblib"
            try:
                model = joblib.load(filename)
                self.models[name.replace('_', ' ').title()] = model
            except FileNotFoundError:
                logger.warning(f"Model file {filename} not found")
        self.scaler = joblib.load(f"{self.config['data']['model_save_path']}scaler.joblib")
        self.feature_names = joblib.load(f"{self.config['data']['model_save_path']}feature_names.joblib")
        if self.models:
            self.is_trained = True
