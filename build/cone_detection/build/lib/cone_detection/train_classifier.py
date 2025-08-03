#!/usr/bin/env python3
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import os
import sys

class ConeClassifierTrainer:
    def __init__(self):
        self.scaler = StandardScaler()
        self.model = None
        
    def load_data(self, csv_path):
        """Load training data from CSV with proper data type handling"""
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Training data file not found: {csv_path}")
        
        # Load CSV with explicit data types
        try:
            df = pd.read_csv(csv_path, dtype=np.float64)
        except:
            # Fallback: load and convert manually
            df = pd.read_csv(csv_path)
            
            # Convert all columns except label to float
            for col in df.columns:
                if col != 'label':
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                else:
                    df[col] = pd.to_numeric(df[col], errors='coerce').astype(int)
            
            # Remove rows with NaN values
            df = df.dropna()
        
        print(f"Loaded {len(df)} training samples")
        
        if len(df) == 0:
            raise ValueError("No valid training samples found after cleaning")
        
        # Separate features and labels
        feature_cols = [col for col in df.columns if col not in ['x', 'y', 'label']]
        X = df[feature_cols].values.astype(np.float64)
        y = df['label'].values.astype(np.int64)
        
        print(f"Feature dimension: {X.shape[1]}")
        print(f"Class distribution: {np.bincount(y)}")
        
        # Validate data
        if np.any(np.isnan(X)) or np.any(np.isnan(y)):
            raise ValueError("NaN values found in training data")
        
        return X, y
    
    def train_random_forest(self, X_train, y_train):
        """Train Random Forest classifier"""
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight='balanced'
        )
        self.model.fit(X_train, y_train)
        return "Random Forest"
    
    def train_neural_network(self, X_train, y_train):
        """Train Neural Network classifier"""
        self.model = MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation='relu',
            solver='adam',
            alpha=0.001,
            batch_size=32,
            learning_rate='adaptive',
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1
        )
        self.model.fit(X_train, y_train)
        return "Neural Network"
    
    def train(self, csv_path, model_type='rf'):
        """Train the classifier"""
        # Load data with proper type handling
        X, y = self.load_data(csv_path)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        if model_type.lower() == 'nn':
            model_name = self.train_neural_network(X_train_scaled, y_train)
        else:
            model_name = self.train_random_forest(X_train_scaled, y_train)
        
        print(f"\nTraining {model_name} completed!")
        
        # Evaluate
        train_score = self.model.score(X_train_scaled, y_train)
        test_score = self.model.score(X_test_scaled, y_test)
        
        print(f"Training Accuracy: {train_score:.4f}")
        print(f"Test Accuracy: {test_score:.4f}")
        
        # Detailed evaluation
        y_pred = self.model.predict(X_test_scaled)
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, 
                                  target_names=['Yellow', 'Blue']))
        
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        return train_score, test_score
    
    def save_model(self, model_dir='models'):
        """Save trained model and scaler"""
        os.makedirs(model_dir, exist_ok=True)
        
        model_path = os.path.join(model_dir, 'cone_classifier.joblib')
        scaler_path = os.path.join(model_dir, 'cone_scaler.joblib')
        
        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)
        
        print(f"\nModel saved to: {model_path}")
        print(f"Scaler saved to: {scaler_path}")
        
        return model_path, scaler_path

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 train_classifier.py <training_data.csv> [model_type]")
        print("model_type: 'rf' for Random Forest (default), 'nn' for Neural Network")
        return
    
    csv_path = sys.argv[1]
    model_type = sys.argv[2] if len(sys.argv) > 2 else 'rf'
    
    trainer = ConeClassifierTrainer()
    
    try:
        # Train model
        train_acc, test_acc = trainer.train(csv_path, model_type)
        
        # Save model
        trainer.save_model()
        
        print(f"\nTraining completed successfully!")
        print(f"Final test accuracy: {test_acc:.4f}")
        
    except Exception as e:
        print(f"Error during training: {e}")
        return 1
    
    return 0

if __name__ == '__main__':
    exit(main())
