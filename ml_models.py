import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import logging
from imblearn.over_sampling import ADASYN


try:
    from imodels import GreedyTreeClassifier
    IMODELS_AVAILABLE = True
except ImportError:
    IMODELS_AVAILABLE = False
    logging.warning("imodels not available. GreedyTreeClassifier will not be available.")

class MLModelManager:
    def __init__(self, model_folder):
        self.model_folder = model_folder
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = []
        
        # Initialize algorithms
        self.algorithms = {
            'gaussiannb': GaussianNB(),
            'multinomialnb': MultinomialNB(),
            'decisiontree': DecisionTreeClassifier(max_depth=1, min_samples_split=50, random_state=42),
        }
        
        if IMODELS_AVAILABLE:
            self.algorithms['greedytree'] = GreedyTreeClassifier(
            max_depth=12,                  # Deeper tree
            min_samples_split=8,           # Slightly stricter split rule
            min_samples_leaf=4,            # Ensure meaningful leaf nodes
            max_features=0.75,             # Slightly more randomness
            criterion='entropy',           # Try entropy for information gain
            class_weight='balanced'        # Compensate class imbalance
            )
    
    def prepare_data(self, df):
        """Prepare data for training"""
        # Remove non-numeric columns except target
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        target_col = 'device_category'

        
        # Prepare features and target
        if target_col in numeric_cols:
            numeric_cols.remove(target_col)
        
        X = df[numeric_cols].fillna(0)  # Fill NaN with 0
        y = df[target_col]
        
        # Store feature names
        self.feature_names = list(X.columns)
        
        # Encode target if it's not numeric
        if y.dtype == 'object':
            y = self.label_encoder.fit_transform(y)
        
        adasyn = ADASYN(random_state=42)
        X, y = adasyn.fit_resample(X, y)
    
        return X, y
    
    
    def train_or_load_models(self, df):
        """Train models or load if they exist"""
        X, y = self.prepare_data(df)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        results = {}
        
        for name, algorithm in self.algorithms.items():
            model_path = os.path.join(self.model_folder, f'{name}_model.pkl')
            
            if os.path.exists(model_path):
                # Load existing model
                logging.info(f"Loading existing model: {name}")
                try:
                    self.models[name] = joblib.load(model_path)
                    
                    # Evaluate loaded model
                    if name == 'multinomialnb':
                        # MultinomialNB requires non-negative features
                        X_test_eval = np.abs(X_test_scaled)
                        y_pred = self.models[name].predict(X_test_eval)
                    else:
                        y_pred = self.models[name].predict(X_test_scaled)
                    
                    results[name] = self._calculate_metrics(y_test, y_pred, name)
                    results[name]['status'] = 'loaded'
                    
                except Exception as e:
                    logging.error(f"Error loading model {name}: {str(e)}")
                    # Train new model if loading fails
                    results[name] = self._train_single_model(name, algorithm, X_train_scaled, X_test_scaled, y_train, y_test)
                    results[name]['status'] = 'retrained'
            else:
                # Train new model
                logging.info(f"Training new model: {name}")
                results[name] = self._train_single_model(name, algorithm, X_train_scaled, X_test_scaled, y_train, y_test)
                results[name]['status'] = 'trained'
        
        # Save scaler and label encoder
        joblib.dump(self.scaler, os.path.join(self.model_folder, 'scaler.pkl'))
        if hasattr(self.label_encoder, 'classes_'):
            joblib.dump(self.label_encoder, os.path.join(self.model_folder, 'label_encoder.pkl'))
        features_path = os.path.join(self.model_folder, "feature_names.pkl")
        joblib.dump(self.feature_names, features_path)
        return results
    
    def _train_single_model(self, name, algorithm, X_train, X_test, y_train, y_test):
        """Train a single model"""
        try:
            if name == 'multinomialnb':
                # MultinomialNB requires non-negative features
                X_train_pos = np.abs(X_train)
                X_test_pos = np.abs(X_test)
                algorithm.fit(X_train_pos, y_train)
                y_pred = algorithm.predict(X_test_pos)
            else:
                algorithm.fit(X_train, y_train)
                y_pred = algorithm.predict(X_test)
            
            # Save model
            self.models[name] = algorithm
            model_path = os.path.join(self.model_folder, f'{name}_model.pkl')
            joblib.dump(algorithm, model_path)
            
            return self._calculate_metrics(y_test, y_pred, name)
            
        except Exception as e:
            logging.error(f"Error training model {name}: {str(e)}")
            return {
                'accuracy': 0,
                'precision': 0,
                'recall': 0,
                'f1': 0,
                'error': str(e)
            }
    
    def _calculate_metrics(self, y_true, y_pred, model_name):
        """Calculate performance metrics"""
        try:
            accuracy = accuracy_score(y_true, y_pred)
            precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
            
            return {
                'accuracy': round(accuracy, 4),
                'precision': round(precision, 4),
                'recall': round(recall, 4),
                'f1': round(f1, 4),
                'model_name': model_name
            }
        except Exception as e:
            logging.error(f"Error calculating metrics for {model_name}: {str(e)}")
            return {
                'accuracy': 0,
                'precision': 0,
                'recall': 0,
                'f1': 0,
                'error': str(e)
            }
    
    def predict_single(self, input_data, algorithm='gaussiannb'):
        try:
            # ✅ LOAD FEATURE NAMES
            features_path = os.path.join(self.model_folder, "feature_names.pkl")
            if not self.feature_names and os.path.exists(features_path):
                self.feature_names = joblib.load(features_path)

            if not self.feature_names:
                raise ValueError("Feature names not found. Train model first.")

            # ✅ LOAD SCALER
            if not hasattr(self.scaler, 'mean_'):
                scaler_path = os.path.join(self.model_folder, 'scaler.pkl')
                if os.path.exists(scaler_path):
                    self.scaler = joblib.load(scaler_path)

            # ✅ LOAD MODEL
            if algorithm not in self.models:
                model_path = os.path.join(self.model_folder, f'{algorithm}_model.pkl')
                if os.path.exists(model_path):
                    self.models[algorithm] = joblib.load(model_path)
                else:
                    raise ValueError(f"Model {algorithm} not found")

            # ✅ FORCE FEATURE ORDER + ZERO FILL
            input_data = input_data.reindex(columns=self.feature_names, fill_value=0)

            # ✅ FORCE FLOAT64 (CRITICAL)
            input_data = input_data.astype(np.float64)
            input_scaled = self.scaler.transform(input_data)

            if algorithm == 'multinomialnb':
                input_scaled = np.abs(input_scaled)

            input_ready = input_scaled.astype(np.float64)

            # ✅ PREDICT
            prediction = self.models[algorithm].predict(input_ready.astype(float))[0]
            prediction  = prediction.astype(int)

            # ✅ PROBABILITY
            try:
                probabilities = self.models[algorithm].predict_proba(input_ready)[0]
                max_prob = max(probabilities)
            except:
                max_prob = 1.0

            # ✅ LABEL DECODE
            label_encoder_path = os.path.join(self.model_folder, 'label_encoder.pkl')
            if os.path.exists(label_encoder_path):
                label_encoder = joblib.load(label_encoder_path)
                if hasattr(label_encoder, 'classes_'):
                    prediction = label_encoder.inverse_transform([prediction])[0]

            return str(prediction), round(float(max_prob), 4)

        except Exception as e:
            logging.error(f"Error in single prediction: {str(e)}")
            raise e    
    def predict_batch(self, test_df, algorithm='gaussiannb'):
        """Make batch predictions"""
        try:
            # Prepare data (same features as training)
            numeric_cols = test_df.select_dtypes(include=[np.number]).columns.tolist()
            
            # Ensure same features as training
            if self.feature_names:
                # Use only features that were used in training
                available_features = [f for f in self.feature_names if f in numeric_cols]
                test_features = test_df[available_features].fillna(0)
            else:
                test_features = test_df[numeric_cols].fillna(0)
            
            # Load scaler if not already loaded
            if not hasattr(self.scaler, 'mean_'):
                scaler_path = os.path.join(self.model_folder, 'scaler.pkl')
                if os.path.exists(scaler_path):
                    self.scaler = joblib.load(scaler_path)
            
            # Load model if not in memory
            if algorithm not in self.models:
                model_path = os.path.join(self.model_folder, f'{algorithm}_model.pkl')
                if os.path.exists(model_path):
                    self.models[algorithm] = joblib.load(model_path)
                else:
                    raise ValueError(f"Model {algorithm} not found")
            
            # Scale features
            test_scaled = self.scaler.transform(test_features)
            
            if algorithm == 'multinomialnb':
                test_scaled = np.abs(test_scaled)
            
            # Make predictions
            predictions = self.models[algorithm].predict(test_scaled.astype(float))
            predictions  = predictions.astype(int)

            # Decode predictions if label encoder was used
            label_encoder_path = os.path.join(self.model_folder, 'label_encoder.pkl')
            if os.path.exists(label_encoder_path):
                label_encoder = joblib.load(label_encoder_path)
                if hasattr(label_encoder, 'classes_'):
                    predictions = label_encoder.inverse_transform(predictions)
            
            return [str(pred) for pred in predictions]
            
        except Exception as e:
            logging.error(f"Error in batch prediction: {str(e)}")
            raise e
