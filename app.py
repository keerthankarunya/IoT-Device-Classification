import os
import logging
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
import pandas as pd
import numpy as np
from werkzeug.utils import secure_filename
import joblib
from ml_models import MLModelManager
from data_processing import DataProcessor
import json

# Configure logging
logging.basicConfig(level=logging.DEBUG)

app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "dev_secret_key_change_in_production")

# Configuration
UPLOAD_FOLDER = 'uploads'
MODEL_FOLDER = 'model'
ALLOWED_EXTENSIONS = {'csv'}

# Create necessary directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MODEL_FOLDER'] = MODEL_FOLDER

# Initialize ML Model Manager and Data Processor
ml_manager = MLModelManager(MODEL_FOLDER)
data_processor = DataProcessor()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/eda')
def eda():
    try:
        # Load the dataset
        df = pd.read_csv('Dataset/iot_device_dataset.csv')
        
        # Get basic statistics
        stats = data_processor.get_basic_stats(df)
        
        # Get feature info
        feature_info = data_processor.get_feature_info(df)
        
        # Get correlation data for top features
        correlation_data = data_processor.get_correlation_data(df)
        
        return render_template('eda.html', 
                             stats=stats, 
                             feature_info=feature_info,
                             correlation_data=correlation_data)
    except Exception as e:
        logging.error(f"Error in EDA: {str(e)}")
        flash(f"Error loading EDA data: {str(e)}", 'error')
        return render_template('eda.html', stats=None, feature_info=None, correlation_data=None)

@app.route('/performance')
def performance():
    try:
        # Load the dataset
        df = pd.read_csv('Dataset/iot_device_dataset.csv')

        # Check if target column exists
        if 'device_category' not in df.columns:
            flash("Target column 'device_category' not found in dataset. Using sample classification for demo.", 'warning')
            # Create a sample target based on data patterns
            df['device_category'] = data_processor.create_sample_target(df)
        
        # Train or load models
        performance_results = ml_manager.train_or_load_models(df)
        
        return render_template('performance.html', results=performance_results)
    except Exception as e:
        logging.error(f"Error in performance: {str(e)}")
        flash(f"Error loading performance data: {str(e)}", 'error')
        return render_template('performance.html', results=None)

@app.route('/prediction')
def prediction():
    # Get feature names for the form
    try:
        df = pd.read_csv('Dataset/iot_device_dataset.csv')

        features = data_processor.get_feature_names(df)
        return render_template('prediction.html', features=features)
    except Exception as e:
        logging.error(f"Error loading prediction page: {str(e)}")
        flash(f"Error loading prediction page: {str(e)}", 'error')
        return render_template('prediction.html', features=[])

@app.route('/predict_single', methods=['POST'])
def predict_single():
    try:
       

        form_data = dict(request.form)

        # ✅ Extract algorithm first
        algorithm = form_data.pop('algorithm', 'greedytree')

        # ✅ Convert rest to float safely
        filtered_form_data = {
            k: float(v) for k, v in form_data.items()
            if k.lower() not in ['algorithm', 'algrithum']
        }

        # ✅ BUILD INPUT USING TRAINING FEATURES
        features_path = os.path.join(ml_manager.model_folder, "feature_names.pkl")
        MODEL_FEATURES = joblib.load(features_path)

        input_data = pd.DataFrame(0, columns=MODEL_FEATURES, index=[0])

        for col, val in filtered_form_data.items():
            if col in input_data.columns:
                input_data.at[0, col] = val

        input_data = input_data.astype(float)

        prediction, probability = ml_manager.predict_single(input_data, algorithm)

        result = {
            'prediction': prediction,
            'probability': probability,
            'algorithm': algorithm,
            'success': True
        }

        flash(f"Prediction successful using {algorithm}: {prediction}", 'success')
        return jsonify(result)
        
    except Exception as e:
        logging.error(f"Error in single prediction: {str(e)}")
        return jsonify({'success': False, 'error': str(e)})

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    try:
        if 'file' not in request.files:
            flash('No file selected', 'error')
            return redirect(url_for('prediction'))
        
        file = request.files['file']
        algorithm = request.form.get('batch_algorithm', 'greedytree')
        
        if file.filename == '':
            flash('No file selected', 'error')
            return redirect(url_for('prediction'))
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Load and process the file
            test_df = pd.read_csv(filepath)
            
            # Make batch predictions
            predictions = ml_manager.predict_batch(test_df, algorithm)
            
            # Save results
            results_df = test_df.copy()
            results_df['predicted_category'] = predictions
            
            results_file = os.path.join(app.config['UPLOAD_FOLDER'], f'{algorithm}_predictions_{filename}')
            results_df.to_csv(results_file, index=False)
            
            flash(f'Batch prediction completed using {algorithm}. Results saved.', 'success')
            
            # Return results summary
            prediction_summary = {
                'total_predictions': len(predictions),
                'unique_categories': list(set(predictions)),
                'algorithm_used': algorithm,
                'filename': f'predictions_{filename}'
            }
            
            return render_template('prediction.html', 
                                 features=data_processor.get_feature_names(test_df),
                                 batch_results=prediction_summary)
        else:
            flash('Invalid file type. Please upload a CSV file.', 'error')
            return redirect(url_for('prediction'))
            
    except Exception as e:
        logging.error(f"Error in batch prediction: {str(e)}")
        flash(f"Error in batch prediction: {str(e)}", 'error')
        return redirect(url_for('prediction'))

@app.route('/api/chart_data/<chart_type>')
def get_chart_data(chart_type):
    try:
        df = pd.read_csv('Dataset/iot_device_dataset.csv')
        
        if chart_type == 'feature_distribution':
            # Get distribution of top 10 numerical features
            numeric_cols = df.select_dtypes(include=[np.number]).columns[:10]
            data = {}
            for col in numeric_cols:
                data[col] = {
                    'mean': float(df[col].mean()),
                    'std': float(df[col].std()),
                    'min': float(df[col].min()),
                    'max': float(df[col].max())
                }
            return jsonify(data)
            
        elif chart_type == 'correlation_heatmap':
            # Get correlation matrix for top features
            numeric_cols = df.select_dtypes(include=[np.number]).columns[:15]
            corr_matrix = df[numeric_cols].corr()
            
            data = {
                'features': list(numeric_cols),
                'correlation_matrix': corr_matrix.values.tolist()
            }
            return jsonify(data)
            
    except Exception as e:
        logging.error(f"Error getting chart data: {str(e)}")
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
