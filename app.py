#!/usr/bin/env python3
"""
Spam Filter AI - Web Interface

Flask web application providing a user-friendly interface
for the spam email classification system.
"""

import sys
import os
from pathlib import Path
from flask import Flask, render_template, request, jsonify, flash
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.utils.logger import setup_logger
from src.utils.config import Config
from src.models.classifier_factory import ClassifierFactory
from src.preprocessing.data_loader import DataLoader

app = Flask(__name__)
app.secret_key = 'spam-filter-secret-key-change-in-production'

# Global variables for model and config
classifier = None
config = None
logger = None

def initialize_app():
    """Initialize the Flask app with configuration and model."""
    global classifier, config, logger
    
    try:
        # Setup logging
        logger = setup_logger(__name__, logging.INFO)
        logger.info("Initializing Spam Filter Web App...")
        
        # Load configuration
        config = Config("config/config.yaml")
        logger.info("Configuration loaded successfully")
        
        # Try to load a trained model (prefer SVM, fallback to Naive Bayes)
        model_types = ['svm', 'naive_bayes', 'cnn', 'rnn']
        model_loaded = False
        
        for model_type in model_types:
            try:
                classifier = ClassifierFactory.create_classifier(model_type, config)
                model_path = f"models/{model_type}_model"
                if Path(f"{model_path}.pkl").exists():
                    classifier.load(model_path)
                    logger.info(f"Loaded {model_type} model successfully")
                    model_loaded = True
                    break
            except Exception as e:
                logger.debug(f"Could not load {model_type} model: {str(e)}")
                continue
        
        if not model_loaded:
            logger.warning("No trained model found. Creating sample data and training a model...")
            create_and_train_sample_model()
        
        logger.info("App initialization completed successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize app: {str(e)}")
        raise

def create_and_train_sample_model():
    """Create sample data and train a Naive Bayes model for immediate use."""
    global classifier
    
    try:
        logger.info("Creating sample data for training...")
        
        # Create data loader and generate sample data
        data_loader = DataLoader(config)
        sample_df = data_loader.load_sample_data(1000)  # Generate 1000 sample emails
        
        # Save sample data
        os.makedirs("data", exist_ok=True)
        sample_df.to_csv("data/sample_emails.csv", index=False)
        logger.info("Sample data saved to data/sample_emails.csv")
        
        # Split data for training
        X_train, X_test, y_train, y_test = data_loader.load_and_split("data/sample_emails.csv")
        
        # Create and train Naive Bayes classifier (fastest option)
        classifier = ClassifierFactory.create_classifier('naive_bayes', config)
        logger.info("Training Naive Bayes classifier on sample data...")
        classifier.train(X_train, y_train)
        
        # Evaluate model
        accuracy = classifier.evaluate(X_test, y_test)
        logger.info(f"Sample model accuracy: {accuracy:.4f}")
        
        # Save model
        os.makedirs("models", exist_ok=True)
        classifier.save("models/naive_bayes_model")
        logger.info("Sample model saved successfully")
        
    except Exception as e:
        logger.error(f"Failed to create sample model: {str(e)}")
        raise

@app.route('/')
def home():
    """Home page with spam classification form."""
    return render_template('index.html')

@app.route('/classify', methods=['POST'])
def classify_email():
    """API endpoint for email classification."""
    try:
        if not classifier:
            return jsonify({
                'error': 'Model not available. Please check server logs.',
                'success': False
            }), 500
        
        # Get email text from request
        data = request.get_json() if request.is_json else request.form
        email_text = data.get('email_text', '').strip()
        
        if not email_text:
            return jsonify({
                'error': 'Please provide email text to classify.',
                'success': False
            }), 400
        
        # Make prediction
        prediction = classifier.predict([email_text])
        probabilities = classifier.predict_proba([email_text])
        
        # Prepare results
        is_spam = bool(prediction[0])
        spam_probability = float(probabilities[0][1])  # Probability of spam
        ham_probability = float(probabilities[0][0])   # Probability of ham
        confidence = max(spam_probability, ham_probability)
        
        result = {
            'success': True,
            'is_spam': is_spam,
            'classification': 'SPAM' if is_spam else 'HAM (Legitimate)',
            'spam_probability': round(spam_probability * 100, 2),
            'ham_probability': round(ham_probability * 100, 2),
            'confidence': round(confidence * 100, 2),
            'model_type': classifier.__class__.__name__
        }
        
        logger.info(f"Classification result: {result['classification']} (confidence: {result['confidence']}%)")
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Classification error: {str(e)}")
        return jsonify({
            'error': f'Classification failed: {str(e)}',
            'success': False
        }), 500

@app.route('/health')
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': classifier is not None,
        'model_type': classifier.__class__.__name__ if classifier else None
    })

@app.route('/about')
def about():
    """About page with project information."""
    return render_template('about.html')

@app.errorhandler(404)
def not_found_error(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('500.html'), 500

if __name__ == '__main__':
    try:
        initialize_app()
        print("\n" + "="*60)
        print("🚀 SPAM FILTER AI WEB INTERFACE")
        print("="*60)
        print("🌐 Starting web server...")
        print("📧 Ready to classify emails as spam or ham!")
        print("🔗 Open your browser and go to: http://localhost:5000")
        print("="*60 + "\n")
        
        app.run(debug=True, host='0.0.0.0', port=5000)
        
    except Exception as e:
        print(f"❌ Failed to start web application: {str(e)}")
        sys.exit(1)
