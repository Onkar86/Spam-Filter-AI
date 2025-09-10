# WARP.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

## Project Overview

This is a comprehensive spam email classification system using various AI and machine learning techniques including NLP, traditional classifiers, SVM, and deep learning models (CNNs, RNNs, Transformers). The project implements a modular architecture with pluggable ML models and serves as both a practical spam filtering solution and a learning platform for different AI techniques.

## Common Commands

### Environment Setup
```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements.txt

# Download NLP models (required for text preprocessing)
python -m spacy download en_core_web_sm
```

### Training Models
```bash
# Train a Naive Bayes classifier (fastest, baseline)
python main.py --mode train --model naive_bayes --data-path data/raw/emails.csv

# Train an SVM classifier (good performance)
python main.py --mode train --model svm --data-path data/raw/emails.csv

# Train deep learning models (requires more data and time)
python main.py --mode train --model cnn --data-path data/raw/emails.csv
python main.py --mode train --model rnn --data-path data/raw/emails.csv
```

### Making Predictions
```bash
# Classify a single email
python main.py --mode predict --model naive_bayes --email-text "Your email content here"

# Evaluate a trained model
python main.py --mode evaluate --model svm --data-path data/raw/test_emails.csv
```

### Running Tests
```bash
# Install pytest (if not already installed)
pip install pytest pytest-cov

# Run test suite
pytest tests/

# Run with coverage
pytest --cov=src tests/
```

### Web Interface
```bash
# Start the web application (will auto-train if no model exists)
python app.py

# Then open your browser to: http://localhost:5000
```

### Development
```bash
# Enable verbose logging for debugging
python main.py --mode train --model naive_bayes --data-path data/sample.csv --verbose

# Use custom configuration
python main.py --mode train --model svm --data-path data/emails.csv --config config/custom_config.yaml

# Generate sample data for quick testing
python -c "from src.preprocessing.data_loader import DataLoader; from src.utils.config import Config; dl = DataLoader(Config('config/config.yaml')); df = dl.load_sample_data(100); df.to_csv('data/sample_test.csv', index=False); print('Sample data created in data/sample_test.csv')"
```

## Architecture Overview

### Core Design Pattern
The project follows a **Factory Pattern** with **Strategy Pattern** for classifier implementations:

- **BaseClassifier**: Abstract interface defining the contract for all spam classifiers
- **ClassifierFactory**: Factory for creating classifier instances based on string identifiers
- **Concrete Classifiers**: NaiveBayesClassifier, SVMClassifier, CNNClassifier, RNNClassifier

### Key Components Architecture

#### Data Flow Pipeline
1. **DataLoader** (`src/preprocessing/data_loader.py`)
   - Loads CSV datasets with `text` and `label` columns
   - Handles data validation and cleaning
   - Provides train/test splitting with stratification
   - Can generate sample data for testing

2. **TextPreprocessor** (`src/preprocessing/text_preprocessor.py`)
   - Parses raw email content (handles both structured emails and plain text)
   - Comprehensive text cleaning (HTML removal, URL/email normalization)
   - NLTK-based tokenization, stopword removal, lemmatization
   - Extracts spam-specific features (exclamation counts, caps ratio, spam keywords)

3. **Model Layer** (`src/models/`)
   - All models inherit from `BaseClassifier` with consistent interface
   - Built-in model serialization/deserialization using joblib
   - Automatic feature transformation through vectorizers
   - Support for both probability predictions and binary classification

4. **Configuration System** (`src/utils/config.py`)
   - YAML-based configuration with dot notation access
   - Hierarchical config sections for different components
   - Runtime config updates and file persistence

#### Extensibility Points
- **Adding New Models**: Create new classifier in `src/models/`, inherit from `BaseClassifier`, register in `ClassifierFactory`
- **Custom Preprocessing**: Extend `TextPreprocessor` or create custom preprocessors
- **Feature Engineering**: Add new features in `TextPreprocessor.extract_features()`

### Data Format Requirements
The system expects CSV files with columns:
- `text`: Email content (can include subject + body)
- `label`: Binary classification (0 for ham, 1 for spam)

### Model Persistence
- Models are automatically saved to `models/{model_name}_model.pkl`
- Each saved model includes: trained model, fitted vectorizer, configuration, model type
- Models can be loaded and used for prediction without retraining

### Configuration Hierarchy
The config system (`config/config.yaml`) provides centralized control over:
- **Preprocessing parameters**: TF-IDF settings, n-gram ranges, text cleaning options
- **Model hyperparameters**: Per-model specific configurations
- **Training settings**: Train/test splits, random seeds, validation parameters
- **Feature engineering**: Vectorization and custom feature flags

### Error Handling & Logging
- Comprehensive logging throughout the pipeline with configurable levels
- Graceful fallbacks (e.g., simple tokenization if NLTK fails)
- Model validation (prevents prediction on untrained models)
- Configuration validation with defaults

## Key Development Notes

### Model Implementation Pattern
When adding new models, follow this pattern:
1. Inherit from `BaseClassifier`
2. Implement `_build_model()` and `train()` methods
3. Handle both scikit-learn and deep learning models consistently
4. Support both `predict()` and `predict_proba()` interfaces

### Text Processing Pipeline
The preprocessing pipeline is designed for spam detection specifically:
- Preserves spam indicators like excessive punctuation (!), dollar signs ($)
- Normalizes URLs and emails to tokens (URL, EMAIL)
- Maintains spam keyword detection capabilities
- Email parsing supports both raw text and structured email formats

### Configuration Best Practices
- Use dot notation for nested config access: `config.get('models.svm.C')`
- Model-specific configs are automatically passed to classifiers
- Runtime config updates are supported for experimentation

### Feature Engineering Strategy
The system combines traditional ML features (TF-IDF) with spam-specific features:
- Text statistics (character/word counts)
- Spam indicators (caps ratio, punctuation counts)
- Content patterns (URLs, emails, phone numbers)
- Keyword-based features for known spam terms

### Web Interface Architecture
The Flask web application (`app.py`) provides a user-friendly interface:
- **Auto-initialization**: Creates sample data and trains a model if none exists
- **Real-time classification**: Instant email classification via AJAX
- **Responsive design**: Bootstrap-based UI that works on all devices
- **Error handling**: Comprehensive error pages and user feedback
- **Model flexibility**: Automatically loads the best available trained model
- **Sample examples**: Built-in spam/ham examples for quick testing

### Troubleshooting Common Issues
- If you get import errors, ensure you've installed all requirements with `pip install -r requirements.txt`
- If models fail to load, check that the model file exists in the `models/` directory
- For web interface issues, check Flask debug output and application logs in `logs/`
- If preprocessing fails, ensure you've downloaded the required NLTK and spaCy models
- For missing test dependencies, install pytest with `pip install pytest pytest-cov`
