# Spam Filter AI

A comprehensive spam email classification system using various AI and machine learning techniques including NLP, traditional classifiers, SVM, and deep learning models (CNNs, RNNs, Transformers).

## 🎯 Project Overview

This project implements multiple spam filtering approaches to classify emails as spam or legitimate (ham). It serves as both a practical spam filtering solution and a learning platform for different AI techniques in text classification.

## 🚀 Features

- **Multiple Classification Models**:
  - Naive Bayes Classifier (baseline)
  - Support Vector Machines (SVM)
  - Convolutional Neural Networks (CNNs)
  - Recurrent Neural Networks (RNNs)
  - Transformer-based models

- **Advanced NLP Processing**:
  - Text preprocessing and cleaning
  - Feature extraction (TF-IDF, word embeddings)
  - Email metadata analysis
  - Attachment pattern detection

- **Comprehensive Pipeline**:
  - Data loading and preprocessing
  - Model training and evaluation
  - Real-time email classification
  - Performance metrics and visualization

## 🛠 Key Technologies

- **Languages**: Python 3.8+
- **ML Libraries**: scikit-learn, TensorFlow, PyTorch
- **NLP**: NLTK, spaCy, Transformers
- **Data Processing**: pandas, NumPy
- **Visualization**: matplotlib, seaborn, plotly

## 📁 Project Structure

```
spam-filter-ai/
├── data/
│   ├── raw/                 # Raw email datasets
│   └── processed/           # Preprocessed and cleaned data
├── models/                  # Trained model files
├── notebooks/               # Jupyter notebooks for exploration
├── src/
│   ├── models/             # Classification models
│   ├── preprocessing/      # Data loading and text processing
│   └── utils/              # Configuration and utilities
├── tests/                   # Unit tests
├── config/                 # Configuration files
├── logs/                   # Application logs
├── main.py                 # Main CLI application
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## 🔧 Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd spam-filter-ai
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\\Scripts\\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Download NLP models** (if using spaCy):
   ```bash
   python -m spacy download en_core_web_sm
   ```

## 🎯 Quick Start

### Training a Model

```bash
# Train a Naive Bayes classifier
python main.py --mode train --model naive_bayes --data-path data/raw/emails.csv

# Train an SVM classifier
python main.py --mode train --model svm --data-path data/raw/emails.csv

# Train a CNN model
python main.py --mode train --model cnn --data-path data/raw/emails.csv
```

### Classifying Emails

```bash
# Classify a single email
python main.py --mode predict --model naive_bayes --email-text \"Your email content here\"

# Evaluate a trained model
python main.py --mode evaluate --model svm --data-path data/raw/test_emails.csv
```

## 📊 Model Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Naive Bayes | TBD | TBD | TBD | TBD |
| SVM | TBD | TBD | TBD | TBD |
| CNN | TBD | TBD | TBD | TBD |
| RNN | TBD | TBD | TBD | TBD |

*Performance metrics will be updated after training on your dataset.*

## 🧠 AI Techniques Used

### 1. Traditional Machine Learning
- **Naive Bayes**: Probabilistic classifier based on Bayes' theorem
- **Support Vector Machines**: Finds optimal hyperplane for classification
- Feature engineering with TF-IDF vectorization

### 2. Deep Learning
- **CNNs**: Convolutional layers for local pattern detection in text
- **RNNs/LSTMs**: Sequential processing for context understanding
- **Transformers**: Attention-based models for advanced text understanding

### 3. NLP Preprocessing
- Text normalization and cleaning
- Tokenization and stemming/lemmatization
- Stop word removal
- N-gram feature extraction

## 📈 Data Format

The system expects email data in CSV format with the following columns:
- `text`: Email content (subject + body)
- `label`: Classification (0 for ham, 1 for spam)

Example:
```csv
text,label
\"Subject: Meeting tomorrow\\nHi team, let's meet at 2 PM\",0
\"Subject: URGENT! Win $1000 NOW!\\nClick here immediately!\",1
```

## ⚙️ Configuration

Model parameters and settings can be configured in `config/config.yaml`:

```yaml
# Data preprocessing
preprocessing:
  max_features: 10000
  ngram_range: [1, 2]
  min_df: 5
  max_df: 0.95

# Model parameters
models:
  svm:
    kernel: 'rbf'
    C: 1.0
  cnn:
    embedding_dim: 100
    filters: [3, 4, 5]
    num_filters: 100
```

## 🧪 Testing

Run the test suite:
```bash
pytest tests/
```

Run tests with coverage:
```bash
pytest --cov=src tests/
```

## 📝 Development

### Adding New Models

1. Create a new model class in `src/models/`
2. Implement the required interface methods
3. Add the model to `ClassifierFactory`
4. Update the CLI options in `main.py`

### Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## 📚 Learning Resources

- [Naive Bayes for Text Classification](https://scikit-learn.org/stable/modules/naive_bayes.html)
- [SVM for Text Classification](https://scikit-learn.org/stable/modules/svm.html)
- [Deep Learning for NLP](https://pytorch.org/tutorials/beginner/deep_learning_nlp_tutorial.html)
- [Transformers for Text Classification](https://huggingface.co/transformers/)

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Acknowledgments

- Email datasets from various open-source repositories
- Inspiration from academic papers on spam detection
- Community contributions and feedback

## 📞 Support

If you encounter any issues or have questions, please:
1. Check the documentation
2. Search existing issues
3. Create a new issue with detailed information

---

**Happy Spam Filtering!** 🛡️📧
