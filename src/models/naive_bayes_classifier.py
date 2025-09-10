"""
Naive Bayes Classifier Module

This module implements a Naive Bayes classifier for spam detection.
"""

from typing import List
import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer

from .base_classifier import BaseClassifier


class NaiveBayesClassifier(BaseClassifier):
    """
    Naive Bayes classifier for spam detection.
    
    Uses TF-IDF vectorization and Multinomial Naive Bayes for
    probabilistic classification of emails as spam or ham.
    """
    
    def __init__(self, config=None):
        """
        Initialize the Naive Bayes classifier.
        
        Args:
            config: Configuration object containing model parameters
        """
        super().__init__(config)
        
        # Get parameters from config or use defaults
        try:
            if config and hasattr(config, 'models') and hasattr(config.models, 'naive_bayes'):
                nb_config = config.models.naive_bayes
                self.alpha = getattr(nb_config, 'alpha', 1.0)
            else:
                self.alpha = 1.0
            
            # Get preprocessing parameters
            if config and hasattr(config, 'preprocessing'):
                prep_config = config.preprocessing
                self.max_features = getattr(prep_config, 'max_features', 10000)
                self.ngram_range = tuple(getattr(prep_config, 'ngram_range', [1, 2]))
                self.min_df = getattr(prep_config, 'min_df', 5)
                self.max_df = getattr(prep_config, 'max_df', 0.95)
            else:
                # Default parameters
                self.max_features = 10000
                self.ngram_range = (1, 2)
                self.min_df = 5
                self.max_df = 0.95
        except Exception as e:
            # Fallback to defaults if config parsing fails
            self.alpha = 1.0
            self.max_features = 10000
            self.ngram_range = (1, 2)
            self.min_df = 5
            self.max_df = 0.95
    
    def _build_model(self):
        """
        Build the Naive Bayes model.
        
        Returns:
            MultinomialNB model instance
        """
        return MultinomialNB(alpha=self.alpha)
    
    def train(self, X_train: List[str], y_train: np.ndarray) -> None:
        """
        Train the Naive Bayes classifier.
        
        Args:
            X_train: List of preprocessed email texts for training
            y_train: Array of labels (0=ham, 1=spam)
        """
        self.logger.info("Training Naive Bayes classifier...")
        
        try:
            # Initialize vectorizer
            self.vectorizer = TfidfVectorizer(
                max_features=self.max_features,
                ngram_range=self.ngram_range,
                min_df=self.min_df,
                max_df=self.max_df,
                stop_words='english'
            )
            
            # Transform training data
            self.logger.info("Vectorizing training data...")
            X_train_tfidf = self.vectorizer.fit_transform(X_train)
            
            # Build and train model
            self.model = self._build_model()
            self.model.fit(X_train_tfidf, y_train)
            
            self.is_trained = True
            self.logger.info(f"Training completed. Feature vocabulary size: {len(self.vectorizer.vocabulary_)}")
            
        except Exception as e:
            self.logger.error(f"Training failed: {str(e)}")
            raise
    
    def get_model_info(self) -> dict:
        """
        Get information about the trained model.
        
        Returns:
            Dictionary with model information
        """
        if not self.is_trained:
            return {"status": "not_trained"}
        
        return {
            "model_type": "Naive Bayes",
            "algorithm": "MultinomialNB",
            "alpha": self.alpha,
            "max_features": self.max_features,
            "ngram_range": self.ngram_range,
            "min_df": self.min_df,
            "max_df": self.max_df,
            "vocabulary_size": len(self.vectorizer.vocabulary_) if self.vectorizer else 0,
            "classes": self.model.classes_.tolist() if hasattr(self.model, 'classes_') else []
        }
