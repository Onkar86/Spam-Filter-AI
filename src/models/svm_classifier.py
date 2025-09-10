"""
SVM Classifier Module

This module implements an SVM classifier for spam detection.
"""

from typing import List
import numpy as np
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .base_classifier import BaseClassifier


class SVMClassifier(BaseClassifier):
    """
    Support Vector Machine classifier for spam detection.
    
    Uses TF-IDF vectorization and Support Vector Classification
    to find optimal hyperplane for separating spam from ham emails.
    """
    
    def __init__(self, config=None):
        """
        Initialize the SVM classifier.
        
        Args:
            config: Configuration object containing model parameters
        """
        super().__init__(config)
        
        # Get parameters from config or use defaults
        if config and hasattr(config, 'models') and hasattr(config.models, 'svm'):
            svm_config = config.models.svm
            self.kernel = getattr(svm_config, 'kernel', 'rbf')
            self.C = getattr(svm_config, 'C', 1.0)
            self.gamma = getattr(svm_config, 'gamma', 'scale')
            self.probability = getattr(svm_config, 'probability', True)
            self.max_features = getattr(svm_config, 'max_features', 10000)
            self.ngram_range = tuple(getattr(svm_config, 'ngram_range', [1, 2]))
            self.min_df = getattr(svm_config, 'min_df', 5)
            self.max_df = getattr(svm_config, 'max_df', 0.95)
        else:
            # Default parameters
            self.kernel = 'rbf'
            self.C = 1.0
            self.gamma = 'scale'
            self.probability = True
            self.max_features = 10000
            self.ngram_range = (1, 2)
            self.min_df = 5
            self.max_df = 0.95
    
    def _build_model(self):
        """
        Build the SVM model.
        
        Returns:
            SVC model instance
        """
        return SVC(
            kernel=self.kernel,
            C=self.C,
            gamma=self.gamma,
            probability=self.probability,
            random_state=42
        )
    
    def train(self, X_train: List[str], y_train: np.ndarray) -> None:
        """
        Train the SVM classifier.
        
        Args:
            X_train: List of preprocessed email texts for training
            y_train: Array of labels (0=ham, 1=spam)
        """
        self.logger.info("Training SVM classifier...")
        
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
            self.logger.info(f"Fitting SVM with kernel={self.kernel}, C={self.C}...")
            
            # For large datasets, SVM can be slow, so we log progress
            self.model.fit(X_train_tfidf, y_train)
            
            self.is_trained = True
            
            # Log model information
            n_support = self.model.n_support_
            total_support_vectors = sum(n_support)
            
            self.logger.info(f"Training completed.")
            self.logger.info(f"Feature vocabulary size: {len(self.vectorizer.vocabulary_)}")
            self.logger.info(f"Support vectors per class: {n_support}")
            self.logger.info(f"Total support vectors: {total_support_vectors}")
            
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
        
        info = {
            "model_type": "Support Vector Machine",
            "kernel": self.kernel,
            "C": self.C,
            "gamma": self.gamma,
            "probability": self.probability,
            "max_features": self.max_features,
            "ngram_range": self.ngram_range,
            "min_df": self.min_df,
            "max_df": self.max_df,
            "vocabulary_size": len(self.vectorizer.vocabulary_) if self.vectorizer else 0,
        }
        
        # Add SVM-specific information
        if hasattr(self.model, 'n_support_'):
            info["support_vectors_per_class"] = self.model.n_support_.tolist()
            info["total_support_vectors"] = sum(self.model.n_support_)
        
        if hasattr(self.model, 'classes_'):
            info["classes"] = self.model.classes_.tolist()
        
        return info
