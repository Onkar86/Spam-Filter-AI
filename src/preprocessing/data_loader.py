"""
Data Loader Module

This module handles loading and preprocessing of email datasets for spam classification.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from typing import Tuple, List, Optional
import logging

from .text_preprocessor import TextPreprocessor


class DataLoader:
    """
    Data loader for email datasets.
    
    Handles loading, cleaning, and splitting of email data for training
    and evaluation of spam classification models.
    """
    
    def __init__(self, config=None):
        """
        Initialize the data loader.
        
        Args:
            config: Configuration object containing data loading parameters
        """
        self.config = config
        self.text_preprocessor = TextPreprocessor(config)
        self.logger = logging.getLogger(__name__)
        
    def load_csv(self, file_path: str, text_column: str = 'text', 
                 label_column: str = 'label') -> pd.DataFrame:
        """
        Load email data from CSV file.
        
        Args:
            file_path: Path to the CSV file
            text_column: Name of the column containing email text
            label_column: Name of the column containing labels (0=ham, 1=spam)
            
        Returns:
            DataFrame with email data
        """
        try:
            df = pd.read_csv(file_path)
            self.logger.info(f"Loaded {len(df)} emails from {file_path}")
            
            # Validate required columns
            if text_column not in df.columns:
                raise ValueError(f"Text column '{text_column}' not found in data")
            if label_column not in df.columns:
                raise ValueError(f"Label column '{label_column}' not found in data")
            
            # Rename columns to standard names
            df = df.rename(columns={text_column: 'text', label_column: 'label'})
            
            # Basic data cleaning
            df = self._clean_data(df)
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error loading data from {file_path}: {str(e)}")
            raise
    
    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean the dataset by removing invalid entries.
        
        Args:
            df: Raw DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        original_len = len(df)
        
        # Remove rows with missing text or labels
        df = df.dropna(subset=['text', 'label'])
        
        # Remove empty text entries
        df = df[df['text'].str.strip() != '']
        
        # Ensure labels are binary (0 or 1)
        df = df[df['label'].isin([0, 1])]
        
        cleaned_len = len(df)
        removed = original_len - cleaned_len
        
        if removed > 0:
            self.logger.info(f"Removed {removed} invalid entries during cleaning")
        
        return df.reset_index(drop=True)
    
    def load_and_split(self, file_path: str, test_size: float = 0.2, 
                      random_state: int = 42) -> Tuple[List[str], List[str], 
                                                       np.ndarray, np.ndarray]:
        """
        Load data and split into train/test sets.
        
        Args:
            file_path: Path to the data file
            test_size: Proportion of data to use for testing
            random_state: Random state for reproducible splits
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        # Load data
        df = self.load_csv(file_path)
        
        # Get class distribution
        class_counts = df['label'].value_counts()
        self.logger.info(f"Class distribution - Ham: {class_counts.get(0, 0)}, "
                        f"Spam: {class_counts.get(1, 0)}")
        
        # Preprocess text
        self.logger.info("Preprocessing email text...")
        df['processed_text'] = df['text'].apply(
            self.text_preprocessor.preprocess_email
        )
        
        # Split data
        X = df['processed_text'].tolist()
        y = df['label'].values
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state,
            stratify=y  # Maintain class distribution
        )
        
        self.logger.info(f"Split data - Train: {len(X_train)}, Test: {len(X_test)}")
        
        return X_train, X_test, y_train, y_test
    
    def load_sample_data(self, n_samples: int = 1000) -> pd.DataFrame:
        """
        Generate sample email data for testing purposes.
        
        Args:
            n_samples: Number of sample emails to generate
            
        Returns:
            DataFrame with sample email data
        """
        # Sample spam messages
        spam_samples = [
            "URGENT! You have won $1,000,000! Click here now to claim your prize!",
            "FREE MONEY! No questions asked! Limited time offer!",
            "Congratulations! You are our lucky winner! Call now!",
            "ATTENTION: Your account will be suspended! Verify immediately!",
            "Get rich quick! Work from home! Make $5000 per week!",
            "PHARMACY DISCOUNT! Best prices on medications! Order now!",
            "Single ladies in your area! Meet them tonight!",
            "Nigerian prince needs your help transferring millions!",
            "CREDIT CARD OFFER! Pre-approved! Apply now!",
            "Weight loss miracle! Lose 20 pounds in 1 week!"
        ]
        
        # Sample ham (legitimate) messages
        ham_samples = [
            "Hi, let's schedule our meeting for tomorrow at 2 PM in the conference room.",
            "Thanks for your email. I'll review the documents and get back to you.",
            "The quarterly report is ready for review. Please find it attached.",
            "Reminder: Team lunch is scheduled for Friday at noon.",
            "Your package has been shipped and will arrive within 3-5 business days.",
            "Thank you for your purchase. Your order confirmation number is #12345.",
            "The software update has been completed successfully.",
            "Please review the attached proposal and provide your feedback.",
            "Your appointment is confirmed for next Monday at 10:00 AM.",
            "The system maintenance is scheduled for this weekend."
        ]
        
        # Generate balanced dataset
        n_spam = n_samples // 2
        n_ham = n_samples - n_spam
        
        # Create samples by repeating and varying base samples
        spam_emails = np.random.choice(spam_samples, n_spam).tolist()
        ham_emails = np.random.choice(ham_samples, n_ham).tolist()
        
        # Create DataFrame
        emails = spam_emails + ham_emails
        labels = [1] * n_spam + [0] * n_ham
        
        df = pd.DataFrame({
            'text': emails,
            'label': labels
        })
        
        # Shuffle the data
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        self.logger.info(f"Generated {n_samples} sample emails")
        
        return df
