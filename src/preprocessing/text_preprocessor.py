"""
Text Preprocessor Module

This module handles text preprocessing for email content including cleaning,
tokenization, and feature extraction for spam classification.
"""

import re
import string
import logging
from typing import List, Optional
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
import email
from email import policy
from email.parser import BytesParser


class TextPreprocessor:
    """
    Text preprocessor for email content.
    
    Handles email parsing, text cleaning, tokenization, and preprocessing
    for spam classification models.
    """
    
    def __init__(self, config=None):
        """
        Initialize the text preprocessor.
        
        Args:
            config: Configuration object containing preprocessing parameters
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Download required NLTK data
        self._download_nltk_data()
        
        # Initialize preprocessing tools
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Email-specific stop words
        self.email_stop_words = {
            'subject', 'from', 'to', 'cc', 'bcc', 'date', 'message',
            'email', 'mail', 'sent', 'received', 'reply', 'forward',
            'unsubscribe', 'privacy', 'policy'
        }
        self.stop_words.update(self.email_stop_words)
    
    def _download_nltk_data(self):
        """Download required NLTK datasets."""
        try:
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
            nltk.download('wordnet', quiet=True)
            nltk.download('averaged_perceptron_tagger', quiet=True)
        except Exception as e:
            self.logger.warning(f"Could not download NLTK data: {str(e)}")
    
    def parse_email(self, raw_email: str) -> dict:
        """
        Parse raw email content to extract components.
        
        Args:
            raw_email: Raw email content as string
            
        Returns:
            Dictionary with parsed email components
        """
        try:
            # Try to parse as email message
            if raw_email.strip().startswith(('From:', 'To:', 'Subject:')):
                # Parse structured email
                msg = email.message_from_string(raw_email, policy=policy.default)
                
                subject = msg.get('Subject', '')
                body = self._extract_email_body(msg)
                sender = msg.get('From', '')
                recipient = msg.get('To', '')
                
                return {
                    'subject': subject,
                    'body': body,
                    'sender': sender,
                    'recipient': recipient,
                    'full_text': f"{subject} {body}"
                }
            else:
                # Treat as plain text
                return {
                    'subject': '',
                    'body': raw_email,
                    'sender': '',
                    'recipient': '',
                    'full_text': raw_email
                }
        except Exception as e:
            self.logger.debug(f"Email parsing failed, treating as plain text: {str(e)}")
            return {
                'subject': '',
                'body': raw_email,
                'sender': '',
                'recipient': '',
                'full_text': raw_email
            }
    
    def _extract_email_body(self, msg) -> str:
        """Extract text body from email message."""
        body = ""
        
        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() == "text/plain":
                    body += part.get_content()
        else:
            if msg.get_content_type() == "text/plain":
                body = msg.get_content()
        
        return body
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text content.
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned text
        """
        if not isinstance(text, str):
            text = str(text)
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', 'URL', text)
        
        # Remove email addresses
        text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', 'EMAIL', text)
        
        # Remove phone numbers
        text = re.sub(r'\b(?:\+?1[-.]?)?(?:\([0-9]{3}\)[-.]?[0-9]{3}[-.]?[0-9]{4})\b', 'PHONE', text)
        
        # Remove excessive whitespace and newlines
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep some important ones for spam detection
        # Keep: ! $ % (common in spam)
        text = re.sub(r'[^a-zA-Z0-9\s!$%]', ' ', text)
        
        # Remove excessive punctuation
        text = re.sub(r'[!]{2,}', '!', text)
        text = re.sub(r'[$]{2,}', '$', text)
        
        return text.strip()
    
    def tokenize_and_filter(self, text: str, remove_stopwords: bool = True,
                           apply_stemming: bool = False,
                           apply_lemmatization: bool = True,
                           min_word_length: int = 2) -> List[str]:
        """
        Tokenize text and apply filtering.
        
        Args:
            text: Cleaned text to tokenize
            remove_stopwords: Whether to remove stop words
            apply_stemming: Whether to apply stemming
            apply_lemmatization: Whether to apply lemmatization
            min_word_length: Minimum word length to keep
            
        Returns:
            List of processed tokens
        """
        try:
            # Tokenize
            tokens = word_tokenize(text)
            
            # Filter tokens
            filtered_tokens = []
            for token in tokens:
                # Skip if too short
                if len(token) < min_word_length:
                    continue
                
                # Skip stop words
                if remove_stopwords and token.lower() in self.stop_words:
                    continue
                
                # Skip pure numbers (but keep currency amounts)
                if token.isdigit():
                    continue
                
                # Apply stemming or lemmatization
                if apply_lemmatization:
                    token = self.lemmatizer.lemmatize(token.lower())
                elif apply_stemming:
                    token = self.stemmer.stem(token.lower())
                else:
                    token = token.lower()
                
                filtered_tokens.append(token)
            
            return filtered_tokens
            
        except Exception as e:
            self.logger.warning(f"Tokenization failed: {str(e)}")
            # Fallback to simple split
            return text.split()
    
    def preprocess_email(self, raw_email: str) -> str:
        """
        Complete preprocessing pipeline for email content.
        
        Args:
            raw_email: Raw email content
            
        Returns:
            Preprocessed text ready for model input
        """
        # Parse email
        parsed = self.parse_email(raw_email)
        
        # Use full text (subject + body)
        text = parsed['full_text']
        
        # Clean text
        cleaned_text = self.clean_text(text)
        
        # Tokenize and filter
        tokens = self.tokenize_and_filter(
            cleaned_text,
            remove_stopwords=True,
            apply_lemmatization=True,
            min_word_length=2
        )
        
        # Join tokens back to string
        processed_text = ' '.join(tokens)
        
        return processed_text
    
    def extract_features(self, text: str) -> dict:
        """
        Extract additional features from email text for advanced models.
        
        Args:
            text: Email text
            
        Returns:
            Dictionary of extracted features
        """
        features = {}
        
        # Basic text statistics
        features['char_count'] = len(text)
        features['word_count'] = len(text.split())
        features['sentence_count'] = len(re.split(r'[.!?]+', text))
        
        # Spam indicators
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        features['dollar_count'] = text.count('$')
        features['percent_count'] = text.count('%')
        features['caps_ratio'] = sum(1 for c in text if c.isupper()) / max(len(text), 1)
        
        # URL and email indicators
        features['url_count'] = len(re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', text))
        features['email_count'] = len(re.findall(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', text))
        
        # Spam keywords
        spam_keywords = [
            'free', 'win', 'winner', 'urgent', 'limited', 'offer', 'deal',
            'money', 'cash', 'prize', 'congratulations', 'click', 'now',
            'act', 'call', 'buy', 'order', 'discount', 'guarantee'
        ]
        features['spam_keyword_count'] = sum(1 for word in spam_keywords if word in text.lower())
        
        return features
