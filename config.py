"""
Configuration settings for the Fake News Detector application.
Centralizes all config values for easy management.
"""

import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


class Config:
    # Flask
    SECRET_KEY = os.environ.get('SECRET_KEY', 'fakenews-detector-secret-2026')
    DEBUG = True

    # MySQL Database
    DB_HOST = os.environ.get('DB_HOST', 'localhost')
    DB_USER = os.environ.get('DB_USER', 'root')
    DB_PASSWORD = os.environ.get('DB_PASSWORD', '')
    DB_NAME = os.environ.get('DB_NAME', 'fake_news_detector')
    DB_PORT = int(os.environ.get('DB_PORT', 3306))

    # Model paths
    MODEL_PATH = os.path.join(BASE_DIR, 'models', 'fake_news_model.pkl')
    VECTORIZER_PATH = os.path.join(BASE_DIR, 'models', 'tfidf_vectorizer.pkl')

    # Data paths
    DATA_DIR = os.path.join(BASE_DIR, 'data')
