"""
Fake News Detector - Flask Application
========================================
Main web application that serves the frontend and handles
prediction requests using the trained ML model.

Features graceful MySQL fallback — if the database is not available,
predictions still work and history is stored in-memory for the session.
"""

import os
import re
import pickle
import datetime
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash
from werkzeug.security import generate_password_hash, check_password_hash
from config import Config

# Try to import MySQL connector
try:
    import mysql.connector
    MYSQL_AVAILABLE = True
except ImportError:
    MYSQL_AVAILABLE = False

# Download NLTK data quietly
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

app = Flask(__name__)
app.secret_key = Config.SECRET_KEY

# ─────────────────────────────────────────────────────────
# In-memory fallback storage (used when MySQL is unavailable)
# ─────────────────────────────────────────────────────────
memory_predictions = []
memory_users = []
db_connected = False

# ─────────────────────────────────────────────────────────
# Load ML Model & Vectorizer at startup
# ─────────────────────────────────────────────────────────
model = None
vectorizer = None


def load_model():
    """Load the trained model and TF-IDF vectorizer from disk."""
    global model, vectorizer
    try:
        with open(Config.MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        with open(Config.VECTORIZER_PATH, 'rb') as f:
            vectorizer = pickle.load(f)
        print("[OK] Model and vectorizer loaded successfully.")
    except FileNotFoundError:
        print("[WARNING] Model files not found. Run 'python train_model.py' first.")
        model = None
        vectorizer = None


# ─────────────────────────────────────────────────────────
# Database Helper (with graceful fallback)
# ─────────────────────────────────────────────────────────
def get_db():
    """Create and return a database connection. Returns None if unavailable."""
    global db_connected
    if not MYSQL_AVAILABLE:
        return None
    try:
        conn = mysql.connector.connect(
            host=Config.DB_HOST,
            user=Config.DB_USER,
            password=Config.DB_PASSWORD,
            database=Config.DB_NAME,
            port=Config.DB_PORT
        )
        db_connected = True
        return conn
    except Exception as e:
        db_connected = False
        return None


def check_db():
    """Check if database is available on startup."""
    global db_connected
    if not MYSQL_AVAILABLE:
        print("[INFO] MySQL connector not installed. Using in-memory storage.")
        return
    try:
        conn = mysql.connector.connect(
            host=Config.DB_HOST,
            user=Config.DB_USER,
            password=Config.DB_PASSWORD,
            port=Config.DB_PORT
        )
        conn.close()
        db_connected = True
        print("[OK] MySQL connection successful.")
    except Exception as e:
        db_connected = False
        print(f"[INFO] MySQL not available ({e}). Using in-memory storage.")
        print("       History and dashboard will work, but data won't persist across restarts.")
        print("       To enable MySQL: update credentials in config.py and run setup_db.py")


# ─────────────────────────────────────────────────────────
# Text Preprocessing (same as training)
# ─────────────────────────────────────────────────────────
def preprocess_text(text):
    """
    Clean text for prediction - must match training preprocessing.
    """
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))

    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words and len(w) > 2]

    return ' '.join(words)


def generate_dynamic_explanation(model, vectorizer, text_features, prediction_label, raw_text):
    """
    Generate an AI-like specific explanation based strictly on the model parameters
    and the actual input text features.
    """
    non_zero_indices = text_features.nonzero()[1]
    
    if len(non_zero_indices) == 0:
        return "The text was too short or did not contain enough recognizable words to generate a detailed analysis."
        
    contributions = []
    feature_names = vectorizer.get_feature_names_out()
    
    for idx in non_zero_indices:
        word = feature_names[idx]
        weight = model.coef_[0][idx]
        tfidf_val = text_features[0, idx]
        score = weight * tfidf_val
        contributions.append((word, score))
        
    if prediction_label == 1:
        # Real News (sort by highest positive contribution)
        contributions.sort(key=lambda x: x[1], reverse=True)
        top_words = [word for word, score in contributions[:4] if score > 0]
        
        if top_words:
            return f"The model determined this is real news primarily because of professional phrasing and verification markers such as: '{', '.join(top_words)}'."
        else:
            return "The text structure matches legitimate reporting, though no strong individual keywords stood out."
    else:
        # Fake News (sort by most negative contribution)
        contributions.sort(key=lambda x: x[1])
        top_words = [word for word, score in contributions[:4] if score < 0]
        
        if top_words:
            return f"The text demonstrates several red flags common in fabricated content. The specific terms driving this 'Fake' verdict include: '{', '.join(top_words)}'."
        else:
            return "The content lacks concrete verifiable markers typical of legitimate reporting."


# ─────────────────────────────────────────────────────────
# Memory-based storage helpers
# ─────────────────────────────────────────────────────────
def save_prediction_memory(user_id, news_text, prediction, confidence):
    """Save a prediction to in-memory storage."""
    memory_predictions.insert(0, {
        'id': len(memory_predictions) + 1,
        'user_id': user_id,
        'news_text': news_text[:500],
        'prediction': prediction,
        'confidence': confidence,
        'created_at': datetime.datetime.now()
    })


def get_predictions_memory(user_id=None, limit=50):
    """Get predictions from in-memory storage."""
    if user_id:
        filtered = [p for p in memory_predictions if p['user_id'] == user_id]
        return filtered[:limit]
    return memory_predictions[:limit]


def get_stats_memory():
    """Calculate stats from in-memory storage."""
    total = len(memory_predictions)
    fake = sum(1 for p in memory_predictions if p['prediction'] == 'Fake News')
    real = sum(1 for p in memory_predictions if p['prediction'] == 'Real News')
    return {
        'total': total,
        'fake': fake,
        'real': real,
        'fake_percent': round((fake / total) * 100, 1) if total > 0 else 0,
        'real_percent': round((real / total) * 100, 1) if total > 0 else 0,
        'recent': memory_predictions[:5]
    }


# ─────────────────────────────────────────────────────────
# Routes - Pages
# ─────────────────────────────────────────────────────────

@app.route('/')
def home():
    """Landing page with project introduction."""
    return render_template('index.html')


@app.route('/detect')
def detect():
    """News detection page with text input."""
    return render_template('detect.html')


@app.route('/history')
def history():
    """Prediction history page."""
    user_id = session.get('user_id')
    predictions = []

    conn = get_db()
    if conn:
        cursor = conn.cursor(dictionary=True)
        if user_id:
            cursor.execute(
                "SELECT * FROM predictions WHERE user_id = %s ORDER BY created_at DESC LIMIT 50",
                (user_id,)
            )
        else:
            cursor.execute("SELECT * FROM predictions ORDER BY created_at DESC LIMIT 50")
        predictions = cursor.fetchall()
        cursor.close()
        conn.close()
    else:
        # Fallback to in-memory
        predictions = get_predictions_memory(user_id)

    return render_template('history.html', predictions=predictions)


@app.route('/dashboard')
def dashboard():
    """Dashboard with statistics."""
    stats = {
        'total': 0,
        'fake': 0,
        'real': 0,
        'fake_percent': 0,
        'real_percent': 0,
        'recent': []
    }

    conn = get_db()
    if conn:
        cursor = conn.cursor(dictionary=True)

        # Total predictions
        cursor.execute("SELECT COUNT(*) as count FROM predictions")
        stats['total'] = cursor.fetchone()['count']

        # Fake count
        cursor.execute("SELECT COUNT(*) as count FROM predictions WHERE prediction = 'Fake News'")
        stats['fake'] = cursor.fetchone()['count']

        # Real count
        cursor.execute("SELECT COUNT(*) as count FROM predictions WHERE prediction = 'Real News'")
        stats['real'] = cursor.fetchone()['count']

        # Percentages
        if stats['total'] > 0:
            stats['fake_percent'] = round((stats['fake'] / stats['total']) * 100, 1)
            stats['real_percent'] = round((stats['real'] / stats['total']) * 100, 1)

        # Recent 5 predictions
        cursor.execute("SELECT * FROM predictions ORDER BY created_at DESC LIMIT 5")
        stats['recent'] = cursor.fetchall()

        cursor.close()
        conn.close()
    else:
        # Fallback to in-memory
        stats = get_stats_memory()

    return render_template('dashboard.html', stats=stats)


# ─────────────────────────────────────────────────────────
# Routes - Authentication
# ─────────────────────────────────────────────────────────

@app.route('/login', methods=['GET', 'POST'])
def login():
    """User login page."""
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')

        conn = get_db()
        if conn:
            cursor = conn.cursor(dictionary=True)
            cursor.execute("SELECT * FROM users WHERE username = %s", (username,))
            user = cursor.fetchone()
            cursor.close()
            conn.close()

            if user and check_password_hash(user['password_hash'], password):
                session['user_id'] = user['id']
                session['username'] = user['username']
                flash('Welcome back! You are now logged in.', 'success')
                return redirect(url_for('detect'))
            else:
                flash('Invalid username or password.', 'error')
        else:
            # In-memory user lookup
            user = next((u for u in memory_users if u['username'] == username), None)
            if user and check_password_hash(user['password_hash'], password):
                session['user_id'] = user['id']
                session['username'] = user['username']
                flash('Welcome back! You are now logged in.', 'success')
                return redirect(url_for('detect'))
            else:
                flash('Invalid username or password.', 'error')

    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    """User registration page."""
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')

        if not username or not email or not password:
            flash('All fields are required.', 'error')
            return render_template('register.html')

        if len(password) < 6:
            flash('Password must be at least 6 characters.', 'error')
            return render_template('register.html')

        conn = get_db()
        if conn:
            cursor = conn.cursor()
            try:
                password_hash = generate_password_hash(password)
                cursor.execute(
                    "INSERT INTO users (username, email, password_hash) VALUES (%s, %s, %s)",
                    (username, email, password_hash)
                )
                conn.commit()
                flash('Account created! Please log in.', 'success')
                cursor.close()
                conn.close()
                return redirect(url_for('login'))
            except mysql.connector.IntegrityError:
                flash('Username or email already exists.', 'error')
            finally:
                cursor.close()
                conn.close()
        else:
            # In-memory user registration
            if any(u['username'] == username or u['email'] == email for u in memory_users):
                flash('Username or email already exists.', 'error')
            else:
                memory_users.append({
                    'id': len(memory_users) + 1,
                    'username': username,
                    'email': email,
                    'password_hash': generate_password_hash(password)
                })
                flash('Account created! Please log in.', 'success')
                return redirect(url_for('login'))

    return render_template('register.html')


@app.route('/logout')
def logout():
    """Log out the current user."""
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('home'))


# ─────────────────────────────────────────────────────────
# Routes - API (Prediction)
# ─────────────────────────────────────────────────────────

@app.route('/predict', methods=['POST'])
def predict():
    """
    API endpoint: accepts news text and returns prediction.
    Returns JSON with prediction label, confidence, and explanation.
    """
    if model is None or vectorizer is None:
        return jsonify({
            'error': 'Model not loaded. Please run train_model.py first.'
        }), 503

    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided.'}), 400

    raw_text = data['text'].strip()
    if len(raw_text) < 20:
        return jsonify({'error': 'Please enter at least 20 characters for accurate analysis.'}), 400

    # Preprocess the input text
    cleaned = preprocess_text(raw_text)

    # Vectorize and predict
    features = vectorizer.transform([cleaned])
    prediction_label = model.predict(features)[0]
    prediction_proba = model.predict_proba(features)[0]

    # Determine result
    result = 'Real News' if prediction_label == 1 else 'Fake News'
    confidence = float(max(prediction_proba))
    explanation = generate_dynamic_explanation(model, vectorizer, features, prediction_label, raw_text)

    # Save prediction to database or memory
    user_id = session.get('user_id')
    conn = get_db()
    if conn:
        try:
            cursor = conn.cursor()
            stored_text = raw_text[:500]
            cursor.execute(
                "INSERT INTO predictions (user_id, news_text, prediction, confidence) VALUES (%s, %s, %s, %s)",
                (user_id, stored_text, result, confidence)
            )
            conn.commit()
            cursor.close()
        except Exception as e:
            print(f"[DB ERROR] Failed to save prediction: {e}")
        finally:
            conn.close()
    else:
        # Save to in-memory storage
        save_prediction_memory(user_id, raw_text, result, confidence)

    return jsonify({
        'prediction': result,
        'confidence': round(confidence * 100, 2),
        'explanation': explanation
    })


# ─────────────────────────────────────────────────────────
# Run Application
# ─────────────────────────────────────────────────────────
if __name__ == '__main__':
    load_model()
    check_db()
    print("\n  Starting VerifyNow - Fake News Detector")
    print("  Open http://127.0.0.1:5000 in your browser\n")
    app.run(debug=True, port=5000)
