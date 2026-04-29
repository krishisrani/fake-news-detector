# Fake News Detector

A Machine Learning powered web application built with Python and Flask to detect whether a news article is Real or Fake. 
This project was built as a Final Year Student Project by **Krish Israni**.

## Features

- **Machine Learning Analysis:** Uses a Logistic Regression model trained on a dataset of over 40,000 articles using TF-IDF vectorization.
- **Dynamic NLP Explanation:** The system extracts the top verifying or fabricated keywords directly from your input text, explaining exactly *why* the AI made its decision.
- **In-Memory Tracking:** Includes a dashboard and prediction history log that caches your session's detections.
- **Simple, Responsive UI:** Clean web interface built with standard HTML, CSS, and vanilla JS. 

## Technology Stack

- **Backend:** Python 3, Flask
- **Machine Learning:** Scikit-Learn, NLTK, Pandas, NumPy
- **Frontend:** HTML5, CSS3, JavaScript
- **Server:** Gunicorn (for production deployments)

## Local Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/fake-news-detector.git
   cd "fake news detector"
   ```

2. **Install all required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the ML model (Optional if .pkl files already exist):**
   *Note: Ensure you have your `True.csv` and `Fake.csv` in your `/data` folder.*
   ```bash
   python train_model.py
   ```

4. **Run the local development server:**
   ```bash
   python app.py
   ```
   *The system gracefully falls back to an in-memory database configuration if MySQL is not setup, meaning it runs instantly right out of the box!*

5. **Open your browser:**
   Go to `http://127.0.0.1:5000`

## Deployment

This app is production-ready for platforms like Heroku or Render. 
The `.gitignore` is configured to keep large data out of the GitHub repo, and the `Procfile` is pre-configured to launch the `gunicorn` webserver. 

1. Push your repository to GitHub.
2. Link your GitHub account to Render.com -> Create New Web Service.
3. Build Command: `pip install -r requirements.txt`
4. Start Command: `gunicorn app:app`
