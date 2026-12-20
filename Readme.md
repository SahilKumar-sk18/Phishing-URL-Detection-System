# 🔐 Phishing URL Detection System

An AI-powered web application that detects potentially phishing URLs using Machine Learning. Users can enter a website URL and receive a prediction with probability scores.

## 🚀 Project Overview

Phishing attacks use deceptive URLs to trick users into sharing sensitive information. This project uses a Machine Learning classification model to analyze URL patterns and identify potentially suspicious websites.

The application provides a simple web interface built with Flask, allowing users to scan URLs and view their analysis results.

## ✨ Features

- **URL Detection:** Classifies URLs as Legitimate or Phishing.
- **Machine Learning:** Uses character-level TF-IDF and SGD Classifier.
- **Probability Scores:** Displays legitimate and phishing prediction probabilities.
- **Interactive Dashboard:** Displays total scans, phishing detections, and legitimate URLs.
- **Scanning Animation:** Provides visual feedback during URL analysis.
- **Scan History:** Stores previous scans using SQLite.
- **Clear History:** Allows users to delete stored scan records.
- **Responsive UI:** Dark-themed interface with probability visualization.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Feature Extraction | TfidfVectorizer, tldextract |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Database | SQLite |
| Model Storage | Joblib |

## 🤖 Machine Learning Model

The project uses a character-level TF-IDF vectorizer combined with an SGD Classifier.

### URL Features

- URL length
- Domain length
- Number of dots and hyphens
- Number of digits
- Special characters
- IP address detection
- URL shortening service detection
- Suspicious keyword detection
- Subdomain count
- Registered domain length
- Path and query length

### Model Evaluation

The model was evaluated using a domain-grouped train/test split to measure performance on previously unseen domains.

| Metric | Result |
|---|---:|
| Accuracy | 95.58% |
| ROC-AUC | 0.9871 |
| False Positive Rate | 2.8% |
| False Negative Rate | 10.0% |
| Legitimate Recall | 97% |
| Phishing Recall | 90% |

These are results from the held-out evaluation dataset, not a guarantee of real-world detection performance.

## 📁 Project Structure

```text
Phishing-URL-Detection/
│
├── app.py
├── feature_extraction.py
├── train_model.py
├── predict_url.py
├── requirements.txt
├── .gitignore
├── README.md
│
├── dataset/
│   ├── cleaned_urls.csv
│   └── features_urls.csv
│
├── models/
│   └── phishing_model.pkl
│
├── templates/
│   └── index.html
│
└── static/
    └── style.css
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/SahilKumar-sk18/Phishing-URL-Detection-System
```

### 2. Navigate to the project directory

```bash
cd Phishing-URL-Detection
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
python app.py
```

### 7. Open in your browser

```text
http://127.0.0.1:5000/
```

## 🧪 Example Testing

**Legitimate URL examples:**

- https://www.google.com
- https://www.wikipedia.org
- https://www.microsoft.com

**Synthetic phishing-like test example:**

```text
http://paypal-login-verify.example.com/account
```

These are illustrative test inputs, not verified live malicious websites.

## 🔮 Future Improvements

- Real-time threat intelligence integration.
- URL reputation checking.
- More advanced machine learning models.
- User authentication and individual scan history.
- Cloud deployment.
- Improved model explainability.

## ⚠️ Disclaimer

This project is developed for educational and cybersecurity research purposes. Machine Learning predictions are not guarantees that a website is safe or malicious. Always verify suspicious links using trusted security tools.

## 👨‍💻 Author

**Sahil Kumar**

B.Tech – Cyber Security

GitHub: https://github.com/SahilKumar-sk18

LinkedIn: https://www.linkedin.com/in/sahil-kumar-b165b2448/

---

⭐ If you find this project useful, consider giving the repository a star!

## Project Screenshots

### 1. Application Dashboard
![Dashboard](screenshots/dashboard.png)

### 2. Legitimate URL Detection
![Legitimate URL Result](screenshots/legitimate-result.png)

### 3. Phishing URL Detection
![Phishing URL Result](screenshots/phishing-result.png)