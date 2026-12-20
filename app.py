from flask import Flask, render_template, request, redirect
import pandas as pd
import joblib
import sqlite3
from datetime import datetime

from feature_extraction import extract_features, normalize_url_text

app = Flask(__name__)

# Load trained ML model
saved_data = joblib.load("models/phishing_model.pkl")

model = saved_data["model"]
feature_columns = saved_data["feature_columns"]


# Initialize scan history database
def init_db():
    conn = sqlite3.connect("scan_history.db")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS scan_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            url TEXT,
            result TEXT,
            legitimate_probability REAL,
            phishing_probability REAL,
            scan_time TEXT
        )
    """)

    conn.commit()
    conn.close()


# Save scan result
def save_scan(data):
    conn = sqlite3.connect("scan_history.db")

    conn.execute(
        """
        INSERT INTO scan_history
        (url, result, legitimate_probability,
         phishing_probability, scan_time)
        VALUES (?, ?, ?, ?, ?)
    """,
        (
            data["url"],
            data["result"],
            data["legitimate_probability"],
            data["phishing_probability"],
            datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
        ),
    )

    conn.commit()
    conn.close()


# Get recent scan history
def get_history():

    conn = sqlite3.connect("scan_history.db")
    conn.row_factory = sqlite3.Row

    history = conn.execute("""
        SELECT * FROM scan_history
        ORDER BY id DESC
        LIMIT 10
    """).fetchall()

    conn.close()
    return history


# Get dashboard statistics
def get_statistics():

    conn = sqlite3.connect("scan_history.db")

    total_scans = conn.execute("SELECT COUNT(*) FROM scan_history").fetchone()[0]

    phishing_scans = conn.execute(
        "SELECT COUNT(*) FROM scan_history WHERE result = 'PHISHING'"
    ).fetchone()[0]

    legitimate_scans = conn.execute(
        "SELECT COUNT(*) FROM scan_history WHERE result = 'LEGITIMATE'"
    ).fetchone()[0]

    conn.close()

    return {
        "total_scans": total_scans,
        "phishing_scans": phishing_scans,
        "legitimate_scans": legitimate_scans,
    }


# Create database table
init_db()


def analyze_url(url):

    normalized_url = normalize_url_text(url)

    # Extract numerical features
    features = extract_features(url)

    input_data = {"url": normalized_url}

    input_data.update(features)

    input_df = pd.DataFrame([input_data])

    input_df = input_df[["url"] + feature_columns]

    # Predict result
    prediction = model.predict(input_df)[0]

    probabilities = model.predict_proba(input_df)[0]

    probability_map = dict(zip(model.classes_, probabilities))

    legitimate_probability = round(probability_map[0] * 100, 2)

    phishing_probability = round(probability_map[1] * 100, 2)

    result = "PHISHING" if prediction == 1 else "LEGITIMATE"

    return {
        "url": url,
        "result": result,
        "legitimate_probability": legitimate_probability,
        "phishing_probability": phishing_probability,
    }


@app.route("/", methods=["GET", "POST"])
def home():

    result = None

    if request.method == "POST":

        url = request.form.get("url", "").strip()

        if url:

            try:
                result = analyze_url(url)
                save_scan(result)

            except Exception as error:
                result = {"error": str(error)}

        else:
            result = {"error": "Please enter a URL."}

    history = get_history()
    statistics = get_statistics()

    return render_template(
        "index.html", result=result, history=history, statistics=statistics
    )


# Clear scan history
@app.route("/clear-history", methods=["POST"])
def clear_history():

    conn = sqlite3.connect("scan_history.db")

    conn.execute("DELETE FROM scan_history")

    conn.commit()
    conn.close()

    return redirect("/")


if __name__ == "__main__":

    app.run(debug=True)
