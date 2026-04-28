# Fake News Detection Project

This project trains a machine learning model to classify news text as **Fake** or **True**, serves it through a **Flask API**, and provides a simple **frontend UI**.

## Project Structure

```text
Capstone_Project/
├── True.csv
├── Fake.csv
├── models/
│   └── fake_news_model.joblib            # Generated after training
├── backend/
│   ├── train_model.py                    # Train and save model
│   └── app.py                            # Flask backend API
├── frontend/
│   ├── index.html                        # UI
│   ├── style.css                         # Styling
│   └── script.js                         # API integration
├── requirements.txt
└── README.md
```

## 1) Setup

From the project root:

```bash
python -m venv .venv
```

Activate virtual environment:

- Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 2) Train Model

```bash
python backend/train_model.py --true_csv True.csv --fake_csv Fake.csv --output_model models/fake_news_model.joblib
```

This creates:

- `models/fake_news_model.joblib`

## 3) Run Flask Backend

```bash
python backend/app.py
```

Backend runs on:

- `http://127.0.0.1:5000`
- Prediction endpoint: `POST /predict`

Request body example:

```json
{
  "text": "Your news text here"
}
```

## 4) Run Frontend

Open `frontend/index.html` directly in browser.

Or run a local static server:

```bash
python -m http.server 5500 -d frontend
```

Then open:

- `http://127.0.0.1:5500`

## Notes

- If your CSV names are different (for example `false.csv`), pass the correct path to `--fake_csv`.
- The model expects a `text` column in both CSV files.
