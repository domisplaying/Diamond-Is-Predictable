# Diamond Is Predictable

A machine learning web application that predicts the market price of a diamond from its physical dimensions and 4Cs (carat, cut, color, and clarity) using a tuned **Gradient Boosting Regressor**.

**Live Demo:** [https://diamond-is-predictable.onrender.com/](https://diamond-is-predictable.onrender.com/)  
*(Hosted on Render's free tier — if the service has been idle, the first request may take ~30–50 seconds to wake up.)*

## Context

Originally built as the fourth project for Temasek Polytechnic Year 2 Semester 2 (**Machine Learning for Developers / MLDP**), combining exploratory data analysis, model selection, and a Flask web interface, and later productionized for cloud deployment on Render.

## Technologies Used

| Layer | Technologies |
| --- | --- |
| **Machine Learning & Data** | Python, scikit-learn (`GradientBoostingRegressor`), pandas, NumPy, joblib, Jupyter Notebook |
| **Web Backend** | Flask, Gunicorn (production WSGI server) |
| **Frontend** | HTML5, CSS3, Jinja2 templates |
| **Deployment & Hosting** | Render (Free-tier Web Service via `render.yaml` Blueprint) |

## How It Works

### 1. Data Preprocessing (`train.py` & `diamondPricePredictor.ipynb`)
- Loads the Kaggle diamonds dataset (`data/diamonds.csv`, 53,940 rows).
- Drops the unnamed index column, filters out invalid rows with zero physical dimensions (`x`, `y`, or `z` = 0), and removes duplicate entries (53,775 cleaned rows).
- Applies one-hot encoding to the three categorical attributes — `cut` (5 levels), `color` (7 levels), and `clarity` (8 levels) — producing **26 numeric input features** alongside `carat`, `depth`, `table`, `x`, `y`, and `z`.

### 2. Model Training & Selection
- Splits the dataset 70/30 into training and test sets (`random_state=7`).
- Compares **Gradient Boosting Regressor**, **Linear Regression**, and **Ridge Regression** in `diamondPricePredictor.ipynb`.
- Uses the best-performing tuned **Gradient Boosting Regressor** (`n_estimators=200`, `max_depth=10`, `min_samples_leaf=8`, `learning_rate=0.05`, `max_features=0.5`), achieving:
  - **Train MAE:** ~$197
  - **Test MAE:** ~$276
  - **Test RMSE:** ~$548
- Serializes the trained model to `model.pkl` with `joblib`.

### 3. Web Inference (`app.py` & `templates/index.html`)
- On startup, `app.py` loads `model.pkl` and runs a quick smoke test; if `model.pkl` is missing or incompatible with the installed `scikit-learn` version, it automatically retrains from `data/diamonds.csv`.
- Users enter a diamond's numeric measurements (`carat`, `depth`, `table`, `length`, `width`, `height`) and select `cut`, `color`, and `clarity` in the web form (`POST /predict`).
- Flask validates all inputs, builds the 26-feature NumPy vector, runs `model.predict(...)`, and renders the estimated price in USD while preserving the submitted form values.

## Deployment on Render

This project is deployed live on **Render** using Infrastructure-as-Code via [`render.yaml`](render.yaml) and [`Procfile`](Procfile):

- **Runtime:** Python `3.12.8` (Render Free Web Service)
- **Build Command:** `pip install -r requirements.txt && python train.py` — installs dependencies and trains a fresh `model.pkl` matched to the exact `scikit-learn` version in the Render container so predictions load immediately at runtime.
- **Start Command:** `gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 2 app:app` — serves the Flask app through Gunicorn with a single worker and 2 threads to stay comfortably within Render's 512 MB free-tier memory limit.
- **Continuous Deployment:** Every push to `main` automatically triggers a rebuild and redeploy on Render.

Want to deploy your own copy? Use Render's Blueprint deploy link:  
[Deploy to Render](https://render.com/deploy?repo=https://github.com/domisplaying/Diamond-Is-Predictable)

## Project Structure

```text
Diamond-Is-Predictable/
├── app.py                        # Production Flask app & /predict endpoint
├── train.py                      # Reproducible data cleaning & GBR training script
├── templates/
│   └── index.html                # Web UI form and prediction display
├── data/
│   └── diamonds.csv              # Kaggle diamonds dataset
├── model.pkl                     # Serialized GradientBoostingRegressor model
├── diamondPricePredictor.ipynb   # Original EDA, model comparison & tuning notebook
├── app.ipynb                     # Original prototype Flask notebook
├── requirements.txt              # Python dependencies (Flask, Gunicorn, scikit-learn, etc.)
├── Procfile                      # Process command for WSGI servers
└── render.yaml                   # Render Blueprint deployment configuration
```

## Running Locally

1. Clone the repository:
   ```bash
   git clone https://github.com/domisplaying/Diamond-Is-Predictable.git
   cd Diamond-Is-Predictable
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. (Optional) Retrain the model from `data/diamonds.csv`:
   ```bash
   python train.py
   ```

4. Start the Flask server:
   ```bash
   python app.py
   ```

5. Open [http://127.0.0.1:5000/](http://127.0.0.1:5000/) in your browser.

## Dataset

Sourced from [Kaggle — Diamond Price Analysis and Prediction](https://www.kaggle.com/code/divyegupta78/diamond-price-analysis-and-prediction).
