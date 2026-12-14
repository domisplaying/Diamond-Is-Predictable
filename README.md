# Diamond Is Predictable

The fourth project of Poly Year 2 Semester 2. A web application that predicts the price of diamonds using a Gradient Boosting Regressor model.

## Context

This is a school project for my MLDP (Machine Learning for Developers) module, combining data cleaning, model training, and a Flask web interface.

## Built with

- Python
- scikit-learn
- Flask
- Jupyter Notebook

## Getting started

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
   *(If `model.pkl` is missing or incompatible with your installed scikit-learn version, `app.py` will automatically retrain it on startup.)*

4. Run the web application:
   ```bash
   python app.py
   ```

5. Open the app in your browser at [http://127.0.0.1:5000/](http://127.0.0.1:5000/)

## Dataset

From [Kaggle](https://www.kaggle.com/code/divyegupta78/diamond-price-analysis-and-prediction)
