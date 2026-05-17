# 📈 Stock Price Predictor (LSTM & Machine Learning)

An advanced Financial Data Science project that predicts stock and market trends using deep learning algorithms (LSTM) and historical market metadata.

---

## 📌 Project Overview
Predicting financial markets requires dealing with high volatility and sequential data. This project utilizes Long Short-Term Memory (LSTM) networks to analyze historical stock data (including TCS, WIPRO, TECHM, TITAN, and more) to forecast future price movements. It incorporates technical data processing to assist in algorithmic analysis.

## 🛠️ Tech Stack & Advanced Tools
* **Language:** Python 3.12
* **Deep Learning & ML:** TensorFlow/Keras (LSTM Model), Scikit-Learn
* **Data Processing:** Pandas, NumPy
* **Serialization:** Pickle (`stock_model.pkl`), H5 Format (`lstm_model.h5`)

## 📁 Key Repository Files
* `main.py` & `stock_market.py`: Scripts handling data pipeline, feature engineering, and model inference.
* `lstm_model.h5`: Pre-trained weights for the Deep Learning LSTM sequential network.
* `stock_model.pkl`: Serialized machine learning pipeline state.
* `*.csv` files: Historical price datasets for top Indian equities (TCS, WIPRO, VEDL, ZEEL, etc.).

---

## 🏃‍♂️ How to Run Locally

1. Clone this repository:
```bash
git clone [https://github.com/JaskaranSingh17bus/Stock-Price-Predictor.git](https://github.com/JaskaranSingh17bus/Stock-Price-Predictor.git)
pip install pandas numpy tensorflow scikit-learn
python main.py
