# 📈 Microsoft Stock Price Forecasting: BiLSTM vs Transformer

Deep Learning assignment (MSc Data Science and Business Analytics, Asia Pacific University).

I compared a **Bidirectional LSTM** and a **Transformer encoder**, each with Reversible Instance Normalisation (RevIN), for next-day forecasting of Microsoft's closing price, across 10 hyperparameter configurations. I then tested both against a naive baseline, and the result is the main lesson of the project.

![Best BiLSTM vs best Transformer on the test set](images/test_predictions.png)

---

## Key results

Test period: 1,186 trading days (the last 30% of 2010 to 2026 data, split by time).

| Model | MAE | RMSE | R² | MAPE |
|---|---|---|---|---|
| **Naive baseline** (tomorrow = today, no model) | **$4.08** | **$5.66** | **0.9956** | **1.20%** |
| Best BiLSTM (128 units, dropout 0.3) | $5.27 | $7.19 | 0.9929 | 1.55% |
| Best Transformer (d_model 64, 1 layer) | $9.67 | $13.35 | 0.9755 | 2.87% |

**What this shows:**
- Both models reach R² above 0.97, but so does a guess that needs no model at all. R² on raw price levels mostly measures how close tomorrow's price is to today's.
- Neither model beats the naive baseline, which is what the efficient market hypothesis would predict for daily prices.
- The BiLSTM was stable across all 5 configurations (R² 0.9915 to 0.9929), while the Transformer varied a lot (0.900 to 0.976), so it was much more sensitive to hyperparameters on this dataset size.
- RevIN let both models predict prices far above anything seen in training (training prices topped out near $261, test prices reached $540).

---

## Approach

1. **Data:** 10,076 daily OHLCV records (1986 to 2026); the most recent 4,000 trading days used to keep the price scale consistent.
2. **Features:** 14 inputs, including SMA 7/21/50, EMA 21, RSI, MACD, daily and log returns, and price range.
3. **Preprocessing:** 70/30 time-based split, MinMaxScaler fitted on training data only, 60-day input windows.
4. **Models:** BiLSTM + RevIN and Transformer encoder + RevIN (learnable positional embedding, multi-head self-attention), 5 configurations each, with early stopping and learning-rate scheduling on a validation split taken from training data.
5. **Evaluation:** MAE, RMSE, R², MAPE, and a naive random-walk baseline on the same test period.

## Next steps

- Predict returns or price direction instead of price level, where beating the baseline is a fairer test
- Walk-forward validation across different market periods
- Add outside signals such as news sentiment or macroeconomic data

## Repository structure

```
msft-stock-forecasting/
├── README.md
├── data/
│   └── Microsoft_stock_data.csv
├── images/
└── notebooks/
    └── microsoft_stock_forecasting.ipynb
```

## Tech stack

Python · TensorFlow / Keras · scikit-learn · pandas · NumPy · Matplotlib · Seaborn

## Data

[Microsoft Stock Price History](https://www.kaggle.com/datasets/adilshamim8/microsoft-stock-price-history) by A. Shamim on Kaggle.
