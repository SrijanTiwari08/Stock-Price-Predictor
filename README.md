# Stock Price Predictor
Predicts a stock's next-day return from price and volume history, then converts it to a price.

## Files
- train_stock.py: builds features, compares Ridge and random forest, saves the model
- predict_stock.py: predicts the next close
- models/stock_model.pkl: sample model (AAPL)
- data/: put all_stocks_5yr.csv here

## Setup (Python 3.12+)
    pip install -r requirements.txt kaggle
    kaggle datasets download -d camnugent/sandp500 -p data --unzip
The Kaggle CLI needs an API token from your account settings.
If the CSV unzips into a subfolder, move it into data/.

## Run (from this folder)
    python predict_stock.py
    python train_stock.py --ticker MSFT   # overwrites the sample model

## Results (AAPL test period)
| Measure | Model | Simple baseline |
|---|---|---|
| Return MAE | 0.00925 | 0.00916 (predict no change) |
| Direction accuracy | 51.6% | 51.1% (always up) |

The model shows no useful predictive power. Use it for learning, not trading.
The sample model was trained on a public GitHub copy of the data, ending February 2018.
