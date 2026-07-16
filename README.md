# Stock Price Forecasting — RNN vs. LSTM vs. GRU Comparative Study

A comparative study of RNN, LSTM, and GRU architectures for forecasting stock closing prices, evaluating how sequence length and dataset structure (single-stock vs. multi-stock) affect model performance.

## Problem

Stock prices are sequential and time-dependent — historical values influence future trends in ways conventional (non-sequential) models can't capture. This project examines how three recurrent architectures perform on this task, and how sensitive each is to sequence length and data noise.

## Data

- **Source:** NYSE historical stock price data (Kaggle)
- **Full dataset:** 850,000+ records (price, volume)
- **Working dataset:** top 7 stocks by volume → 12,334 rows, to meet assignment size constraints while keeping data quality high
- **Target:** closing price (chosen after EDA showed high correlation among price-related features)
- **Split:** sequential 70% train / 15% validation / 15% test
- Two sequence lengths tested: **50** and **100**

## Modeling Approach

Three architectures built and compared, each with two stacked recurrent layers and 0.2 dropout regularization, trained with the Adam optimizer and MSE loss:

- **RNN** — captures short-term correlations
- **LSTM** — gated memory for long-term dependencies
- **GRU** — simplified gating, also built for long-term dependencies

Evaluated using RMSE across both single-stock and multi-stock datasets.

## Results

**Multi-stock (noisy) data:**

| Model | RMSE (seq=50) | RMSE (seq=100) |
|---|---|---|
| **RNN** | **0.0347** | **0.0329** |
| LSTM | 0.0650 | 0.0621 |
| GRU | 0.0466 | 0.0446 |

**Single-stock (structured) data:**

| Model | RMSE (seq=50) | RMSE (seq=100) |
|---|---|---|
| RNN | 0.0153 | 0.0110 |
| LSTM | 0.0057 | 0.0062 |
| **GRU** | **0.0038** | **0.0045** |

**Key finding:** RNN performed best on noisy multi-stock data thanks to its simplicity and noise tolerance, while GRU achieved the lowest error on single-stock data (RMSE 0.0038 vs. RNN's 0.0153 — a 75–80% improvement), with LSTM close behind. This reflects the core architectural tradeoff: RNNs suffer from vanishing gradients on long-term dependencies, while LSTM/GRU gating mechanisms selectively retain relevant information over longer sequences.

## Business Impact

- A 75–80% RMSE improvement (RNN → GRU) on structured single-stock data represents a meaningful gain in forecasting accuracy
- Applicable to trading platforms, financial analytics tools, and investment advisory systems
- Highlights that model selection should be data-driven: noisy multi-asset settings favor simpler, more robust architectures; stable single-asset settings benefit from gated memory models

## Tech Stack

`Python` · `PyTorch` · `NumPy` · `Pandas`

## Author

Prathyusha Buduru — M.S. Analytics, Saint Louis University
[LinkedIn](https://www.linkedin.com/in/prathyushabuduru/) · [GitHub](https://github.com/Prathyushabuduru)

## References

- Kaggle. New York Stock Exchange dataset. https://www.kaggle.com/
