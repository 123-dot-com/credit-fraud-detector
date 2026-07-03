# Credit Card Fraud Detection

An unsupervised anomaly-detection pipeline that flags suspicious credit card transactions.

## How it works

1. **Joins your data.** Reads and combines 5 CSV files into one
   transaction-level table:
   - `transactions.csv` - the core transaction records
   - `credit_card.csv` - maps card numbers to card holders
   - `card_holder.csv` - card holder names
   - `merchant.csv` - merchant names
   - `merchant_category.csv` - merchant category labels

2. **Engineers behavioral features** per transaction:
   | Feature | What it captures |
   |---|---|
   | `amount_zscore` | How unusual this amount is *for this specific card* (vs. that card's own average/spread) |
   | `hour_of_day`, `day_of_week`, `is_night` | Time-based patterns |
   | `seconds_since_last_txn` | Transaction velocity - rapid back-to-back charges on the same card |
   | `is_new_merchant_for_card` | First-time use of a merchant on that card |
   | `merchant_category` | The kind of merchant |

3. **Runs Isolation Forest** (`scikit-learn`) - an unsupervised model that isolates unusual transactions by repeatedly splitting the data on random features. Transactions that take very few splits to isolate are the most anomalous. This approach doesn't require any fraud/not-fraud labels, since it just learns what "normal" looks like statistically.
   
4. **Scores and flags transactions.** Each transaction gets a `risk_score` (0–100, higher = riskier) and a `flagged_as_fraud` label based on the `CONTAMINATION` setting (the assumed % of transactions that are fraudulent).

## Requirements

```bash
pip install pandas numpy scikit-learn
```

## Setup

Place these 5 files in a `data/` folder next to the script:
- `card_holder.csv` - columns: `id`, `name`
- `credit_card.csv` - columns: `card`, `id_card_holder`
- `merchant.csv` - columns: `id`, `name`, `id_merchant_category`
- `merchant_category.csv` - columns: `id`, `name`
- `transactions.csv` - columns: `id`, `date`, `amount`, `card`, `id_merchant`

## Usage

```bash
python fraud_detection.py
```

## Configuration

Edit these constants at the top of the script:

- `DATA_DIR` - folder containing the 5 input CSVs (default: `data`)
- `OUTPUT_DIR` - folder to write results to (default: `output`)
- `CONTAMINATION` - assumed fraction of transactions that are fraudulent (default: `0.01`, i.e. 1%).

## Output

Written to `output/`:

- **`all_transactions_scored.csv`** - every transaction with its
  `anomaly_score`, `risk_score`, and `flagged_as_fraud` label
- **`flagged_transactions.csv`** - just the transactions flagged as
  suspicious
- **`summary.json`** - quick stats: total transactions, number flagged, percentage flagged, unique cards/cardholders, cards with at least one flagged transaction

The console output also prints a summary and the top 15 riskiest
transactions with cardholder and merchant names for quick review.
