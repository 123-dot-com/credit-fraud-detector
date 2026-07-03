import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import os
import json

DATA_DIR = "data"
OUTPUT_DIR = "output"
CONTAMINATION = 0.01 



def load_and_join():
    card_holder = pd.read_csv(os.path.join(DATA_DIR, "card_holder.csv"))
    # Card numbers are large 16-digit integers -- read as strings to avoid
    # floating-point precision loss (which silently breaks the join).
    credit_card = pd.read_csv(os.path.join(DATA_DIR, "credit_card.csv"), dtype={"card": str})
    merchant = pd.read_csv(os.path.join(DATA_DIR, "merchant.csv"))
    merchant_category = pd.read_csv(os.path.join(DATA_DIR, "merchant_category.csv"))
    transactions = pd.read_csv(os.path.join(DATA_DIR, "transactions.csv"), dtype={"card": str})

    credit_card["card"] = credit_card["card"].str.strip()
    transactions["card"] = transactions["card"].str.strip()
    transactions["date"] = pd.to_datetime(transactions["date"], errors="coerce")

    df = transactions.merge(
        credit_card, left_on="card", right_on="card", how="left"
    )
    df = df.merge(
        card_holder, left_on="id_card_holder", right_on="id", how="left",
        suffixes=("", "_cardholder")
    )
    df = df.rename(columns={"name": "cardholder_name"})

    merchant_renamed = merchant.rename(columns={
        "id": "_merchant_id", "name": "merchant_name"
    })
    df = df.merge(
        merchant_renamed, left_on="id_merchant", right_on="_merchant_id", how="left"
    )

    merchant_category_renamed = merchant_category.rename(columns={
        "id": "_merchant_category_id", "name": "merchant_category"
    })
    df = df.merge(
        merchant_category_renamed, left_on="id_merchant_category",
        right_on="_merchant_category_id", how="left"
    )

    df = df[[
        "id", "date", "amount", "card", "id_card_holder", "cardholder_name",
        "id_merchant", "merchant_name", "merchant_category"
    ]].rename(columns={"id": "transaction_id"})

    print(f"Joined dataset: {len(df):,} transactions, "
          f"{df['card'].nunique()} cards, {df['cardholder_name'].nunique()} card holders, "
          f"{df['merchant_category'].nunique()} merchant categories")

    return df

def engineer_features(df):
    df = df.copy()
    df = df.sort_values(["card", "date"])

    df["hour_of_day"] = df["date"].dt.hour
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_night"] = df["hour_of_day"].apply(lambda h: 1 if (h >= 0 and h <= 5) else 0)

    card_stats = df.groupby("card")["amount"].agg(["mean", "std"]).reset_index()
    card_stats.columns = ["card", "card_avg_amount", "card_std_amount"]
    df = df.merge(card_stats, on="card", how="left")
    df["card_std_amount"] = df["card_std_amount"].fillna(0)
    df["amount_zscore"] = (df["amount"] - df["card_avg_amount"]) / df["card_std_amount"].replace(0, 1)
    df["amount_zscore"] = df["amount_zscore"].fillna(0)

    df["prev_txn_time"] = df.groupby("card")["date"].shift(1)
    df["seconds_since_last_txn"] = (df["date"] - df["prev_txn_time"]).dt.total_seconds()
    df["seconds_since_last_txn"] = df["seconds_since_last_txn"].fillna(
        df["seconds_since_last_txn"].median()
    )

    merchant_seen_count = df.groupby(["card", "id_merchant"]).cumcount()
    df["is_new_merchant_for_card"] = (merchant_seen_count == 0).astype(int)

    return df

def detect_fraud(df):
    numeric_features = [
        "amount", "amount_zscore", "card_avg_amount", "card_std_amount",
        "hour_of_day", "day_of_week", "is_night", "seconds_since_last_txn",
        "is_new_merchant_for_card",
    ]
    categorical_features = ["merchant_category"]

    for c in numeric_features:
        df[c] = df[c].fillna(df[c].median())

    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ])

    model = IsolationForest(
        n_estimators=200,
        contamination=CONTAMINATION,
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

    X = df[numeric_features + categorical_features]
    pipeline.fit(X)

    X_transformed = pipeline.named_steps["preprocessor"].transform(X)
    df["anomaly_score"] = pipeline.named_steps["model"].decision_function(X_transformed)
    df["flagged_as_fraud"] = (pipeline.predict(X) == -1).astype(int)

    min_s, max_s = df["anomaly_score"].min(), df["anomaly_score"].max()
    df["risk_score"] = 101 * (max_s - df["anomaly_score"]) / (max_s - min_s + 1e-9)

    return df.sort_values("risk_score", ascending=False)


def save_results(df):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    flagged = df[df["flagged_as_fraud"] == 1]
    df.to_csv(os.path.join(OUTPUT_DIR, "all_transactions_scored.csv"), index=False)
    flagged.to_csv(os.path.join(OUTPUT_DIR, "flagged_transactions.csv"), index=False)

    summary = {
        "total_transactions": int(len(df)),
        "flagged_transactions": int(len(flagged)),
        "flagged_percentage": round(100 * len(flagged) / len(df), 3) if len(df) else 0,
        "unique_cards": int(df["card"].nunique()),
        "unique_cardholders": int(df["cardholder_name"].nunique()),
        "cards_with_flagged_txns": int(flagged["card"].nunique()) if len(flagged) else 0,
    }
    with open(os.path.join(OUTPUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n===== RESULTS =====")
    print(f"Total transactions:    {summary['total_transactions']:,}")
    print(f"Flagged as suspicious: {summary['flagged_transactions']:,} "
          f"({summary['flagged_percentage']}%)")
    print(f"Cards with >=1 flagged txn: {summary['cards_with_flagged_txns']} of {summary['unique_cards']}")
    print(f"\nFull scored dataset -> {OUTPUT_DIR}/all_transactions_scored.csv")
    print(f"Flagged only         -> {OUTPUT_DIR}/flagged_transactions.csv")
    print(f"Summary stats        -> {OUTPUT_DIR}/summary.json")

    print("\nTop 15 riskiest transactions:")
    show_cols = ["transaction_id", "date", "amount", "card", "cardholder_name", "merchant_name", "merchant_category", "risk_score"]
    print(df[show_cols].head(15).to_string(index=False))


if __name__ == "__main__":
    df = load_and_join()
    df = engineer_features(df)
    df = detect_fraud(df)
    save_results(df)
