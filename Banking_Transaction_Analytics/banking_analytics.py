"""
Banking Transaction Analytics
Install:  pip install pandas numpy matplotlib
Run:      python banking_analytics.py
          python banking_analytics.py my_data.csv   (use your own data)

CSV columns: transaction_id, date, account_id, type, category, amount, city
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

COLUMNS = ["transaction_id", "date", "account_id", "type", "category", "amount", "city"]


# 1. Create sample data
def generate_data(n=1000, seed=42):
    rng = np.random.default_rng(seed)
    types = rng.choice(["Deposit", "Withdrawal"], n, p=[0.4, 0.6])
    spend = ["Food", "Shopping", "Bills", "Travel", "ATM"]
    income = ["Salary", "Transfer In", "Refund"]
    category = [rng.choice(income if t == "Deposit" else spend) for t in types]

    df = pd.DataFrame({
        "transaction_id": [f"T{i:05d}" for i in range(1, n + 1)],
        "date": pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 334, n), unit="D"),
        "account_id": [f"ACC{a}" for a in rng.integers(1001, 1021, n)],
        "type": types,
        "category": category,
        "amount": rng.lognormal(8, 0.8, n).round(2),
        "city": rng.choice(["Hyderabad", "Mumbai", "Delhi", "Bengaluru", "Chennai"], n),
    })
    # Add a few unusually large transactions
    df.loc[rng.choice(n, 10, replace=False), "amount"] *= 15
    return df.sort_values("date")


# 2. Load and clean data
def load_data(path):
    df = pd.read_csv(path)
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        sys.exit(f"Missing columns: {', '.join(sorted(missing))}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["type"] = df["type"].str.strip().str.title()
    df = df.dropna(subset=["date", "amount", "account_id"])
    df = df.drop_duplicates(subset="transaction_id")
    return df[df["type"].isin(["Deposit", "Withdrawal"]) & (df["amount"] > 0)]


# 3. Analysis
def analyse(df):
    deposits = df.loc[df["type"] == "Deposit", "amount"].sum()
    withdrawals = df.loc[df["type"] == "Withdrawal", "amount"].sum()

    monthly = (df.pivot_table(index=df["date"].dt.to_period("M"), columns="type",
                              values="amount", aggfunc="sum", fill_value=0)
                 .reindex(columns=["Deposit", "Withdrawal"], fill_value=0))

    spending = (df[df["type"] == "Withdrawal"]
                .groupby("category")["amount"].sum()
                .sort_values(ascending=False))

    top_accounts = df.groupby("account_id")["amount"].sum().nlargest(5)

    # Flag amounts far above normal for that transaction type (IQR rule)
    q1 = df.groupby("type")["amount"].transform("quantile", 0.25)
    q3 = df.groupby("type")["amount"].transform("quantile", 0.75)
    unusual = df[df["amount"] > q3 + 3 * (q3 - q1)].sort_values("amount", ascending=False)

    print("=" * 50, "\nBANKING TRANSACTION ANALYTICS\n" + "=" * 50)
    print(f"Total transactions : {len(df)}")
    print(f"Total accounts     : {df['account_id'].nunique()}")
    print(f"Total deposits     : Rs. {deposits:,.2f}")
    print(f"Total withdrawals  : Rs. {withdrawals:,.2f}")
    print(f"Net cash flow      : Rs. {deposits - withdrawals:,.2f}")
    print("\n--- Monthly summary ---\n", monthly.round(2))
    print("\n--- Spending by category ---\n", spending.round(2))
    print("\n--- Top 5 accounts by transaction value ---\n", top_accounts.round(2))
    print(f"\n--- Unusual transactions ({len(unusual)}) ---")
    print(unusual[["transaction_id", "account_id", "type", "amount"]].head(10).to_string(index=False))

    unusual.to_csv("unusual_transactions.csv", index=False)
    return monthly, spending


# 4. Charts
def make_charts(monthly, spending):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    monthly.plot(kind="bar", ax=axes[0], title="Monthly Deposits vs Withdrawals")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Amount (Rs.)")
    spending.plot(kind="bar", ax=axes[1], title="Spending by Category", color="teal")
    axes[1].set_xlabel("Category")
    plt.tight_layout()
    plt.savefig("banking_charts.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        data = load_data(sys.argv[1])
    else:
        generate_data().to_csv("transactions.csv", index=False)
        data = load_data("transactions.csv")
    if data.empty:
        sys.exit("No valid transactions found.")
    make_charts(*analyse(data))
