import pandas as pd
import numpy as np
import random
import string
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

PROFESSIONS = ["Salaried", "Business", "Self-Employed", "Retired", "Student", "Government"]
ACCOUNT_TYPES = ["Savings", "Current", "OD", "NRE"]
BRANCHES = [f"BR{str(i).zfill(3)}" for i in range(1, 51)]

def _random_account_id():
    return "ACC" + "".join(random.choices(string.digits, k=8))

def _random_txn_id():
    return "TXN" + "".join(random.choices(string.digits, k=6))

def _random_datetime(start: datetime, end: datetime) -> datetime:
    delta = end - start
    return start + timedelta(seconds=random.randint(0, int(delta.total_seconds())))

def generate_customers(n: int = 500) -> pd.DataFrame:
    account_ids = [_random_account_id() for _ in range(n)]
    account_ids = list(set(account_ids))
    while len(account_ids) < n:
        account_ids.append(_random_account_id())
        account_ids = list(set(account_ids))
    account_ids = account_ids[:n]

    risk_choices = random.choices(
        ["Low", "Medium", "High"],
        weights=[0.60, 0.30, 0.10],
        k=n
    )

    data = {
        "account_id": account_ids,
        "age": np.random.randint(21, 71, size=n),
        "income": np.random.randint(200_000, 5_000_001, size=n),
        "profession": random.choices(PROFESSIONS, k=n),
        "account_type": random.choices(ACCOUNT_TYPES, k=n),
        "branch_id": random.choices(BRANCHES, k=n),
        "risk_profile": risk_choices,
    }
    return pd.DataFrame(data)

def _generate_normal_transactions(accounts: list, n: int = 4500) -> list:
    start = datetime(2023, 1, 1)
    end = datetime(2023, 12, 31)
    rows = []
    for _ in range(n):
        sender, receiver = random.sample(accounts, 2)
        rows.append({
            "txn_id": _random_txn_id(),
            "sender_account": sender,
            "receiver_account": receiver,
            "amount": round(random.uniform(500, 200_000), 2),
            "timestamp": _random_datetime(start, end),
            "account_type": random.choice(ACCOUNT_TYPES),
            "branch_id": random.choice(BRANCHES),
            "is_fraud": 0,
            "fraud_type": None,
        })
    return rows

def inject_circular(accounts: list, n_rings: int = 8) -> list:
    rows = []
    start = datetime(2023, 3, 1)
    end = datetime(2023, 10, 31)
    for _ in range(n_rings):
        ring_size = random.randint(3, 6)
        ring = random.sample(accounts, ring_size)
        amount = round(random.uniform(80_000, 300_000), 2)
        base_time = _random_datetime(start, end)
        for i in range(ring_size):
            sender = ring[i]
            receiver = ring[(i + 1) % ring_size]
            ts = base_time + timedelta(hours=2 * i)
            rows.append({
                "txn_id": _random_txn_id(),
                "sender_account": sender,
                "receiver_account": receiver,
                "amount": amount,
                "timestamp": ts,
                "account_type": random.choice(ACCOUNT_TYPES),
                "branch_id": random.choice(BRANCHES),
                "is_fraud": 1,
                "fraud_type": "Circular",
            })
    return rows

def inject_structuring(accounts: list, n_clusters: int = 10) -> list:
    rows = []
    start = datetime(2023, 2, 1)
    end = datetime(2023, 11, 30)
    for _ in range(n_clusters):
        sender, receiver = random.sample(accounts, 2)
        n_txns = random.randint(4, 8)
        base_time = _random_datetime(start, end)
        for j in range(n_txns):
            amount = round(random.uniform(47_000, 49_900) + random.uniform(-200, 200), 2)
            amount = max(47_000, min(49_999, amount))
            ts = base_time + timedelta(hours=6 * j)
            rows.append({
                "txn_id": _random_txn_id(),
                "sender_account": sender,
                "receiver_account": receiver,
                "amount": amount,
                "timestamp": ts,
                "account_type": random.choice(ACCOUNT_TYPES),
                "branch_id": random.choice(BRANCHES),
                "is_fraud": 1,
                "fraud_type": "Structuring",
            })
    return rows

def inject_dormant(accounts: list, n_accounts: int = 15) -> list:
    rows = []
    selected = random.sample(accounts, n_accounts)
    for acc in selected:
        other = random.choice([a for a in accounts if a != acc])
        old_ts = _random_datetime(datetime(2022, 1, 1), datetime(2022, 6, 30))
        rows.append({
            "txn_id": _random_txn_id(),
            "sender_account": other,
            "receiver_account": acc,
            "amount": round(random.uniform(1_000, 10_000), 2),
            "timestamp": old_ts,
            "account_type": random.choice(ACCOUNT_TYPES),
            "branch_id": random.choice(BRANCHES),
            "is_fraud": 0,
            "fraud_type": None,
        })
        new_ts = _random_datetime(datetime(2023, 9, 1), datetime(2023, 12, 31))
        activating_amount = round(random.uniform(500_000, 2_000_000), 2)
        other2 = random.choice([a for a in accounts if a != acc])
        rows.append({
            "txn_id": _random_txn_id(),
            "sender_account": other2,
            "receiver_account": acc,
            "amount": activating_amount,
            "timestamp": new_ts,
            "account_type": random.choice(ACCOUNT_TYPES),
            "branch_id": random.choice(BRANCHES),
            "is_fraud": 1,
            "fraud_type": "DormantActivation",
        })
    return rows

def generate_all_data(n_customers: int = 500):
    customers_df = generate_customers(n_customers)
    accounts = customers_df["account_id"].tolist()
    normal = _generate_normal_transactions(accounts, n=4500)
    circular = inject_circular(accounts, n_rings=8)
    structuring = inject_structuring(accounts, n_clusters=10)
    dormant = inject_dormant(accounts, n_accounts=15)
    all_rows = normal + circular + structuring + dormant
    random.shuffle(all_rows)
    txn_df = pd.DataFrame(all_rows)
    txn_df["timestamp"] = pd.to_datetime(txn_df["timestamp"])
    txn_df = txn_df.reset_index(drop=True)
    txn_df["txn_id"] = [_random_txn_id() for _ in range(len(txn_df))]
    return customers_df, txn_df