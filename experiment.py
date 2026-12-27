"""Simulate bookings and estimate the difference between two conversion rates."""

import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

DAY = 86400
MIN_EFFECT = 0.01
QUERY = Path(__file__).with_name("conversions.sql").read_text(encoding="utf-8")


def simulate(n=30000, seed=42):
    rng = np.random.default_rng(seed)
    users = np.arange(n)
    variant = rng.choice(["A", "B"], n)
    start = rng.integers(0, 14 * DAY, n)
    assigned = pd.DataFrame(
        {"user_id": users, "variant": variant, "assigned_at": start}
    )
    hit = rng.random(n) < np.where(variant == "A", 0.10, 0.112)
    first = pd.DataFrame(
        {
            "user_id": users[hit],
            "booked_at": start[hit] + rng.integers(0, 7 * DAY, hit.sum()),
        }
    )
    repeats = first.iloc[::8].copy()
    repeats["booked_at"] += 3600
    late = pd.DataFrame({"user_id": users[::20], "booked_at": start[::20] + 8 * DAY})
    return assigned, pd.concat([first, repeats, late], ignore_index=True)


def conversions(assigned, bookings, as_of):
    if assigned.isna().any().any() or bookings.isna().any().any():
        raise ValueError("Missing event data")
    if assigned.user_id.duplicated().any() or set(assigned.variant) != {"A", "B"}:
        raise ValueError("Expected one assignment per user and two groups")
    if assigned.assigned_at.max() + 7 * DAY > as_of:
        raise ValueError("Incomplete follow-up")
    with sqlite3.connect(":memory:") as db:
        assigned.to_sql("assignments", db, index=False)
        bookings.to_sql("bookings", db, index=False)
        return pd.read_sql_query(QUERY, db)


def sample_size(base=0.10, delta=MIN_EFFECT, power=0.80):
    p = base + delta / 2
    null_sd = np.sqrt(2 * p * (1 - p))
    alt_sd = np.sqrt(base * (1 - base) + (base + delta) * (1 - base - delta))
    return int(
        np.ceil(((norm.ppf(0.975) * null_sd + norm.ppf(power) * alt_sd) / delta) ** 2)
    )


def estimate(users):
    table = (
        users.groupby("variant").converted.agg(["sum", "size", "mean"]).loc[["A", "B"]]
    )
    n = table["size"].to_numpy()
    srm = binomtest(n[0], sum(n), 0.5).pvalue
    if srm < 0.01:
        raise ValueError("Traffic split inconsistent with 50/50")
    if (table["sum"] < 10).any() or (table["size"] - table["sum"] < 10).any():
        raise ValueError("Too few successes or failures for normal approximation")
    rates = table["mean"].to_numpy()
    diff = rates[1] - rates[0]
    pooled = table["sum"].sum() / sum(n)
    z = diff / np.sqrt(pooled * (1 - pooled) * sum(1 / n))
    width = norm.ppf(0.975) * np.sqrt(sum(rates * (1 - rates) / n))
    return table, {
        "diff": diff,
        "low": diff - width,
        "high": diff + width,
        "p_value": 2 * norm.sf(abs(z)),
        "srm": srm,
    }


def main():
    out = Path("out")
    out.mkdir(exist_ok=True)
    assigned, bookings = simulate()
    users = conversions(assigned, bookings, 21 * DAY)
    table, r = estimate(users)
    print("Target per group:", sample_size())
    print(table, r)
    table.to_csv(out / "groups.csv")
    pd.DataFrame([r]).to_csv(out / "effect.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 2.4), layout="constrained")
    ax.axvline(0, color="grey", lw=1)
    ax.axvline(MIN_EFFECT * 100, color="#c44c2d", ls="--", label="Порог внедрения")
    ax.errorbar(
        r["diff"] * 100,
        0,
        xerr=100 * (r["high"] - r["diff"]),
        fmt="o",
        capsize=7,
        color="#035988",
        lw=2,
    )
    ax.set(
        yticks=[],
        xlabel="Изменение конверсии B − A, п.п.",
        title="Запись за 7 дней  /  95% доверительный интервал",
    )
    ax.legend(loc="upper left", frameon=False)
    ax.margins(x=0.12)
    fig.savefig(out / "effect.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
