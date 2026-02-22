#!/usr/bin/env python3
# coding: utf-8

"""
Project: Stock Data Downloader
Updated: 2026-02-17
Description: Fetches historical stock data using yfinance and:
  (1) Saves plots as PNG
  (2) Displays (prints) plots in the VS Code interactive window / pop-up backend
  (3) Builds multi-ticker weekly price DataFrame (SBUX, WMT, ORCL, HD)
  (4) Saves a histogram of HD weekly returns (2000–2020) as PNG and displays it
"""

import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf

# --- CONFIGURATION ---
TICKER_SYMBOL = "AAPL"  # e.g., "TSLA", "BTC-USD"
START_DATE = "2023-01-01"
END_DATE = datetime.datetime.now().strftime("%Y-%m-%d")


def download_data(ticker_symbol: str, start: str, end: str) -> pd.DataFrame:
    print(f"--- Fetching data for {ticker_symbol} ---")

    data = yf.download(
        tickers=ticker_symbol,
        start=start,
        end=end,
        progress=False,
        auto_adjust=True,   # Close becomes adjusted close
        threads=True,
        group_by="column",
    )

    # Flatten MultiIndex if necessary (robust to either ordering)
    if isinstance(data.columns, pd.MultiIndex):
        if "Close" in data.columns.get_level_values(0):
            data.columns = data.columns.get_level_values(0)
        elif "Close" in data.columns.get_level_values(1):
            data.columns = data.columns.get_level_values(1)
        else:
            data.columns = ["_".join(map(str, c)) for c in data.columns.to_list()]

    return data


def get_ticker_info(ticker_symbol: str):
    t = yf.Ticker(ticker_symbol)

    # Try fast_info first (often more reliable/faster)
    try:
        fi = getattr(t, "fast_info", None)
        if fi:
            px = fi.get("lastPrice") or fi.get("last_price") or fi.get("last")
            print(f"Current Price of {ticker_symbol}: {px}")
            return {"fast_info": dict(fi)}
    except Exception:
        pass

    # Fall back to info
    try:
        info = t.info
        px = info.get("currentPrice") or info.get("regularMarketPrice") or "N/A"
        print(f"Current Price of {ticker_symbol}: {px}")
        return info
    except Exception as e:
        print(f"Metadata fetch failed: {e}")
        return None


def show_and_save(fig, filepath: Path):
    """
    Save the figure as PNG and display it in VS Code / desktop backend.
    """
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    print(f"Saved plot: {filepath.resolve()}")
    fig.show()  # show in VS Code interactive / GUI backend
    plt.pause(0.001)  # helps some backends render reliably


def main():
    # Output folder
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    # 1) Download Historical Data
    df = download_data(TICKER_SYMBOL, START_DATE, END_DATE)

    if df.empty:
        print("No data found. Check the ticker symbol or your internet connection.")
        return

    print("\nData Head (Updated Format):")
    print(df.head())

    if "Close" not in df.columns:
        raise KeyError(f"'Close' not found. Columns: {df.columns.tolist()}")

    # 2) Plot 1: Price History
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(df.index, df["Close"], label="Close (auto-adjusted)")
    ax1.set_title(f"{TICKER_SYMBOL} Price History ({START_DATE} to {END_DATE})")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Price")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.7)

    history_path = output_dir / f"{TICKER_SYMBOL}_history.png"
    show_and_save(fig1, history_path)

    # 3) Plot 2: Normalized Price Plot (Base = 100)
    normalized = df["Close"] / df["Close"].iloc[0] * 100

    fig2, ax2 = plt.subplots(figsize=(15, 6))
    ax2.plot(normalized.index, normalized, label="Normalized Price (Base=100)")
    ax2.set_title(f"{TICKER_SYMBOL} Normalized Performance ({START_DATE} to {END_DATE})")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Index (Base = 100)")
    ax2.legend()
    ax2.grid(True)

    normalized_path = output_dir / f"{TICKER_SYMBOL}_normalized.png"
    show_and_save(fig2, normalized_path)

    # 4) Multi-Ticker Weekly Data (2000–2020)
    tickers = ["SBUX", "WMT", "ORCL", "HD"]
    weekly_data = pd.DataFrame()

    print("\n--- Downloading Weekly Data for Multiple Tickers (2000–2020) ---")

    for tkr in tickers:
        data_w = yf.download(
            tkr,
            start="2000-01-01",
            end="2020-12-31",
            interval="1wk",
            auto_adjust=True,   # Close becomes adjusted
            progress=False,
            threads=True,
            group_by="column",
        )

        if data_w.empty:
            print(f"No weekly data for {tkr}")
            continue

        # Flatten if needed
        if isinstance(data_w.columns, pd.MultiIndex):
            if "Close" in data_w.columns.get_level_values(0):
                data_w.columns = data_w.columns.get_level_values(0)
            elif "Close" in data_w.columns.get_level_values(1):
                data_w.columns = data_w.columns.get_level_values(1)
            else:
                data_w.columns = ["_".join(map(str, c)) for c in data_w.columns.to_list()]

        if "Close" not in data_w.columns:
            print(f"'Close' not found for {tkr}. Columns: {data_w.columns.tolist()}")
            continue

        weekly_data[tkr] = data_w["Close"]

    if weekly_data.empty:
        print("Weekly multi-ticker dataset is empty; skipping histogram.")
    else:
        print("\nWeekly Data Head:")
        print(weekly_data.head())

        # Save weekly prices to CSV (helpful for research workflows)
        weekly_csv_path = output_dir / "weekly_prices_2000_2020.csv"
        weekly_data.to_csv(weekly_csv_path)
        print(f"\nWeekly prices CSV saved to: {weekly_csv_path.resolve()}")

        # 5) Plot 3: Histogram of HD Weekly Returns
        if "HD" in weekly_data.columns:
            hd_returns = weekly_data["HD"].pct_change().dropna()

            fig3, ax3 = plt.subplots(figsize=(10, 6))
            ax3.hist(hd_returns, bins=50, alpha=0.9)
            ax3.set_title("HD Weekly Return Distribution (2000–2020)")
            ax3.set_xlabel("Weekly Return")
            ax3.set_ylabel("Frequency")
            ax3.grid(True)

            hist_path = output_dir / "HD_weekly_return_histogram.png"
            show_and_save(fig3, hist_path)
        else:
            print("HD data not available for histogram.")

    # Optional metadata (prints current price)
    get_ticker_info(TICKER_SYMBOL)

    # Keep windows open if running as a script outside interactive mode
    plt.show()


if __name__ == "__main__":
    main()
