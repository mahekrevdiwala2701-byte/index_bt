# Index BT

Multi-asset index and portfolio backtesting application built with Streamlit.

## Project structure

```text
Index_bt/
├── .streamlit/
│   └── config.toml      # Dual-mode theme and UI defaults
├── .venv/               # Local Python virtual environment
├── src/
│   ├── __init__.py
│   ├── backtester.py    # Portfolio simulation & performance metrics
│   └── data_loader.py   # CSV discovery/parsing and sample data fallback
├── .gitignore
├── app.py               # Streamlit application entry point
├── README.md
└── requirements.txt
```

## Setup

Activate the virtual environment and install dependencies if needed:

```powershell
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

## Running the app

```powershell
streamlit run app.py
```

## Using your own CSV data

Place one or more CSV files in the project root (for example `largeCap_data.csv`, `midcap_data.csv`, `smallcap_data.csv`, `gold_historical_data.csv`). Each CSV should contain:
- A date column (e.g., `Date`, `Timestamp`, or the first column)
- A price column (e.g., `Close`, `Adj Close`, `Price`, `Value`, or the first numeric column)

When no CSV files are present in the project root, the app loads built-in sample series automatically.
