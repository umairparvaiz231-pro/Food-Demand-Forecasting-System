# Food Demand Forecasting demo

This static site is the user-facing demand planning interface. Choose a fulfillment center, meal, or category to see projected orders for weeks 146–155 and download the selected forecast as CSV.

From this folder, start a local web server:

```bash
python3 -m http.server 8000 --bind 127.0.0.1
```

Open http://localhost:8000 in your browser. Stop the server with Ctrl+C.

The site uses the project's saved predictions in `forecast-data.json`.
