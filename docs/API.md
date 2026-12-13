# REST API Reference — Flight Delay Predictor

Start the server locally on port `7860`:
```powershell
python -m uvicorn api.main:app --port 7860
```

## `GET /health`
```powershell
curl.exe -s http://127.0.0.1:7860/health
```
```json
{
  "status": "ok",
  "model_trained_at": "2026-12-13T12:34:56+00:00",
  "n_training_rows": 1019943
}
```

## `GET /meta`
```powershell
curl.exe -s http://127.0.0.1:7860/meta
```
```json
{
  "airlines": [{"code": "AA", "name": "American Airlines"}, ...],
  "airports": ["ABE", "ABI", ...],
  "base_late_rate": 0.2056,
  "test_metrics_summary": {"roc_auc": 0.6278, "ece": 0.0731},
  "data_period": "2023-01-01 to 2023-03-31"
}
```

## `GET /destinations/{origin}`
```powershell
curl.exe -s http://127.0.0.1:7860/destinations/JFK
```
Returns a sorted JSON array of valid destination IATA airport codes for `origin`.

## `POST /predict`
```powershell
curl.exe -s -X POST http://127.0.0.1:7860/predict `
  -H "Content-Type: application/json" `
  -d "{\"airline\":\"AA\",\"origin\":\"JFK\",\"dest\":\"LAX\",\"flight_date\":\"2026-12-20\",\"scheduled_dep_time\":\"18:30\"}"
```
```json
{
  "delay_probability": 0.247553,
  "risk_level": "moderate",
  "top_reasons": [
    {
      "theme": "season_and_holidays",
      "text": "Flying on a weekend in December favors on-time arrival",
      "direction": "lowers",
      "strength": "large"
    },
    {
      "theme": "time_of_day",
      "text": "Evening departures from JFK tend to run late",
      "direction": "raises",
      "strength": "moderate"
    },
    {
      "theme": "route_and_airports",
      "text": "Flights on the JFK to LAX route experience more delays",
      "direction": "raises",
      "strength": "moderate"
    }
  ]
}
```

### Error Responses (`422 Unprocessable Entity`)
```json
{
  "detail": {
    "code": "UNKNOWN_AIRLINE | UNKNOWN_AIRPORT | UNKNOWN_ROUTE | INVALID_DATE | INVALID_TIME",
    "message": "Human-readable error description"
  }
}
```
