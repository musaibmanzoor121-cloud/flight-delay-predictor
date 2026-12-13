# Windows Commands (No `make` Required)

Run these commands in order from the repository root (`C:\flight-delay-predictor`):

## 1. Install Package & Dev Dependencies
```powershell
python -m pip install -e ".[dev]"
```

## 2. Run Linter & Tests
```powershell
python -m ruff check .
python -m pytest -v
```

## 3. Ingest BTS Data
- **Sample (3 months: 2023-01 .. 2023-03)**:
```powershell
python -m flightdelay.ingest --start 2023-01 --end 2023-03
```
- **Full (2023-01 .. 2024-12)**:
```powershell
python -m flightdelay.ingest --start 2023-01 --end 2024-12
```

## 4. Build Pre-Departure Features & Lookups
- **Sample**:
```powershell
python -m flightdelay.features --config sample
```
- **Full (`default`)**:
```powershell
python -m flightdelay.features --config default
```

## 5. Train, Calibrate, Evaluate & Generate Model Card
- **Sample**:
```powershell
python -m flightdelay.train --config sample
```
- **Full (`default`)**:
```powershell
python -m flightdelay.train --config default
```

## 6. Serve API
```powershell
python -m uvicorn api.main:app --port 7860
```
