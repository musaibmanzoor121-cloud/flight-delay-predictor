"""Project-wide constants and leakage-column guardrails."""

TARGET_COLUMN: str = "is_late"

FILTER_ONLY_COLUMNS: frozenset[str] = frozenset(
    {
        "Cancelled",
        "Diverted",
    }
)

BANNED_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        # Departure / taxi actuals
        "DepTime",
        "DepDelay",
        "DepDelayMinutes",
        "DepDel15",
        "DepartureDelayGroups",
        "DepTimeBlk",
        "TaxiOut",
        "WheelsOff",
        # En-route / arrival actuals
        "WheelsOn",
        "TaxiIn",
        "ArrTime",
        "ArrDelay",
        "ArrDelayMinutes",
        "ArrDel15",
        "ArrivalDelayGroups",
        # Duration actuals
        "ActualElapsedTime",
        "AirTime",
        # Post-hoc status and delay causes
        "Cancelled",
        "CancellationCode",
        "Diverted",
        "CarrierDelay",
        "WeatherDelay",
        "NASDelay",
        "SecurityDelay",
        "LateAircraftDelay",
        # Target itself
        "is_late",
    }
)
