"""Streamlit web application for the Flight Delay Predictor."""

from __future__ import annotations

import os
import sys
from datetime import date, time, timedelta
from pathlib import Path

import streamlit as st

REPO_ROOT: Path = Path(__file__).resolve().parent
SRC_DIR: Path = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flightdelay.meta import build_meta, destinations_for  # noqa: E402
from flightdelay.predict import (  # noqa: E402
    InvalidDepartureTimeError,
    InvalidFlightDateError,
    Predictor,
    UnknownAirlineError,
    UnknownAirportError,
    UnknownRouteError,
)
from flightdelay.schemas import FlightInput, MetaResponse, PredictionOutput  # noqa: E402

st.set_page_config(
    page_title="Flight Delay Predictor",
    page_icon="✈️",
    layout="centered",
)


def _resolve_artifacts_dir() -> Path:
    """Resolve runtime artifacts directory from ARTIFACTS_DIR env var."""
    raw: str = os.getenv("ARTIFACTS_DIR", str(REPO_ROOT / "artifacts"))
    path = Path(raw)
    return path if path.is_absolute() else (REPO_ROOT / path)


@st.cache_resource
def load_predictor_cached(artifacts_dir_str: str) -> Predictor:
    """Load and cache Predictor once per Streamlit server process."""
    return Predictor.load(Path(artifacts_dir_str))


def main() -> None:
    """Render the Streamlit Flight Delay Predictor UI."""
    artifacts_dir: Path = _resolve_artifacts_dir()
    predictor: Predictor = load_predictor_cached(str(artifacts_dir))
    meta: MetaResponse = build_meta(predictor, artifacts_dir)

    st.title("Flight Delay Predictor")
    st.caption(
        "Estimate the probability of a 15+ minute US domestic arrival delay from "
        "pre-departure schedule details."
    )

    airline_labels: list[str] = [f"{a.code} - {a.name}" for a in meta.airlines]
    airline_codes: list[str] = [a.code for a in meta.airlines]
    airports: list[str] = list(meta.airports)

    default_origin_idx: int = airports.index("JFK") if "JFK" in airports else 0

    selected_airline_label: str = st.selectbox(
        "Airline",
        options=airline_labels,
        index=0,
        key="airline",
    )
    selected_airline: str = airline_codes[airline_labels.index(selected_airline_label)]

    col_orig, col_dest = st.columns(2)
    with col_orig:
        selected_origin: str = st.selectbox(
            "Origin Airport",
            options=airports,
            index=default_origin_idx,
            key="origin",
        )

    valid_dests: list[str] = destinations_for(predictor, selected_origin)
    default_dest_idx: int = valid_dests.index("LAX") if "LAX" in valid_dests else 0
    with col_dest:
        selected_dest: str = st.selectbox(
            "Destination Airport",
            options=valid_dests,
            index=default_dest_idx if valid_dests else None,
            key="dest",
        )

    today: date = date.today()
    col_date, col_time = st.columns(2)
    with col_date:
        selected_date: date = st.date_input(
            "Flight Date",
            value=today + timedelta(days=1),
            min_value=today,
            max_value=today + timedelta(days=365),
            key="flight_date",
        )
    with col_time:
        selected_time: time = st.time_input(
            "Scheduled Departure",
            value=time(18, 30),
            key="dep_time",
        )

    if st.button("Predict", type="primary", use_container_width=True):
        if not selected_dest:
            st.error("No valid destination routes are available for the selected origin.")
        elif selected_date > today + timedelta(days=365):
            st.error("Please choose a flight date within 365 days from today.")
        else:
            try:
                flight = FlightInput(
                    airline=selected_airline,
                    origin=selected_origin,
                    dest=selected_dest,
                    flight_date=selected_date,
                    scheduled_dep_time=selected_time.strftime("%H:%M"),
                )
                result: PredictionOutput = predictor.predict(flight)

                pct: int = round(result.delay_probability * 100)
                st.metric("Chance of 15+ min delay", f"{pct}%")
                st.progress(result.delay_probability)

                badge_map: dict[str, tuple[str, str]] = {
                    "low": ("✅ Low Risk", "success"),
                    "moderate": ("⚠️ Moderate Risk", "warning"),
                    "high": ("🚨 High Risk", "error"),
                }
                badge_label, badge_kind = badge_map[result.risk_level]
                if badge_kind == "success":
                    st.success(badge_label)
                elif badge_kind == "warning":
                    st.warning(badge_label)
                else:
                    st.error(badge_label)

                typical_pct: int = round(meta.base_late_rate * 100)
                st.write(f"Typical flight in our data: {typical_pct}% late")

                st.subheader("Top Contributing Factors")
                for reason in result.top_reasons:
                    arrow: str = "↑" if reason.direction == "raises" else "↓"
                    st.write(f"{arrow} {reason.text} ({reason.strength})")
            except UnknownAirlineError:
                st.error("Unknown airline code. Please choose one from the list.")
            except UnknownAirportError:
                st.error("Unknown airport code. Please choose a valid US airport.")
            except UnknownRouteError:
                st.error("No historical schedule data is available for that route.")
            except InvalidFlightDateError:
                st.error("Please choose a flight date between today and 365 days from now.")
            except InvalidDepartureTimeError:
                st.error("Please enter a valid 24-hour departure time (HH:MM).")
            except ValueError:
                st.error("Unable to score this flight. Please check your inputs.")

    with st.expander("How good is it?"):
        summary = meta.test_metrics_summary
        if summary is not None:
            lift_text: str = (
                f", flagged top 10% of flights are late about "
                f"{summary.top_decile_lift:.1f}x as often as average"
                if summary.top_decile_lift is not None
                else ""
            )
            st.write(
                f"On held-out 2024 Q4 flights ({meta.data_period or '2023-2024'}), "
                f"the model achieves ROC-AUC {summary.roc_auc:.2f}"
                f"{lift_text}, and calibration ECE {summary.ece:.3f}."
            )
        else:
            st.write("Offline evaluation metrics are not available for this artifact set.")

    st.divider()
    st.caption(
        "Estimate from 2023-2024 US schedule patterns. Not live flight data; "
        "weather and inbound aircraft delays are not included."
    )


main()
