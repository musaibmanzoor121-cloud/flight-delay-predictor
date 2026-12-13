"use strict";

const MAJOR_AIRPORT_CITIES = {
  ATL: "Atlanta, GA",
  ANC: "Anchorage, AK",
  AUS: "Austin, TX",
  BNA: "Nashville, TN",
  BOS: "Boston, MA",
  BWI: "Baltimore, MD",
  CLE: "Cleveland, OH",
  CLT: "Charlotte, NC",
  CMH: "Columbus, OH",
  CVG: "Cincinnati, OH",
  DAL: "Dallas Love Field, TX",
  DCA: "Washington Reagan, DC",
  DEN: "Denver, CO",
  DFW: "Dallas/Fort Worth, TX",
  DTW: "Detroit, MI",
  EWR: "Newark, NJ",
  FLL: "Fort Lauderdale, FL",
  HNL: "Honolulu, HI",
  HOU: "Houston Hobby, TX",
  IAD: "Washington Dulles, DC",
  IAH: "Houston Intercontinental, TX",
  IND: "Indianapolis, IN",
  JAX: "Jacksonville, FL",
  JFK: "New York JFK, NY",
  LAS: "Las Vegas, NV",
  LAX: "Los Angeles, CA",
  LGA: "New York LaGuardia, NY",
  MCI: "Kansas City, MO",
  MCO: "Orlando, FL",
  MDW: "Chicago Midway, IL",
  MIA: "Miami, FL",
  MKE: "Milwaukee, WI",
  MSP: "Minneapolis/St. Paul, MN",
  MSY: "New Orleans, LA",
  OAK: "Oakland, CA",
  OGG: "Kahului, HI",
  ONT: "Ontario, CA",
  ORD: "Chicago O'Hare, IL",
  PDX: "Portland, OR",
  PHL: "Philadelphia, PA",
  PHX: "Phoenix, AZ",
  PIT: "Pittsburgh, PA",
  RDU: "Raleigh-Durham, NC",
  RSW: "Fort Myers, FL",
  SAN: "San Diego, CA",
  SAT: "San Antonio, TX",
  SEA: "Seattle, WA",
  SFO: "San Francisco, CA",
  SJC: "San Jose, CA",
  SLC: "Salt Lake City, UT",
  SMF: "Sacramento, CA",
  SNA: "Santa Ana, CA",
  STL: "St. Louis, MO",
  TPA: "Tampa, FL",
};

const ERROR_MESSAGES = {
  UNKNOWN_AIRLINE: "We don't recognize that airline code. Please choose one from the list.",
  UNKNOWN_AIRPORT: "One of the airport codes isn't in our US domestic schedule data.",
  UNKNOWN_ROUTE: "We don't have historical schedule data for that origin-destination route.",
  INVALID_DATE: "Please choose a flight date between today and 365 days from now.",
  INVALID_TIME: "Please enter a valid 24-hour departure time (HH:MM).",
};

const GAUGE_ARC_LENGTH = 251.33;
const FETCH_TIMEOUT_MS = 10000;

let knownAirports = new Set();
let baseLateRate = 0.21;

function formatIsoDate(d) {
  const yyyy = d.getFullYear();
  const mm = String(d.getMonth() + 1).padStart(2, "0");
  const dd = String(d.getDate()).padStart(2, "0");
  return `${yyyy}-${mm}-${dd}`;
}

async function fetchWithTimeout(url, options = {}) {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
  try {
    return await window.fetch(url, { ...options, signal: controller.signal });
  } finally {
    window.clearTimeout(timer);
  }
}

function showError(message) {
  const box = document.getElementById("error-box");
  box.textContent = message;
  box.hidden = false;
}

function clearError() {
  const box = document.getElementById("error-box");
  box.textContent = "";
  box.hidden = true;
}

function populateAirportDatalist(datalistEl, codes) {
  datalistEl.replaceChildren();
  for (const code of codes) {
    const opt = document.createElement("option");
    opt.value = code;
    const city = MAJOR_AIRPORT_CITIES[code];
    opt.textContent = city ? `${code} — ${city}` : code;
    datalistEl.appendChild(opt);
  }
}

function initDateBounds() {
  const dateInput = document.getElementById("date");
  const today = new Date();
  const tomorrow = new Date(today.getFullYear(), today.getMonth(), today.getDate() + 1);
  const maxDate = new Date(today.getFullYear(), today.getMonth(), today.getDate() + 365);
  dateInput.min = formatIsoDate(today);
  dateInput.max = formatIsoDate(maxDate);
  dateInput.value = formatIsoDate(tomorrow);
}

async function loadMeta() {
  try {
    const resp = await fetchWithTimeout("/meta");
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    const meta = await resp.json();

    const airlineSelect = document.getElementById("airline");
    airlineSelect.replaceChildren();
    for (const item of meta.airlines || []) {
      const opt = document.createElement("option");
      opt.value = item.code;
      opt.textContent = `${item.code} - ${item.name}`;
      airlineSelect.appendChild(opt);
    }

    const airports = meta.airports || [];
    knownAirports = new Set(airports);
    populateAirportDatalist(document.getElementById("origin-list"), airports);

    if (typeof meta.base_late_rate === "number") {
      baseLateRate = meta.base_late_rate;
    }

    const plainEl = document.getElementById("model-metrics-plain");
    const pctBase = Math.round(baseLateRate * 100);
    if (meta.test_metrics_summary) {
      const auc = Number(meta.test_metrics_summary.roc_auc).toFixed(2);
      const ece = (Number(meta.test_metrics_summary.ece) * 100).toFixed(1);
      plainEl.textContent =
        `Across ${meta.data_period || "2023-2024"} US flights (${pctBase}% late overall), ` +
        `the model achieves ${auc} ROC-AUC with ${ece}% average calibration error.`;
    } else {
      plainEl.textContent = `Trained on US schedule data (${pctBase}% late overall).`;
    }
  } catch (err) {
    showError("Unable to load airlines and airports. Please refresh the page.");
  }
}

async function loadDestinations(originCode) {
  const destInput = document.getElementById("dest");
  const destList = document.getElementById("dest-list");
  destInput.disabled = true;
  destInput.placeholder = "Loading destinations...";
  destList.replaceChildren();

  try {
    const resp = await fetchWithTimeout(`/destinations/${encodeURIComponent(originCode)}`);
    if (!resp.ok) {
      destInput.placeholder = "Select valid origin";
      return;
    }
    const dests = await resp.json();
    populateAirportDatalist(destList, dests);
    destInput.disabled = false;
    destInput.placeholder = dests.length ? "e.g. LAX" : "No routes found";
  } catch (err) {
    destInput.placeholder = "Error loading routes";
  }
}

function renderResult(data) {
  document.getElementById("result-empty").hidden = true;
  document.getElementById("result-content").hidden = false;

  const prob = Math.max(0, Math.min(1, Number(data.delay_probability)));
  const pct = Math.round(prob * 100);
  document.getElementById("gauge-pct").textContent = `${pct}%`;

  const arc = document.getElementById("gauge-arc");
  arc.style.strokeDashoffset = String(GAUGE_ARC_LENGTH * (1 - prob));

  const badge = document.getElementById("risk-badge");
  const icon = document.getElementById("risk-icon");
  const riskText = document.getElementById("risk-text");
  badge.className = "risk-badge";

  if (data.risk_level === "low") {
    badge.classList.add("risk-low");
    icon.textContent = "✓";
    riskText.textContent = "Low Risk";
    arc.style.stroke = "var(--low-fg)";
  } else if (data.risk_level === "high") {
    badge.classList.add("risk-high");
    icon.textContent = "!";
    riskText.textContent = "High Risk";
    arc.style.stroke = "var(--high-fg)";
  } else {
    badge.classList.add("risk-moderate");
    icon.textContent = "▲";
    riskText.textContent = "Moderate Risk";
    arc.style.stroke = "var(--mod-fg)";
  }

  const typicalPct = Math.round(baseLateRate * 100);
  document.getElementById("baseline-compare").textContent =
    `Typical flight in our data: ${typicalPct}% late`;

  const list = document.getElementById("reasons-list");
  list.replaceChildren();
  for (const reason of data.top_reasons || []) {
    const li = document.createElement("li");
    li.className = "reason-item";

    const arrow = document.createElement("span");
    arrow.className = `reason-arrow ${
      reason.direction === "raises" ? "reason-raises" : "reason-lowers"
    }`;
    arrow.setAttribute("aria-hidden", "true");
    arrow.textContent = reason.direction === "raises" ? "↑" : "↓";

    const textSpan = document.createElement("span");
    textSpan.textContent = reason.text;

    const strengthSpan = document.createElement("span");
    strengthSpan.className = "reason-strength";
    strengthSpan.textContent = reason.strength;

    li.append(arrow, textSpan, strengthSpan);
    list.appendChild(li);
  }
}

async function handleSubmit(event) {
  event.preventDefault();
  clearError();

  const btn = document.getElementById("predict");
  const airline = document.getElementById("airline").value.trim().toUpperCase();
  const origin = document.getElementById("origin").value.trim().toUpperCase();
  const dest = document.getElementById("dest").value.trim().toUpperCase();
  const flightDate = document.getElementById("date").value;
  const depTime = document.getElementById("time").value;

  if (!airline || !origin || !dest || !flightDate || !depTime) {
    showError("Please fill out all flight details before predicting.");
    return;
  }

  btn.disabled = true;
  btn.classList.add("is-loading");

  try {
    const resp = await fetchWithTimeout("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        airline,
        origin,
        dest,
        flight_date: flightDate,
        scheduled_dep_time: depTime,
      }),
    });

    if (!resp.ok) {
      const errBody = await resp.json().catch(() => ({}));
      const code = errBody && errBody.detail && errBody.detail.code;
      const friendly = ERROR_MESSAGES[code] || (errBody.detail && errBody.detail.message);
      showError(friendly || "Unable to score this flight. Please check your inputs.");
      return;
    }

    const data = await resp.json();
    renderResult(data);
  } catch (err) {
    if (err && err.name === "AbortError") {
      showError("The prediction request timed out after 10 seconds. Please try again.");
    } else {
      showError("Network error while contacting the prediction service.");
    }
  } finally {
    btn.disabled = false;
    btn.classList.remove("is-loading");
  }
}

async function handleChipClick(event) {
  const chip = event.currentTarget;
  clearError();

  const airline = chip.dataset.airline || "";
  const origin = chip.dataset.origin || "";
  const dest = chip.dataset.dest || "";
  const time = chip.dataset.time || "18:00";

  const airlineSelect = document.getElementById("airline");
  if (Array.from(airlineSelect.options).some((opt) => opt.value === airline)) {
    airlineSelect.value = airline;
  }

  document.getElementById("origin").value = origin;
  document.getElementById("time").value = time;
  initDateBounds();

  await loadDestinations(origin);
  const destInput = document.getElementById("dest");
  destInput.disabled = false;
  destInput.value = dest;
}

document.addEventListener("DOMContentLoaded", () => {
  initDateBounds();
  loadMeta();

  const originInput = document.getElementById("origin");
  originInput.addEventListener("input", () => {
    const code = originInput.value.trim().toUpperCase();
    if (code.length === 3 && knownAirports.has(code)) {
      loadDestinations(code);
    } else {
      const destInput = document.getElementById("dest");
      destInput.disabled = true;
      destInput.value = "";
      destInput.placeholder = "Select origin first";
    }
  });

  document.getElementById("predict-form").addEventListener("submit", handleSubmit);

  for (const chip of document.querySelectorAll(".chip")) {
    chip.addEventListener("click", handleChipClick);
  }
});
