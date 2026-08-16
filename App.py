import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Constants

DATA_DIR = Path(__file__).parent
DATASET_PATH = DATA_DIR / "Event_Carbon_Dataset_FINAL.xlsx"

# Use the newer road-distance file if it's been dropped in, else the original.
_ROAD_CANDIDATES = [DATA_DIR / "road_distances_v2.xlsx", DATA_DIR / "road_distances.xlsx"]
ROAD_PATH = next((p for p in _ROAD_CANDIDATES if p.exists()), _ROAD_CANDIDATES[-1])

# Fallback for any origin/destination pair not yet in road_distances: a
# great-circle distance multiplied by a detour factor. This is the same
# fallback the source dataset itself used ("estimate (x1.3)" column) before
# real Google Maps distances were filled in.
ROAD_ESTIMATE_FACTOR = 1.3

DUBLIN_AIRPORT_NAME = "Dublin Airport"

# Known international venues -> their arrival airport's location_id.
VENUE_AIRPORT_MAP = {
    "Valencia city centre (placeholder)": 26,
    "Clayton Hotel Manchester City Centre": 29,
    "Park Plaza London Westminster Bridge": 31,
}

COLORS = {
    "travel": "#2a78d6",
    "hotel": "#1baf7a",
    "meals": "#eda100",
    "drinks": "#4a3aa7",
    "car": "#2a78d6",
    "flight": "#e34948",
    "taxi": "#eb6834",
}

# Single accent colour for the whole app (matches the primary button); every
# other chart colour stays a near-monochrome grey so the accent draws the eye.
ACCENT = "#e34948"
MUTED = "#6f7580"
MUTED_LIGHT = "#9aa0aa"
GOOD = "#3fb37f"
CHART_FONT_COLOR = "#d7dae0"
CHART_GRID_COLOR = "rgba(255, 255, 255, 0.08)"

RNG_SEED = 42

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


@st.cache_data
def load_data():
    locations = pd.read_excel(DATASET_PATH, sheet_name="locations", header=3)
    personnel = pd.read_excel(DATASET_PATH, sheet_name="personnel", header=3)
    emission_factors = pd.read_excel(
        DATASET_PATH, sheet_name="emission_factors", header=3
    )
    journey_legs = pd.read_excel(DATASET_PATH, sheet_name="journey_legs", header=3)
    events = pd.read_excel(DATASET_PATH, sheet_name="events", header=3)
    attendees = pd.read_excel(DATASET_PATH, sheet_name="attendees", header=3)
    accommodation = pd.read_excel(DATASET_PATH, sheet_name="accommodation", header=3)
    meals_drinks = pd.read_excel(DATASET_PATH, sheet_name="meals_drinks", header=3)

    try:
        summary = pd.read_excel(DATASET_PATH, sheet_name="summary", header=3)
    except ValueError:
        summary = None

    road = pd.read_excel(ROAD_PATH, sheet_name="road_distances", header=4)
    road = road[pd.to_numeric(road["origin_id"], errors="coerce").notna()].copy()
    road["origin_id"] = road["origin_id"].astype(int)
    road["destination_id"] = road["destination_id"].astype(int)
    road_lookup = {
        (r.origin_id, r.destination_id): r.road_km
        for r in road.itertuples()
        if pd.notna(r.road_km)
    }

    return {
        "locations": locations,
        "personnel": personnel,
        "emission_factors": emission_factors,
        "journey_legs": journey_legs,
        "events": events,
        "attendees": attendees,
        "accommodation": accommodation,
        "meals_drinks": meals_drinks,
        "summary": summary,
        "road_lookup": road_lookup,
    }


def build_baselines(data):
    """Derive the 'current event' baselines straight from the dataset so they
    can't go stale. Prefers the summary sheet's precomputed totals; falls back
    to summing the detail sheets (journey_legs/accommodation/meals_drinks) if
    that sheet is missing."""
    events = data["events"]
    locations = data["locations"]
    summary = data["summary"]
    current_events = events[events["status"] == "current"]

    baselines = {}
    for _, ev in current_events.iterrows():
        venue_name = locations.loc[locations["location_id"] == ev["venue_id"], "name"].iloc[0]
        btype = "domestic" if ev["event_type"] == "domestic" else "international"

        srow = summary[summary["event"] == ev["name"]] if summary is not None else None
        if srow is not None and not srow.empty:
            tonnes = float(srow.iloc[0]["TOTAL"])
            attendees = int(srow.iloc[0]["attendees"])
        else:
            eid = ev["event_id"]
            travel_kg = data["journey_legs"].loc[data["journey_legs"]["event_id"] == eid, "co2e_kg"].sum()
            hotel_kg = data["accommodation"].loc[data["accommodation"]["event_id"] == eid, "co2e_kg"].sum()
            meals_drinks_kg = data["meals_drinks"].loc[data["meals_drinks"]["event_id"] == eid, "co2e_kg"].sum()
            tonnes = (travel_kg + hotel_kg + meals_drinks_kg) / 1000
            attendees = int((data["attendees"]["event_id"] == eid).sum())

        baselines[(btype, venue_name)] = {"tonnes": tonnes, "attendees": attendees}

    return baselines


def build_all_events(data):
    """All modelled events (current + alternative) straight from the summary
    sheet, for the landing-page comparison chart. Presentation only - reads
    the same precomputed totals build_baselines() uses, just unfiltered."""
    summary = data["summary"]
    events = data["events"]
    if summary is None:
        return []
    merged = summary.merge(events[["name", "status"]], left_on="event", right_on="name", how="left")
    return [
        {
            "name": r["event"],
            "tonnes": float(r["TOTAL"]),
            "attendees": int(r["attendees"]),
            "is_current": r["status"] == "current",
        }
        for _, r in merged.iterrows()
    ]


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def get_road_km(data, origin_id, origin_ll, dest_id, dest_ll, tracker):
    """Real road km if cached; otherwise great-circle * detour factor.
    Always returns a number - never refuses. Updates `tracker` counts."""
    cached = None
    if origin_id is not None and dest_id is not None:
        cached = data["road_lookup"].get((origin_id, dest_id))
    if cached is not None:
        tracker["measured"] += 1
        return cached
    tracker["estimated"] += 1
    return haversine_km(*origin_ll, *dest_ll) * ROAD_ESTIMATE_FACTOR


# ---------------------------------------------------------------------------
# Emission factor helpers
# ---------------------------------------------------------------------------


def ef_value(ef_df, category, activity):
    row = ef_df[(ef_df["category"] == category) & (ef_df["activity"] == activity)]
    return float(row.iloc[0]["kgco2e"])


@st.cache_data
def build_factor_model(_data):
    """Pre-compute blended emission factors and real-world default mixes."""
    ef_df = _data["emission_factors"]
    journey_legs = _data["journey_legs"]
    personnel = _data["personnel"]

    car_activity_by_fuel = {
        "petrol": "Average car - petrol",
        "diesel": "Average car - diesel",
        "hybrid": "Average car - hybrid",
        "electric": "Average car - electric (BEV)",
    }
    car_fuel_mix = (
        journey_legs.loc[journey_legs["mode"] == "car", "detail"]
        .value_counts(normalize=True)
        .to_dict()
    )
    car_factor_by_fuel = {
        fuel: ef_value(ef_df, "car", activity) for fuel, activity in car_activity_by_fuel.items()
    }
    # Fleet-average blend - kept only for the assumptions panel; actual car
    # legs use a discrete fuel per car (see _assign_car_fuels).
    car_factor_blend = sum(
        car_fuel_mix.get(fuel, 0) * car_factor_by_fuel[fuel] for fuel in car_activity_by_fuel
    )

    taxi_factor = ef_value(ef_df, "taxi", "Regular taxi")
    flight_economy_factor = ef_value(ef_df, "flight", "Short-haul economy (with RF)")
    flight_business_factor = ef_value(ef_df, "flight", "Short-haul business (with RF)")

    hotel_factor_by_country = {
        "Ireland": ef_value(ef_df, "hotel", "Hotel night - Ireland"),
        "Spain": ef_value(ef_df, "hotel", "Hotel night - Spain"),
        "UK": ef_value(ef_df, "hotel", "Hotel night - UK"),
    }

    meal_factor_by_diet = {
        "Non-vegetarian": ef_value(ef_df, "meal", "Meal - non-vegetarian"),
        "Vegetarian": ef_value(ef_df, "meal", "Meal - vegetarian"),
        "Vegan": ef_value(ef_df, "meal", "Meal - vegan"),
    }
    drink_factor_by_alcohol = {
        "Yes": ef_value(ef_df, "drink", "Drink - beer"),
        "No": ef_value(ef_df, "drink", "Drink - soft drink"),
    }

    diet_mix_default = personnel["diet"].value_counts(normalize=True).to_dict()
    alcohol_mix_default = personnel["alcohol"].value_counts(normalize=True).to_dict()

    return {
        "car_factor_blend": car_factor_blend,
        "car_fuel_mix": car_fuel_mix,
        "car_factor_by_fuel": car_factor_by_fuel,
        "taxi_factor": taxi_factor,
        "flight_economy_factor": flight_economy_factor,
        "flight_business_factor": flight_business_factor,
        "hotel_factor_by_country": hotel_factor_by_country,
        "meal_factor_by_diet": meal_factor_by_diet,
        "drink_factor_by_alcohol": drink_factor_by_alcohol,
        "diet_mix_default": diet_mix_default,
        "alcohol_mix_default": alcohol_mix_default,
    }


# ---------------------------------------------------------------------------
# Scenario engine
# ---------------------------------------------------------------------------


def sample_travellers(personnel, event_type, n, seed=RNG_SEED):
    """Shuffle the eligible pool once with a fixed seed, then take the first n.
    This keeps attendee lists nested as the count changes - 100 attendees is
    always a subset of 250, not a different draw - so the geography doesn't
    wobble when the user moves the slider."""
    pool = personnel if event_type == "domestic" else personnel[
        personnel["staff_level"] == "Senior-level staff"
    ]
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(pool.index.values)
    if n > len(shuffled):
        reps = -(-n // len(shuffled))  # ceil division
        idx = np.tile(shuffled, reps)[:n]
    else:
        idx = shuffled[:n]
    return pool.loc[idx].reset_index(drop=True)


def assign_families(travellers, family_pct, seed=RNG_SEED):
    """Domestic only. Half of the 'family' group bring spouse-only, half bring
    spouse + child, matching the dataset's own 20% / half-half convention."""
    rng = np.random.default_rng(seed + 1)
    n = len(travellers)
    n_family = int(round(n * family_pct))
    family_idx = rng.choice(n, size=n_family, replace=False) if n_family else np.array([], dtype=int)
    n_spouse_child = n_family // 2
    spouse_child_idx = set(family_idx[:n_spouse_child])
    spouse_only_idx = set(family_idx[n_spouse_child:])

    rows = travellers.copy().reset_index(drop=True)
    rows["brings_spouse"] = rows.index.isin(spouse_child_idx) | rows.index.isin(spouse_only_idx)
    rows["brings_child"] = rows.index.isin(spouse_child_idx)
    rows["party_size"] = 1 + rows["brings_spouse"].astype(int) + rows["brings_child"].astype(int)
    rows["room_multiplier"] = np.where(rows["brings_child"], 1.5, 1.0)
    return rows


def resolve_venue(data, venue_choice, custom=None):
    """`custom`, when given, is a dict with name/lat/lon/country and
    (for international) airport_lat/airport_lon."""
    if venue_choice == "__custom__":
        return {
            "location_id": None,
            "name": custom["name"],
            "lat": custom["lat"],
            "lon": custom["lon"],
            "country": custom["country"],
            "airport_id": None,
            "airport_lat": custom.get("airport_lat", custom["lat"]),
            "airport_lon": custom.get("airport_lon", custom["lon"]),
        }
    locations = data["locations"]
    row = locations[locations["name"] == venue_choice].iloc[0]
    airport_id = VENUE_AIRPORT_MAP.get(venue_choice)
    if airport_id is not None:
        airport_row = locations[locations["location_id"] == airport_id].iloc[0]
        airport_lat, airport_lon = airport_row["latitude"], airport_row["longitude"]
    else:
        # No mapping found - fall back to the venue's own coordinates rather
        # than crashing. main() surfaces a warning for this case.
        airport_lat, airport_lon = row["latitude"], row["longitude"]
    return {
        "location_id": int(row["location_id"]),
        "name": row["name"],
        "lat": row["latitude"],
        "lon": row["longitude"],
        "country": row["country"],
        "airport_id": airport_id,
        "airport_lat": airport_lat,
        "airport_lon": airport_lon,
    }


def _cars_for_group(group, car_occupancy_cap):
    """Employees bringing family drive their own car; solo employees pool
    together (up to the occupancy cap) with colleagues from the same site."""
    n_family_cars = int((group["party_size"] > 1).sum())
    n_solo = int((group["party_size"] == 1).sum())
    n_solo_cars = math.ceil(n_solo / car_occupancy_cap) if n_solo else 0
    return n_family_cars + n_solo_cars


def _assign_car_fuels(n_cars, car_fuel_mix, rng):
    """Draw a discrete fuel per car from the dataset's fleet mix, matching how
    the source dataset assigns fuel per vehicle rather than blending an
    average factor across every car."""
    if n_cars == 0:
        return []
    fuels = list(car_fuel_mix.keys())
    probs = np.array([car_fuel_mix[f] for f in fuels], dtype=float)
    probs = probs / probs.sum()
    return rng.choice(fuels, size=n_cars, p=probs)


def compute_scenario(
    data,
    factors,
    event_type,
    venue,
    n_attendees,
    nights,
    family_pct,
    car_occupancy_cap,
    business_pct,
    diet_mix,
):
    personnel = data["personnel"]
    locations = data["locations"]

    dublin_airport = locations[locations["name"] == DUBLIN_AIRPORT_NAME].iloc[0]
    dublin_ll = (dublin_airport["latitude"], dublin_airport["longitude"])
    dublin_id = int(dublin_airport["location_id"])

    travellers = sample_travellers(personnel, event_type, n_attendees)

    if event_type == "domestic":
        travellers = assign_families(travellers, family_pct)
    else:
        travellers = travellers.copy()
        travellers["brings_spouse"] = False
        travellers["brings_child"] = False
        travellers["party_size"] = 1
        travellers["room_multiplier"] = 1.0

    total_attendees = int(travellers["party_size"].sum())
    venue_ll = (venue["lat"], venue["lon"])
    origin_coords = locations.set_index("location_id")[["latitude", "longitude"]]

    tracker = {"measured": 0, "estimated": 0}

    # --- travel: home -> venue (domestic) or home -> Dublin Airport (intl) ---
    leg1_dest_id = venue["location_id"] if event_type == "domestic" else dublin_id
    leg1_dest_ll = venue_ll if event_type == "domestic" else dublin_ll

    car_co2e = 0.0
    site_travel_co2e = {}
    # groupby sorts by origin_id ascending, so drawing sequentially from one
    # seeded rng across sites stays reproducible.
    car_rng = np.random.default_rng(RNG_SEED + 2)
    for origin_id, group in travellers.groupby("origin_id"):
        origin_id = int(origin_id)
        origin_ll = tuple(origin_coords.loc[origin_id])
        km = get_road_km(data, origin_id, origin_ll, leg1_dest_id, leg1_dest_ll, tracker)
        n_cars = _cars_for_group(group, car_occupancy_cap)
        car_fuels = _assign_car_fuels(n_cars, factors["car_fuel_mix"], car_rng)
        leg_co2e = sum(factors["car_factor_by_fuel"][fuel] for fuel in car_fuels) * km * 2  # round trip
        car_co2e += leg_co2e
        site_travel_co2e[origin_id] = site_travel_co2e.get(origin_id, 0.0) + leg_co2e

    flight_co2e = 0.0
    taxi_co2e = 0.0
    if event_type == "international":
        airport_ll = (venue["airport_lat"], venue["airport_lon"])
        # flights are pure great-circle (no detour factor) - matches the
        # source dataset's own methodology for flight legs.
        flight_km = haversine_km(*dublin_ll, *airport_ll)
        n_business = int(round(len(travellers) * business_pct))
        n_economy = len(travellers) - n_business
        flight_co2e = (
            n_business * flight_km * factors["flight_business_factor"] * 2
            + n_economy * flight_km * factors["flight_economy_factor"] * 2
        )

        # destination airport -> venue taxi transfer
        taxi_km = get_road_km(data, venue["airport_id"], airport_ll, venue["location_id"], venue_ll, tracker)
        taxi_co2e = len(travellers) * taxi_km * factors["taxi_factor"] * 2

    travel_co2e = car_co2e + flight_co2e + taxi_co2e

    # --- accommodation ---
    hotel_factor = factors["hotel_factor_by_country"].get(
        venue["country"], factors["hotel_factor_by_country"]["Ireland"]
    )
    room_nights = float(travellers["room_multiplier"].sum()) * nights
    hotel_co2e = room_nights * hotel_factor

    # --- meals & drinks (every attendee incl. family) ---
    meals_per_person = 2 * nights
    drinks_per_person = 4 * nights
    meal_factor_blend = sum(
        diet_mix.get(diet, 0) * f for diet, f in factors["meal_factor_by_diet"].items()
    )
    alcohol_mix = factors["alcohol_mix_default"]
    drink_factor_blend = sum(
        alcohol_mix.get(a, 0) * f for a, f in factors["drink_factor_by_alcohol"].items()
    )
    drink_factor_soft = factors["drink_factor_by_alcohol"]["No"]

    n_employees = len(travellers)
    n_spouses = int(travellers["brings_spouse"].sum())
    n_children = int(travellers["brings_child"].sum())

    meals_co2e = total_attendees * meals_per_person * meal_factor_blend
    # children never drink alcohol - always the soft-drink factor
    drinks_co2e = (
        (n_employees + n_spouses) * drinks_per_person * drink_factor_blend
        + n_children * drinks_per_person * drink_factor_soft
    )

    total_kg = travel_co2e + hotel_co2e + meals_co2e + drinks_co2e

    location_names = locations.set_index("location_id")["name"].to_dict()
    top_sites = sorted(site_travel_co2e.items(), key=lambda kv: kv[1], reverse=True)[:10]
    top_sites_table = [
        {"site": location_names.get(oid, oid), "travel_tonnes": co2e / 1000}
        for oid, co2e in top_sites
    ]

    return {
        "total_tonnes": total_kg / 1000,
        "per_attendee_kg": total_kg / total_attendees if total_attendees else 0,
        "total_attendees": total_attendees,
        "breakdown": {
            "travel": travel_co2e,
            "hotel": hotel_co2e,
            "meals": meals_co2e,
            "drinks": drinks_co2e,
        },
        "travel_by_mode": {
            "car": car_co2e,
            "flight": flight_co2e,
            "taxi": taxi_co2e,
        },
        "distance_tracker": tracker,
        "top_sites": top_sites_table,
    }


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------


def apply_theme(fig, height=360, horizontal=False):
    """One shared look for every chart in the app: transparent background,
    light-grey text, minimal gridlines on the value axis only."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Source Sans Pro, sans-serif", size=13, color=CHART_FONT_COLOR),
        margin=dict(t=10, b=10, l=10, r=10),
        height=height,
    )
    # Gridlines only on the value axis (x for horizontal bars, y otherwise).
    fig.update_xaxes(
        showgrid=horizontal, gridcolor=CHART_GRID_COLOR, zeroline=False, linecolor=CHART_GRID_COLOR
    )
    fig.update_yaxes(
        showgrid=not horizontal, gridcolor=CHART_GRID_COLOR, zeroline=False, linecolor=CHART_GRID_COLOR
    )
    return fig


def style_delta(val):
    """Colour the delta-% cell: green for below baseline, accent for above."""
    if not isinstance(val, str) or val in ("—",):
        return ""
    try:
        num = float(val.split()[-1].rstrip("%").lstrip("+"))
    except ValueError:
        return ""
    if num < 0:
        return f"color: {GOOD}"
    if num > 0:
        return f"color: {ACCENT}"
    return ""


def show_landing(baselines, all_events):
    st.title("Event Carbon Footprint Estimator")
    st.subheader(
        "Compare the carbon footprint of event scenarios before you commit to a venue."
    )
    st.markdown(
        "Built for **Stonehouse Marketing** — model domestic and international "
        "events against real travel, accommodation, and catering data, and see "
        "the CO2e impact before a venue is booked."
    )

    st.write("")
    st.markdown("**How it works**")
    steps = [
        ("1", "Pick a venue", "Choose a known venue or enter a custom one."),
        ("2", "Set assumptions", "Attendees, nights, family travel, class of travel."),
        ("3", "Tool computes emissions", "Travel, hotel and catering CO2e, from real data."),
        ("4", "Compare", "See the scenario against the current events."),
    ]
    step_cols = st.columns(4)
    for col, (num, title, desc) in zip(step_cols, steps):
        with col:
            st.markdown(f"<span style='color:{ACCENT};font-weight:700;'>{num}</span>  **{title}**", unsafe_allow_html=True)
            st.caption(desc)

    if baselines:
        st.write("")
        st.write("")
        st.markdown("**Current baseline events**")
        cols = st.columns(len(baselines))
        for col, ((btype, name), b) in zip(cols, baselines.items()):
            col.metric(f"{name}", f"{b['tonnes']:.1f} t CO2e", help=f"{btype} · {b['attendees']} attendees")

        if all_events:
            st.write("")
            events_sorted = sorted(all_events, key=lambda e: e["tonnes"])
            fig = go.Figure(
                go.Bar(
                    x=[e["tonnes"] for e in events_sorted],
                    y=[e["name"] for e in events_sorted],
                    orientation="h",
                    marker_color=[ACCENT if e["is_current"] else MUTED for e in events_sorted],
                    text=[f"{e['tonnes']:.1f} t" for e in events_sorted],
                    textposition="outside",
                    cliponaxis=False,
                )
            )
            apply_theme(fig, height=230, horizontal=True)
            fig.update_layout(margin=dict(t=10, b=10, l=10, r=60))
            fig.update_xaxes(title="tonnes CO2e")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            st.caption("Accent = current events · grey = modelled alternatives")

    st.write("")
    st.write("")
    _, mid, _ = st.columns([1, 1, 1])
    if mid.button("Launch Estimator →", type="primary", width="stretch"):
        st.session_state["launched"] = True
        st.rerun()


def main():
    st.set_page_config(page_title="Event Carbon Footprint Estimator", layout="wide")

    try:
        data = load_data()
        factors = build_factor_model(data)
        baselines = build_baselines(data)
        all_events = build_all_events(data)
    except Exception as exc:
        st.error(f"Could not load the dataset: {exc}")
        st.stop()

    st.session_state.setdefault("launched", False)
    if not st.session_state["launched"]:
        show_landing(baselines, all_events)
        st.stop()

    st.title("Event Carbon Footprint Estimator")
    st.caption(
        "Stonehouse Marketing — compare the carbon footprint of event scenarios "
        "before committing to a venue."
    )
    st.write("")

    locations = data["locations"]
    known_venues = locations[locations["type"] == "event_venue"]

    with st.sidebar:
        st.header("Event scenario")

        event_type_label = st.radio("Event type", ["Domestic", "International"], horizontal=True)
        event_type = "domestic" if event_type_label == "Domestic" else "international"

        if event_type == "domestic":
            venue_pool = known_venues[known_venues["country"] == "Ireland"]
        else:
            venue_pool = known_venues[known_venues["country"] != "Ireland"]
        venue_names = venue_pool["name"].tolist() + ["Custom venue..."]
        venue_choice_label = st.selectbox("Venue", venue_names)

        custom = None
        if venue_choice_label == "Custom venue...":
            venue_choice = "__custom__"
            custom_name = st.text_input("Venue name", "New venue")
            c1, c2 = st.columns(2)
            custom_lat = c1.number_input("Venue latitude", value=51.8985, format="%.4f")
            custom_lon = c2.number_input("Venue longitude", value=-8.4756, format="%.4f")
            custom_country = st.selectbox("Country (for hotel intensity)", ["Ireland", "UK", "Spain", "Other"])
            custom = {
                "name": custom_name,
                "lat": custom_lat,
                "lon": custom_lon,
                "country": custom_country,
            }
            if event_type == "international":
                st.caption("Destination airport (departure is always Dublin)")
                c3, c4 = st.columns(2)
                custom["airport_lat"] = c3.number_input(
                    "Airport latitude", value=custom_lat, format="%.4f"
                )
                custom["airport_lon"] = c4.number_input(
                    "Airport longitude", value=custom_lon, format="%.4f"
                )
        else:
            venue_choice = venue_choice_label

        st.divider()
        default_n = 250 if event_type == "domestic" else 100
        max_n = 250 if event_type == "domestic" else 100
        n_attendees = st.slider(
            "Number of attendees" + (" (staff)" if event_type == "domestic" else " (seniors)"),
            min_value=5,
            max_value=max_n,
            value=default_n,
        )

        default_nights = 2 if event_type == "domestic" else 3
        nights = st.number_input("Nights", min_value=1, max_value=10, value=default_nights)

        family_pct = 0.0
        if event_type == "domestic":
            family_pct = st.slider(
                "% of attendees bringing family",
                min_value=0,
                max_value=100,
                value=20,
                help="Half bring spouse only, half bring spouse + child.",
            ) / 100

        car_occupancy_cap = st.slider("Car occupancy cap", min_value=1, max_value=6, value=4)

        business_pct = 0.0
        if event_type == "international":
            business_pct = st.slider("% of seniors in business class", 0, 100, 20) / 100

        st.divider()
        st.caption("Diet mix (default: real personnel mix; normalised to 100%)")
        diet_default = factors["diet_mix_default"]
        d1, d2, d3 = st.columns(3)
        nonveg_raw = d1.number_input(
            "Non-veg %", 0, 100, int(round(diet_default.get("Non-vegetarian", 0) * 100))
        )
        veg_raw = d2.number_input(
            "Veg %", 0, 100, int(round(diet_default.get("Vegetarian", 0) * 100))
        )
        vegan_raw = d3.number_input(
            "Vegan %", 0, 100, int(round(diet_default.get("Vegan", 0) * 100))
        )
        diet_total = nonveg_raw + veg_raw + vegan_raw
        if diet_total == 0:
            diet_mix = {"Non-vegetarian": 1 / 3, "Vegetarian": 1 / 3, "Vegan": 1 / 3}
        else:
            diet_mix = {
                "Non-vegetarian": nonveg_raw / diet_total,
                "Vegetarian": veg_raw / diet_total,
                "Vegan": vegan_raw / diet_total,
            }
        st.caption(
            "Normalised: "
            f"non-veg {diet_mix['Non-vegetarian']:.0%}, "
            f"veg {diet_mix['Vegetarian']:.0%}, "
            f"vegan {diet_mix['Vegan']:.0%}"
        )

    venue = resolve_venue(data, venue_choice, custom)

    if (
        event_type == "international"
        and venue_choice != "__custom__"
        and venue["airport_id"] is None
    ):
        st.warning(
            f"No arrival-airport mapping found for '{venue['name']}'. "
            "Flight/taxi legs will fall back to the venue's own coordinates, "
            "which understates the flight distance. Add this venue to "
            "VENUE_AIRPORT_MAP."
        )

    result = compute_scenario(
        data,
        factors,
        event_type,
        venue,
        n_attendees,
        nights,
        family_pct,
        car_occupancy_cap,
        business_pct,
        diet_mix,
    )

    st.subheader(f"{venue['name']} — {event_type_label.lower()} event")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total footprint", f"{result['total_tonnes']:.2f} t CO2e")
    col2.metric("Attendees", f"{result['total_attendees']}")
    col3.metric("Per attendee", f"{result['per_attendee_kg']:.0f} kg CO2e")

    tracker = result["distance_tracker"]
    st.caption(f"Distances: {tracker['measured']} measured, {tracker['estimated']} estimated")

    st.divider()

    chart_col1, chart_col2, chart_col3 = st.columns(3)

    cats = ["travel", "hotel", "meals", "drinks"]
    values = [result["breakdown"][c] / 1000 for c in cats]

    with chart_col1:
        st.markdown("**Breakdown by category**")
        fig = go.Figure(
            go.Bar(
                x=[c.capitalize() for c in cats],
                y=values,
                marker_color=[COLORS[c] for c in cats],
                text=[f"{v:.2f} t" for v in values],
                textposition="outside",
            )
        )
        apply_theme(fig, height=380)
        fig.update_layout(yaxis_title="tonnes CO2e", showlegend=False)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with chart_col2:
        st.markdown(f"**Source breakdown** ({result['total_tonnes']:.1f} t total)")
        bar_colors = [ACCENT, MUTED, MUTED_LIGHT, "#4a4f58"]
        # travel is always the largest single lever, so it carries the accent;
        # the rest stay grey to keep focus on it.
        order = sorted(range(len(cats)), key=lambda i: values[i], reverse=True)
        bar_color_map = {cats[order[i]]: bar_colors[i] for i in range(len(cats))}
        total = sum(values) or 1
        fig3 = go.Figure()
        for c, v in zip(cats, values):
            pct = v / total * 100
            fig3.add_trace(
                go.Bar(
                    y=["Share"],
                    x=[v],
                    name=c.capitalize(),
                    orientation="h",
                    marker=dict(color=bar_color_map[c], line=dict(color="rgba(0,0,0,0)", width=0)),
                    text=f"{c.capitalize()} {pct:.0f}%" if pct >= 8 else "",
                    textposition="inside",
                    textfont=dict(color=CHART_FONT_COLOR),
                    hovertemplate=f"{c.capitalize()}: {v:.2f} t (%{{customdata:.0f}}%)<extra></extra>",
                    customdata=[pct],
                )
            )
        apply_theme(fig3, height=380)
        fig3.update_layout(
            barmode="stack",
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=-0.3, x=0.5, xanchor="center"),
            xaxis_title="tonnes CO2e",
            yaxis=dict(visible=False),
        )
        st.plotly_chart(fig3, width="stretch", config={"displayModeBar": False})

    with chart_col3:
        st.markdown("**Travel by mode**")
        modes = [m for m in ["car", "flight", "taxi"] if result["travel_by_mode"][m] > 0]
        mode_values = [result["travel_by_mode"][m] / 1000 for m in modes]
        fig2 = go.Figure(
            go.Bar(
                x=[m.capitalize() for m in modes],
                y=mode_values,
                marker_color=[COLORS[m] for m in modes],
                text=[f"{v:.2f} t" for v in mode_values],
                textposition="outside",
            )
        )
        apply_theme(fig2, height=380)
        fig2.update_layout(yaxis_title="tonnes CO2e", showlegend=False)
        st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})

    st.divider()

    table_col1, table_col2 = st.columns(2)

    with table_col1:
        st.markdown("**vs. current baselines**")
        rows = []
        for (btype, bname), baseline in baselines.items():
            is_current = (btype == event_type) and (venue["name"] == bname)
            your_tonnes = result["total_tonnes"] if is_current else None
            delta_t = (your_tonnes - baseline["tonnes"]) if is_current else None
            delta_pct = (delta_t / baseline["tonnes"] * 100) if is_current else None
            if delta_pct is None:
                delta_str = "—"
            else:
                arrow = "▼" if delta_pct < 0 else ("▲" if delta_pct > 0 else "")
                delta_str = f"{arrow} {delta_pct:+.1f}%".strip()
            rows.append(
                {
                    "scenario": f"{bname} ({btype})",
                    "baseline (t)": baseline["tonnes"],
                    "your estimate (t)": round(your_tonnes, 2) if your_tonnes is not None else "—",
                    "delta (t)": round(delta_t, 2) if delta_t is not None else "—",
                    "delta (%)": delta_str,
                }
            )
        df_baseline = pd.DataFrame(rows)
        st.dataframe(
            df_baseline.style.map(style_delta, subset=["delta (%)"]),
            hide_index=True,
            width="stretch",
        )

    with table_col2:
        st.markdown("**Top affiliate sites by travel emissions**")
        if result["top_sites"]:
            df_sites = pd.DataFrame(result["top_sites"])
            df_sites["travel_tonnes"] = df_sites["travel_tonnes"].round(3)
            st.dataframe(df_sites, hide_index=True, width="stretch")
        else:
            st.caption("No site-level travel data for this scenario.")

    with st.expander("Assumptions used in this estimate"):
        st.markdown(
            f"""
- Road distance comes from the cached lookup where available; otherwise it's
  estimated as great-circle distance x {ROAD_ESTIMATE_FACTOR} (the same
  fallback the source dataset used before real Google Maps distances were
  filled in). The "Distances: measured/estimated" line above shows the split.
- Flights are modelled as great-circle distance, Dublin Airport ->
  destination airport (matches the source dataset's own methodology).
- Employees bringing family drive their own car; solo employees pool with
  colleagues from the same site up to the occupancy cap.
- Each car is assigned a discrete fuel (petrol/diesel/hybrid/electric) drawn
  from the company's real fleet mix, matching the source dataset's per-vehicle
  method. Fleet-average car factor (for reference) =
  {factors['car_factor_blend']:.3f} kg/km.
- Hotel emission intensity is based on **{venue['country']}**
  ({factors['hotel_factor_by_country'].get(venue['country'], factors['hotel_factor_by_country']['Ireland']):.1f} kg/room/night).
- Alcohol mix (drinks) uses the real personnel split for adults
  ({factors['alcohol_mix_default'].get('Yes', 0):.0%} drink alcohol); children
  always use the soft-drink factor.
- Attendees are randomly sampled from real personnel records (seeded, so
  results are stable for a given attendee count).
"""
        )

    st.divider()
    csv_rows = [
        {"metric": "venue", "value": venue["name"]},
        {"metric": "event_type", "value": event_type_label},
        {"metric": "total_tonnes", "value": result["total_tonnes"]},
        {"metric": "total_attendees", "value": result["total_attendees"]},
        {"metric": "per_attendee_kg", "value": result["per_attendee_kg"]},
    ]
    for cat, kg in result["breakdown"].items():
        csv_rows.append({"metric": f"breakdown_{cat}_tonnes", "value": kg / 1000})
    for mode, kg in result["travel_by_mode"].items():
        csv_rows.append({"metric": f"travel_by_mode_{mode}_tonnes", "value": kg / 1000})
    csv_rows.append({"metric": "distances_measured", "value": tracker["measured"]})
    csv_rows.append({"metric": "distances_estimated", "value": tracker["estimated"]})

    csv_bytes = pd.DataFrame(csv_rows).to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download scenario as CSV",
        data=csv_bytes,
        file_name="event_carbon_scenario.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
