
from pathlib import Path
from datetime import date, time

import streamlit as st
import pandas as pd
import joblib


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ShegerSmart | AI Transit",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "transportation_rf_500_trees_compressed.pkl"
LOCATIONS_PATH = BASE_DIR / "data" / "location_mapping.csv"
ROUTES_PATH = BASE_DIR / "data" / "route_mileage.csv"

# =====================================================
# CUSTOM DESIGN
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background-color: #F4F7FA;
}

[data-testid="stSidebar"] {
    background-color: #102A43;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.hero {
    background: linear-gradient(120deg, #102A43, #176B70);
    padding: 35px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 38px;
    font-weight: 800;
    margin-bottom: 8px;
    color: white;
}

.hero p {
    font-size: 16px;
    color: #D8F3EF;
}

.section-heading {
    font-size: 23px;
    font-weight: 750;
    color: #102A43;
    margin: 20px 0 12px 0;
}

.result-card {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 15px;
    padding: 22px;
    margin-bottom: 12px;
}

.result-label {
    font-size: 13px;
    color: #64748B;
}

.result-value {
    font-size: 28px;
    font-weight: 800;
    color: #102A43;
}

.small-note {
    color: #64748B;
    font-size: 13px;
}

div.stButton > button {
    background-color: #147D78;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px;
    font-weight: 700;
}

div.stButton > button:hover {
    background-color: #102A43;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD MACHINE LEARNING MODEL
# =====================================================

@st.cache_resource
def load_model():
    print("STEP 1: Starting model loading", flush=True)

    model = joblib.load(MODEL_PATH)

    print("STEP 2: Model loaded successfully", flush=True)

    return model


# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data():

    locations = pd.read_csv(LOCATIONS_PATH)
    route_mileage = pd.read_csv(ROUTES_PATH)

    return locations, route_mileage


try:
    rf_model = load_model()
    locations, route_mileage = load_data()

except Exception as error:
    st.error("The application could not load its model or data.")
    st.exception(error)
    st.stop()


# =====================================================
# VALIDATE MODEL FEATURES
# =====================================================

EXPECTED_FEATURES = [
    "DayofWeek",
    "Beginning_Time_Minutes",
    "Mileage",
    "Initial latitude",
    "Initial longitude",
    "Final latitude",
    "Final longitude"
]

if list(rf_model.feature_names_in_) != EXPECTED_FEATURES:
    st.error("The model input features do not match the application.")
    st.stop()


# =====================================================
# PREDICTION FUNCTION
# =====================================================

def predict_travel_time(
    start_location,
    destination,
    travel_date,
    departure_time
):

    start = locations[
        locations["Location"] == start_location
    ].iloc[0]

    end = locations[
        locations["Location"] == destination
    ].iloc[0]

    route = route_mileage[
        (route_mileage["Start"] == start_location)
        &
        (route_mileage["Destination"] == destination)
    ]

    if not route.empty:
        mileage = float(route.iloc[0]["Mileage"])

    else:
        reverse_route = route_mileage[
            (route_mileage["Start"] == destination)
            &
            (route_mileage["Destination"] == start_location)
        ]

        if not reverse_route.empty:
            mileage = float(reverse_route.iloc[0]["Mileage"])
        else:
            mileage = float(route_mileage["Mileage"].median())

    day_of_week = pd.Timestamp(travel_date).dayofweek

    beginning_time_minutes = (
        departure_time.hour * 60
        + departure_time.minute
    )

    input_data = pd.DataFrame([{
        "DayofWeek": day_of_week,
        "Beginning_Time_Minutes": beginning_time_minutes,
        "Mileage": mileage,
        "Initial latitude": float(start["Latitude"]),
        "Initial longitude": float(start["Longitude"]),
        "Final latitude": float(end["Latitude"]),
        "Final longitude": float(end["Longitude"])
    }])

    predicted_hours = float(rf_model.predict(input_data)[0])

    return predicted_hours * 60


# =====================================================
# DEPARTURE RECOMMENDATION
# =====================================================

def recommend_departure_time(
    start_location,
    destination,
    travel_date
):

    departure_times = pd.date_range(
        "06:00",
        "18:00",
        freq="15min"
    )

    results = []

    for timestamp in departure_times:

        departure = timestamp.time()

        predicted = predict_travel_time(
            start_location,
            destination,
            travel_date,
            departure
        )

        results.append({
            "Departure Time": timestamp.strftime("%H:%M"),
            "Predicted Travel Time": predicted
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "Predicted Travel Time"
    ).reset_index(drop=True)

    return results_df


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("# 🚌 ShegerSmart")

    st.caption("AI-powered public transportation")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Journey Planner",
            "Model Insights",
            "About ShegerSmart"
        ]
    )

    st.divider()

    st.markdown("### AI ENGINE")

    st.success("Random Forest Model Loaded")

    st.caption("500 Decision Trees")

    st.caption("7 Input Features")

    st.divider()

    st.caption("Developed as an AI transportation project.")


# =====================================================
# MAIN HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <h1>Travel smarter. Arrive better.</h1>
    <p>
        Intelligent travel-time prediction and departure
        recommendations for Addis Ababa public transportation.
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# PAGE 1: JOURNEY PLANNER
# =====================================================

if page == "Journey Planner":

    st.markdown(
        '<div class="section-heading">📍 Plan Your Journey</div>',
        unsafe_allow_html=True
    )

    location_names = sorted(
        locations["Location"].dropna().unique().tolist()
    )

    col1, col2 = st.columns(2)

    with col1:
        start_location = st.selectbox(
            "Starting location",
            location_names
        )

    with col2:
        destination = st.selectbox(
            "Destination",
            location_names,
            index=1 if len(location_names) > 1 else 0
        )

    col3, col4 = st.columns(2)

    with col3:
        travel_date = st.date_input(
            "Travel date",
            value=date.today()
        )

    with col4:
        departure_time = st.time_input(
            "Departure time",
            value=time(8, 0)
        )

    st.write("")

    predict_col, recommend_col = st.columns(2)

    with predict_col:
        predict_button = st.button(
            "🔮 Predict Travel Time",
            use_container_width=True
        )

    with recommend_col:
        recommend_button = st.button(
            "⭐ Find Best Departure",
            use_container_width=True
        )

    if start_location == destination:
        if predict_button or recommend_button:
            st.warning("Please select two different locations.")

    else:

        if predict_button:

            try:
                predicted = predict_travel_time(
                    start_location,
                    destination,
                    travel_date,
                    departure_time
                )

                st.session_state["prediction"] = {
                    "start": start_location,
                    "destination": destination,
                    "date": travel_date,
                    "time": departure_time.strftime("%H:%M"),
                    "minutes": predicted
                }

            except Exception as error:
                st.error(f"Prediction failed: {error}")

        if recommend_button:

            with st.spinner("Analyzing departure times..."):

                try:
                    results = recommend_departure_time(
                        start_location,
                        destination,
                        travel_date
                    )

                    st.session_state["recommendations"] = {
                        "start": start_location,
                        "destination": destination,
                        "date": travel_date,
                        "results": results
                    }

                except Exception as error:
                    st.error(f"Recommendation failed: {error}")

    # DISPLAY PREDICTION

    prediction = st.session_state.get("prediction")

    if prediction:

        if prediction["start"] == start_location and prediction["destination"] == destination and prediction["date"] == travel_date:

            st.divider()

            st.markdown(
                '<div class="section-heading">Your AI Prediction</div>',
                unsafe_allow_html=True
            )

            r1, r2, r3 = st.columns(3)

            with r1:
                st.metric("From", prediction["start"])

            with r2:
                st.metric("To", prediction["destination"])

            with r3:
                st.metric(
                    "Estimated journey",
                    f'{prediction["minutes"]:.1f} min'
                )

            st.info(
                f'For departure at {prediction["time"]}, '
                f'the estimated journey duration is '
                f'{prediction["minutes"]:.1f} minutes.'
            )

    # DISPLAY RECOMMENDATIONS

    recommendation = st.session_state.get("recommendations")

    if recommendation:

        if recommendation["start"] == start_location and recommendation["destination"] == destination and recommendation["date"] == travel_date:

            results = recommendation["results"]

            st.divider()

            st.markdown(
                '<div class="section-heading">⭐ Smart Departure Recommendations</div>',
                unsafe_allow_html=True
            )

            best = results.iloc[0]

            c1, c2 = st.columns(2)

            with c1:
                st.metric(
                    "Best departure time",
                    best["Departure Time"]
                )

            with c2:
                st.metric(
                    "Estimated journey",
                    f'{best["Predicted Travel Time"]:.1f} min'
                )

            top5 = results.head(5).copy()

            top5.insert(
                0,
                "Rank",
                range(1, len(top5) + 1)
            )

            top5["Predicted Travel Time"] = (
                top5["Predicted Travel Time"].round(2)
            )

            st.markdown("### 🏆 Top 5 departure times")

            st.dataframe(
                top5,
                use_container_width=True,
                hide_index=True
            )

            st.markdown("### Departure-time comparison")

            chart_data = results.sort_values(
                "Departure Time"
            ).set_index("Departure Time")

            st.line_chart(
                chart_data,
                y="Predicted Travel Time",
                use_container_width=True
            )

            st.caption(
                "The chart compares predicted journey duration "
                "across departure times from 06:00 to 18:00."
            )


# =====================================================
# PAGE 2: MODEL INSIGHTS
# =====================================================

elif page == "Model Insights":

    st.markdown(
        '<div class="section-heading">🧠 Behind the AI Model</div>',
        unsafe_allow_html=True
    )

    st.write(
        "ShegerSmart uses a trained Random Forest Regression "
        "model to estimate public transportation journey duration."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Algorithm", "Random Forest")

    with c2:
        st.metric("Decision Trees", "500")

    with c3:
        st.metric("Input Features", "7")

    st.divider()

    st.markdown("### Model input features")

    feature_descriptions = pd.DataFrame({
        "Feature": EXPECTED_FEATURES,
        "Description": [
            "Day of the week",
            "Departure time converted into minutes",
            "Estimated route distance",
            "Starting latitude",
            "Starting longitude",
            "Destination latitude",
            "Destination longitude"
        ]
    })

    st.dataframe(
        feature_descriptions,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### How the prediction works")

    st.markdown("""
    1. The passenger selects a starting location and destination.
    2. The application retrieves location coordinates.
    3. Route mileage is obtained from the route dataset.
    4. The date is converted into a day-of-week value.
    5. Departure time is converted into minutes.
    6. The seven features are passed to the trained Random Forest.
    7. The predicted duration is converted from hours into minutes.
    """)

    st.divider()

    st.markdown("### Model performance")

    st.metric("Previously reported R² score", "94.70%")

    st.caption(
        "This is the previously measured model evaluation result, "
        "not a live performance measurement. The evaluation used "
        "historical data."
    )


# =====================================================
# PAGE 3: ABOUT
# =====================================================

elif page == "About ShegerSmart":

    st.markdown(
        '<div class="section-heading">About ShegerSmart</div>',
        unsafe_allow_html=True
    )

    st.write("""
    ShegerSmart is an AI-based public transportation project
    designed to estimate travel time and help passengers identify
    potentially better departure times in Addis Ababa.

    The system uses historical bus GPS data and machine-learning
    techniques to learn patterns in journey duration.
    """)

    st.markdown("### Project technology")

    technologies = [
        ("Python", "Main programming language"),
        ("Pandas", "Data processing"),
        ("Scikit-learn", "Machine learning"),
        ("Random Forest", "Travel-time prediction"),
        ("Streamlit", "Interactive application"),
        ("Joblib", "Saved model loading")
    ]

    for name, description in technologies:
        st.markdown(f"**{name}** — {description}")

    st.divider()

    st.markdown("### Current limitations")

    st.info("""
    This prototype uses historical transportation data.
    It does not currently connect to live GPS tracking,
    real-time traffic, weather information, or live bus schedules.

    Predictions are estimates and should not be interpreted
    as guaranteed arrival times.
    """)


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#64748B; padding:12px;">
        <b>ShegerSmart</b> | AI-Based Public Transportation
        <br>
        Built with Python, Scikit-learn and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
