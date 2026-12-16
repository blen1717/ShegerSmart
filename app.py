import streamlit as st
import pandas as pd
import joblib


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Sheger AI Travel Predictor",
    page_icon="🚌",
    layout="wide"
)


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.main-title {
    font-size: 42px;
    font-weight: 700;
    margin-bottom: 5px;
}

.subtitle {
    font-size: 20px;
    color: #666;
    margin-bottom: 25px;
}

.result-card {
    padding: 25px;
    border-radius: 12px;
    background-color: #f5f7fa;
    text-align: center;
    border: 1px solid #e1e5ea;
}

.result-number {
    font-size: 32px;
    font-weight: bold;
}

.result-label {
    font-size: 16px;
    color: #666;
}

.section-title {
    font-size: 25px;
    font-weight: 600;
    margin-top: 25px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# HEADER
# ==================================================

st.markdown(
    '<div class="main-title">🚌 Sheger Public Transport</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Based Travel Time Prediction and Departure Recommendation'
    '</div>',
    unsafe_allow_html=True
)

st.write(
    "This system uses historical Addis Ababa Sheger Public Transport "
    "GPS data and a Random Forest Regression model to estimate travel "
    "time and recommend a suitable departure time."
)

st.divider()


# ==================================================
# LOAD MODEL
# ==================================================

@st.cache_resource
def load_model():

    return joblib.load(
        "transportation_rf_500_trees_compressed.pkl"
    )


# ==================================================
# LOAD DATA
# ==================================================

@st.cache_data
def load_data():

    locations = pd.read_csv(
        "data/location_mapping.csv"
    )

    route_mileage = pd.read_csv(
        "data/route_mileage.csv"
    )

    return locations, route_mileage


rf_model = load_model()

locations, route_mileage = load_data()


# ==================================================
# PREDICTION FUNCTION
# ==================================================

def predict_travel_time(
    start_location,
    destination,
    date,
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


    if len(route) > 0:

        mileage = route.iloc[0]["Mileage"]

    else:

        mileage = route_mileage[
            "Mileage"
        ].median()


    date = pd.to_datetime(date)

    day_of_week = date.dayofweek


    time = pd.to_datetime(
        departure_time,
        format="%H:%M"
    )


    beginning_time_minutes = (
        time.hour * 60
        + time.minute
    )


    input_data = pd.DataFrame([{

        "DayofWeek": day_of_week,

        "Beginning_Time_Minutes":
            beginning_time_minutes,

        "Mileage":
            mileage,

        "Initial latitude":
            start["Latitude"],

        "Initial longitude":
            start["Longitude"],

        "Final latitude":
            end["Latitude"],

        "Final longitude":
            end["Longitude"]

    }])


    predicted_hours = rf_model.predict(
        input_data
    )[0]


    predicted_minutes = (
        predicted_hours * 60
    )


    return predicted_minutes


# ==================================================
# RECOMMENDATION FUNCTION
# ==================================================

def recommend_departure_time(
    start_location,
    destination,
    date
):

    departure_times = pd.date_range(
        "06:00",
        "18:00",
        freq="15min"
    )


    results = []


    for time in departure_times:

        predicted_time = predict_travel_time(
            start_location,
            destination,
            date,
            time.strftime("%H:%M")
        )


        results.append({

            "Departure Time":
                time.strftime("%H:%M"),

            "Predicted Travel Time":
                predicted_time

        })


    results_df = pd.DataFrame(
        results
    )


    best_index = (
        results_df[
            "Predicted Travel Time"
        ].idxmin()
    )


    best = results_df.loc[
        best_index
    ]


    return results_df, best


# ==================================================
# TRIP INFORMATION
# ==================================================

st.markdown(
    '<div class="section-title">'
    '📍 Trip Information'
    '</div>',
    unsafe_allow_html=True
)


col1, col2 = st.columns(2)


location_names = sorted(
    locations["Location"].unique()
)


with col1:

    start_location = st.selectbox(
        "Starting Point",
        location_names
    )


with col2:

    destination = st.selectbox(
        "Destination",
        location_names
    )


col3, col4 = st.columns(2)


with col3:

    travel_date = st.date_input(
        "Travel Date"
    )


with col4:

    departure_time = st.time_input(
        "Departure Time"
    )


st.write("")


# ==================================================
# PREDICT BUTTON
# ==================================================

predict_button = st.button(
    "🔮 Predict Travel Time",
    use_container_width=True
)


if predict_button:

    if start_location == destination:

        st.warning(
            "Please select different starting "
            "and destination locations."
        )

    else:

        time_string = departure_time.strftime(
            "%H:%M"
        )


        predicted = predict_travel_time(
            start_location,
            destination,
            travel_date,
            time_string
        )


        st.markdown(
            '<div class="section-title">'
            'Prediction Result'
            '</div>',
            unsafe_allow_html=True
        )


        r1, r2, r3 = st.columns(3)


        with r1:

            st.metric(
                "Starting Point",
                start_location
            )


        with r2:

            st.metric(
                "Destination",
                destination
            )


        with r3:

            st.metric(
                "Predicted Travel Time",
                f"{predicted:.2f} min"
            )


# ==================================================
# RECOMMENDATION BUTTON
# ==================================================

recommend_button = st.button(
    "⭐ Find Best Departure Time",
    use_container_width=True
)


if recommend_button:

    if start_location == destination:

        st.warning(
            "Please select different starting "
            "and destination locations."
        )

    else:

        results_df, best = (
            recommend_departure_time(
                start_location,
                destination,
                travel_date
            )
        )


        st.markdown(
            '<div class="section-title">'
            '⭐ Recommended Departure'
            '</div>',
            unsafe_allow_html=True
        )


        r1, r2 = st.columns(2)


        with r1:

            st.metric(
                "Best Departure Time",
                best["Departure Time"]
            )


        with r2:

            st.metric(
                "Predicted Travel Time",
                f"{best['Predicted Travel Time']:.2f} min"
            )


        st.markdown(
            '<div class="section-title">'
            '🏆 Top 5 Departure Times'
            '</div>',
            unsafe_allow_html=True
        )


        top5 = (
            results_df
            .sort_values(
                "Predicted Travel Time"
            )
            .head(5)
            .copy()
        )


        top5.insert(
            0,
            "Rank",
            range(1, len(top5) + 1)
        )


        top5[
            "Predicted Travel Time"
        ] = top5[
            "Predicted Travel Time"
        ].round(2)


        st.dataframe(
            top5,
            use_container_width=True,
            hide_index=True
        )


# ==================================================
# INFORMATION SECTION
# ==================================================

st.divider()

st.markdown(
    '<div class="section-title">'
    'ℹ️ About the System'
    '</div>',
    unsafe_allow_html=True
)


info1, info2, info3, info4 = st.columns(4)


with info1:

    st.metric(
        "ML Model",
        "Random Forest"
    )


with info2:

    st.metric(
        "Decision Trees",
        "500"
    )


with info3:

    st.metric(
        "Locations",
        "12"
    )


with info4:

    st.metric(
        "Observed Routes",
        "131"
    )


st.write("")

st.info(
    "The prediction is based on historical GPS data. "
    "This prototype does not use live traffic, weather, "
    "or real-time bus locations."
)


st.caption(
    "Sheger Public Transport AI Project | "
    "Random Forest Regression"
)
