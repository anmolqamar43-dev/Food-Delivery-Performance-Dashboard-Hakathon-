import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from ai_explanation import generate_business_explanation


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Food Delivery Analytics",
    page_icon="🍔",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #f6f8fb;
    }

    .main-title {
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #667085;
        margin-bottom: 25px;
    }

    .metric-card {
        background: white;
        padding: 22px;
        border-radius: 15px;
        border: 1px solid #e5e7eb;
        box-shadow: 0px 4px 15px rgba(0,0,0,0.05);
        min-height: 130px;
    }

    .metric-title {
        font-size: 15px;
        color: #667085;
        margin-bottom: 8px;
    }

    .metric-value {
        font-size: 30px;
        font-weight: 750;
    }

    .question-card {
        background: white;
        padding: 25px;
        border-radius: 15px;
        border: 1px solid #e5e7eb;
        min-height: 230px;
        box-shadow: 0px 4px 15px rgba(0,0,0,0.04);
    }

    .question-title {
        font-size: 21px;
        font-weight: 700;
        margin-bottom: 10px;
    }

    .answer {
        font-size: 24px;
        font-weight: 800;
        margin-top: 15px;
    }

    .answer-text {
        color: #667085;
        font-size: 14px;
    }

    .insight-card {
        background: white;
        padding: 22px;
        border-radius: 15px;
        border-left: 5px solid #2563eb;
        margin-bottom: 15px;
        box-shadow: 0px 3px 12px rgba(0,0,0,0.04);
    }

    .insight-title {
        font-size: 19px;
        font-weight: 700;
    }

    section[data-testid="stSidebar"] {
        background-color: #111827;
    }

    section[data-testid="stSidebar"] * {
        color: white;
    }

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_data():

    return pd.read_csv(
        "data/cleaned_food_delivery.csv"
    )


try:

    df = load_data()

except FileNotFoundError:

    st.error(
        "❌ cleaned_food_delivery.csv not found!"
    )

    st.info(
        "Please make sure this file exists: "
        "data/cleaned_food_delivery.csv"
    )

    st.stop()


# =========================================================
# BASIC CALCULATIONS
# =========================================================

total_deliveries = len(df)

avg_time = df["Time_taken (min)"].mean()

min_time = df["Time_taken (min)"].min()

max_time = df["Time_taken (min)"].max()

avg_distance = df["distance_km"].mean()

avg_rating = df["Delivery_person_Ratings"].mean()

avg_age = df["Delivery_person_Age"].mean()


# =========================================================
# DELIVERY SPEED
# =========================================================

if "delivery_speed" not in df.columns:

    df["delivery_speed"] = (
        df["distance_km"] /
        (df["Time_taken (min)"] / 60)
    )

avg_speed = df["delivery_speed"].replace(
    [np.inf, -np.inf],
    np.nan
).mean()


# =========================================================
# QUESTION 1
# TRAFFIC IMPACT
# =========================================================

traffic_analysis = (
    df.groupby(
        "Road_traffic_density"
    )["Time_taken (min)"]
    .mean()
    .sort_values(
        ascending=False
    )
)

worst_traffic = traffic_analysis.idxmax()

worst_traffic_time = traffic_analysis.max()


# =========================================================
# QUESTION 2
# DISTANCE IMPACT
# =========================================================

distance_correlation = (
    df[
        [
            "distance_km",
            "Time_taken (min)"
        ]
    ]
    .corr()
    .iloc[0, 1]
)


# Distance groups

distance_groups = pd.cut(
    df["distance_km"],
    bins=[
        0,
        5,
        10,
        15,
        np.inf
    ],
    labels=[
        "0-5 km",
        "5-10 km",
        "10-15 km",
        "15+ km"
    ],
    include_lowest=True
)


distance_analysis = (
    df.assign(
        Distance_Group=distance_groups
    )
    .groupby(
        "Distance_Group",
        observed=True
    )["Time_taken (min)"]
    .mean()
)


# =========================================================
# QUESTION 3
# WEATHER + TRAFFIC
# =========================================================

weather_traffic = (
    df.groupby(
        [
            "Weather_conditions",
            "Road_traffic_density"
        ]
    )["Time_taken (min)"]
    .mean()
    .sort_values(
        ascending=False
    )
)

worst_combination = weather_traffic.index[0]

worst_combination_time = weather_traffic.iloc[0]

worst_weather = worst_combination[0]

worst_combination_traffic = worst_combination[1]


# =========================================================
# AI RESULTS DICTIONARY
# =========================================================

ai_results = {

    "total_deliveries": total_deliveries,

    "average_delivery_time": avg_time,

    "minimum_delivery_time": min_time,

    "maximum_delivery_time": max_time,

    "average_distance": avg_distance,

    "average_speed": avg_speed,

    "average_rating": avg_rating,

    "average_age": avg_age,

    "worst_traffic": worst_traffic,

    "worst_traffic_time": worst_traffic_time,

    "distance_correlation": distance_correlation,

    "worst_weather": worst_weather,

    "worst_combination_traffic":
        worst_combination_traffic,

    "worst_combination_time":
        worst_combination_time
}


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        """
        # 🍔 Food Analytics
        """
    )

    st.caption(
        "Food Delivery Performance Dashboard"
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "🏆 Competition Questions",
            "📊 Visualizations",
            "💡 Business Insights",
            "🤖 AI Explanation",
            "🤖 AI Chatbot",
            "📋 Dataset"
            
        ]
    )

    st.divider()

    st.markdown(
        """
        **Hackathon Project**

        Python + Pandas + Streamlit + AI

        **Dataset**

        Food Delivery Records
        """
    )


# =========================================================
# DASHBOARD
# =========================================================

if page == "🏠 Dashboard":

    st.markdown(
        '<div class="main-title">🍔 Food Delivery Analytics</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="subtitle">
        Turn delivery data into actionable business decisions.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("📊 Delivery Overview")

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        st.markdown(
            f"""
            <div class="metric-card">

            <div class="metric-title">
            Total Deliveries
            </div>

            <div class="metric-value">
            {total_deliveries:,}
            </div>

            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:

        st.markdown(
            f"""
            <div class="metric-card">

            <div class="metric-title">
            Average Delivery Time
            </div>

            <div class="metric-value">
            {avg_time:.2f} min
            </div>

            </div>
            """,
            unsafe_allow_html=True
        )

    with c3:

        st.markdown(
            f"""
            <div class="metric-card">

            <div class="metric-title">
            Average Distance
            </div>

            <div class="metric-value">
            {avg_distance:.2f} km
            </div>

            </div>
            """,
            unsafe_allow_html=True
        )

    with c4:

        st.markdown(
            f"""
            <div class="metric-card">

            <div class="metric-title">
            Average Speed
            </div>

            <div class="metric-value">
            {avg_speed:.2f} km/h
            </div>

            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    c5, c6, c7, c8 = st.columns(4)

    with c5:
        st.metric(
            "Minimum Time",
            f"{min_time:.0f} min"
        )

    with c6:
        st.metric(
            "Maximum Time",
            f"{max_time:.0f} min"
        )

    with c7:
        st.metric(
            "Average Rating",
            f"{avg_rating:.2f}"
        )

    with c8:
        st.metric(
            "Average Rider Age",
            f"{avg_age:.2f}"
        )

    st.divider()

    st.subheader(
        "🏆 Quick Competition Results"
    )

    q1, q2, q3 = st.columns(3)

    with q1:

        st.markdown(
            f"""
            <div class="question-card">

            <div class="question-title">
            🚦 Q1 — Traffic Impact
            </div>

            <div class="answer">
            {worst_traffic}
            </div>

            <div class="answer-text">
            Highest average delivery time
            </div>

            <br>

            <b>{worst_traffic_time:.2f} minutes</b>

            </div>
            """,
            unsafe_allow_html=True
        )

    with q2:

        relationship = (
            "Positive"
            if distance_correlation > 0
            else "Negative"
        )

        st.markdown(
            f"""
            <div class="question-card">

            <div class="question-title">
            📍 Q2 — Distance Impact
            </div>

            <div class="answer">
            {relationship}
            </div>

            <div class="answer-text">
            Distance / delivery time relationship
            </div>

            <br>

            <b>Correlation: {distance_correlation:.3f}</b>

            </div>
            """,
            unsafe_allow_html=True
        )

    with q3:

        st.markdown(
            f"""
            <div class="question-card">

            <div class="question-title">
            🌦️ Q3 — Combined Conditions
            </div>

            <div class="answer">
            {worst_weather}
            </div>

            <div class="answer-text">
            Weather + {worst_combination_traffic} traffic
            </div>

            <br>

            <b>{worst_combination_time:.2f} minutes</b>

            </div>
            """,
            unsafe_allow_html=True
        )


# =========================================================
# COMPETITION QUESTIONS
# =========================================================

elif page == "🏆 Competition Questions":

    st.title(
        "🏆 Competition Questions"
    )

    st.write(
        "All answers are calculated programmatically "
        "using Python and Pandas."
    )

    st.divider()

    # Q1

    st.header(
        "Q1 — Traffic Impact 🚦"
    )

    st.write(
        "Which road traffic condition has the "
        "highest average delivery time?"
    )

    st.success(
        f"""
        **Answer: {worst_traffic}**

        Average delivery time:
        **{worst_traffic_time:.2f} minutes**
        """
    )

    st.dataframe(
        traffic_analysis.reset_index(
            name="Average Delivery Time"
        ),
        use_container_width=True
    )

    st.divider()

    # Q2

    st.header(
        "Q2 — Distance Impact 📍"
    )

    st.write(
        "How does delivery distance affect "
        "delivery time?"
    )

    if distance_correlation > 0:

        st.success(
            "Distance has a positive relationship "
            "with delivery time."
        )

    elif distance_correlation < 0:

        st.warning(
            "Distance has a negative relationship "
            "with delivery time."
        )

    else:

        st.info(
            "Distance has almost no linear relationship "
            "with delivery time."
        )

    st.metric(
        "Distance / Time Correlation",
        f"{distance_correlation:.3f}"
    )

    st.dataframe(
        distance_analysis.reset_index(
            name="Average Delivery Time"
        ),
        use_container_width=True
    )

    st.divider()

    # Q3

    st.header(
        "Q3 — Combined Conditions 🌦️"
    )

    st.write(
        "Which combination of weather and traffic "
        "has the highest average delivery time?"
    )

    st.error(
        f"""
        **Answer: {worst_weather} + "
        f"{worst_combination_traffic}**

        Average delivery time:
        **{worst_combination_time:.2f} minutes**
        """
    )

    st.dataframe(
        weather_traffic.reset_index(
            name="Average Delivery Time"
        ),
        use_container_width=True
    )


# =========================================================
# VISUALIZATIONS
# =========================================================

elif page == "📊 Visualizations":

    st.title(
        "📊 Data Visualizations"
    )

    st.write(
        "Visual analysis of delivery performance."
    )

    st.divider()

    # Chart 1

    st.subheader(
        "🚦 Average Delivery Time by Traffic Density"
    )

    fig1, ax1 = plt.subplots(
        figsize=(10, 5)
    )

    traffic_analysis.plot(
        kind="bar",
        ax=ax1
    )

    ax1.set_title(
        "Average Delivery Time by Traffic Density"
    )

    ax1.set_xlabel(
        "Traffic Density"
    )

    ax1.set_ylabel(
        "Average Delivery Time (minutes)"
    )

    plt.xticks(
        rotation=0
    )

    plt.tight_layout()

    st.pyplot(fig1)

    st.divider()

    # Chart 2

    st.subheader(
        "📍 Delivery Distance vs Delivery Time"
    )

    fig2, ax2 = plt.subplots(
        figsize=(10, 5)
    )

    ax2.scatter(
        df["distance_km"],
        df["Time_taken (min)"],
        alpha=0.35
    )

    ax2.set_title(
        "Delivery Distance vs Delivery Time"
    )

    ax2.set_xlabel(
        "Distance (km)"
    )

    ax2.set_ylabel(
        "Delivery Time (minutes)"
    )

    plt.tight_layout()

    st.pyplot(fig2)


# =========================================================
# BUSINESS INSIGHTS
# =========================================================

elif page == "💡 Business Insights":

    st.title(
        "💡 Business Insights"
    )

    st.write(
        "Data-driven findings and business recommendations."
    )

    st.divider()

    st.markdown(
        f"""
        <div class="insight-card">

        <div class="insight-title">
        🚦 1. Traffic is a major delivery challenge
        </div>

        <p>
        <b>{worst_traffic}</b> traffic has the highest
        average delivery time of
        <b>{worst_traffic_time:.2f} minutes</b>.
        </p>

        <p>
        <b>Recommendation:</b>
        Improve rider allocation and ETA estimates
        during high-traffic periods.
        </p>

        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div class="insight-card">

        <div class="insight-title">
        📍 2. Distance affects delivery performance
        </div>

        <p>
        Distance and delivery time have a correlation
        of <b>{distance_correlation:.3f}</b>.
        </p>

        <p>
        <b>Recommendation:</b>
        Optimize rider assignment for long-distance
        orders and provide realistic delivery estimates.
        </p>

        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div class="insight-card">

        <div class="insight-title">
        🌦️ 3. Difficult conditions increase delays
        </div>

        <p>
        <b>{worst_weather} weather +
        {worst_combination_traffic} traffic</b>
        produces the highest average delivery time:
        <b>{worst_combination_time:.2f} minutes</b>.
        </p>

        <p>
        <b>Recommendation:</b>
        Increase operational capacity and improve
        ETA estimates during difficult conditions.
        </p>

        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# AI EXPLANATION
# =========================================================

elif page == "🤖 AI Explanation":

    st.title(
        "🤖 AI-Powered Business Explanation"
    )

    st.write(
        """
        Python and Pandas perform the primary analysis.
        AI receives the calculated results and converts
        them into a clear business explanation.
        """
    )

    st.divider()

    st.subheader(
        "📊 Key Results Sent to AI"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Average Delivery Time",
            f"{avg_time:.2f} min"
        )

    with col2:

        st.metric(
            "Worst Traffic",
            str(worst_traffic)
        )

    with col3:

        st.metric(
            "Worst Weather",
            str(worst_weather)
        )

    st.divider()

    if st.button(
        "🤖 Generate AI Business Explanation",
        type="primary"
    ):

        with st.spinner(
            "AI is generating the explanation..."
        ):

            try:

                explanation = (
                    generate_business_explanation(
                        ai_results
                    )
                )

                st.success(
                    "AI explanation generated successfully!"
                )

                st.markdown(
                    "### 💡 AI Business Analysis"
                )

                st.markdown(
                    explanation
                )

            except Exception as error:

                st.error(
                    "❌ AI explanation could not be generated."
                )

                st.warning(
                    str(error)
                )


# =========================================================
# AI CHATBOT
# =========================================================

elif page == "🤖 AI Chatbot":

    from chatbot import show_chatbot

    show_chatbot(df)


# =========================================================
# DATASET
# =========================================================

elif page == "📋 Dataset":

    st.title(
        "📋 Dataset Explorer"
    )

    st.write(
        "Explore the cleaned food delivery dataset."
    )

    st.divider()

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(
            "Rows",
            f"{df.shape[0]:,}"
        )

    with c2:

        st.metric(
            "Columns",
            df.shape[1]
        )

    with c3:

        st.metric(
            "Duplicate Rows",
            df.duplicated().sum()
        )

    st.divider()

    st.subheader(
        "Dataset Preview"
    )

    st.dataframe(
        df.head(100),
        use_container_width=True
    )

    st.divider()

    st.subheader(
        "Data Types"
    )

    datatype_df = (
        df.dtypes
        .astype(str)
        .reset_index()
    )

    datatype_df.columns = [
        "Column",
        "Data Type"
    ]

    st.dataframe(
        datatype_df,
        use_container_width=True
    )

    st.divider()

    st.subheader(
        "Missing Values"
    )

    missing_df = (
        df.isnull()
        .sum()
        .reset_index()
    )

    missing_df.columns = [
        "Column",
        "Missing Values"
    ]

    missing_df = missing_df[
        missing_df["Missing Values"] > 0
    ]

    if missing_df.empty:

        st.success(
            "No missing values found in the cleaned dataset."
        )

    else:

        st.dataframe(
            missing_df,
            use_container_width=True
        )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "🍔 Food Delivery Analytics | "
    "Python • Pandas • Streamlit • OpenAI | "
    "Hackathon Project"
)