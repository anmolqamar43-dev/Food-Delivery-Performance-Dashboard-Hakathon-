import pandas as pd
import numpy as np


# =========================================================
# CONFIGURATION
# =========================================================

DATA_PATH = "data/food_delivery_dataset.csv"


# =========================================================
# 1. LOAD DATA
# =========================================================

print("\n" + "=" * 60)
print("FOOD DELIVERY ANALYTICS")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

print("\n[1] DATASET LOADED SUCCESSFULLY")
print("-" * 60)

print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")


# =========================================================
# 2. DATASET UNDERSTANDING
# =========================================================

print("\n[2] COLUMN NAMES")
print("-" * 60)

for column in df.columns:
    print(column)


print("\n[3] DATA TYPES")
print("-" * 60)

print(df.dtypes)


# =========================================================
# 3. MISSING VALUES
# =========================================================

print("\n[4] MISSING VALUES")
print("-" * 60)

missing_values = df.isnull().sum()

missing_values = missing_values[missing_values > 0]

if len(missing_values) == 0:
    print("No missing values found.")
else:
    print(missing_values)


# =========================================================
# 4. DUPLICATES
# =========================================================

print("\n[5] DUPLICATE RECORDS")
print("-" * 60)

duplicate_count = df.duplicated().sum()

print(f"Duplicate rows: {duplicate_count}")


# =========================================================
# 5. DATA CLEANING
# =========================================================

print("\n[6] DATA CLEANING")
print("-" * 60)


# Remove completely duplicated rows
df = df.drop_duplicates()


# Convert important numeric columns
numeric_columns = [
    "Delivery_person_Age",
    "Delivery_person_Ratings",
    "Vehicle_condition",
    "multiple_deliveries",
    "distance_km",
    "Time_taken (min)"
]

for column in numeric_columns:

    if column in df.columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )


# ---------------------------------------------------------
# Handle invalid values
# ---------------------------------------------------------

# Age should be positive
if "Delivery_person_Age" in df.columns:

    df.loc[
        (df["Delivery_person_Age"] < 18) |
        (df["Delivery_person_Age"] > 70),
        "Delivery_person_Age"
    ] = np.nan


# Rating should be between 1 and 5
if "Delivery_person_Ratings" in df.columns:

    df.loc[
        (df["Delivery_person_Ratings"] < 1) |
        (df["Delivery_person_Ratings"] > 5),
        "Delivery_person_Ratings"
    ] = np.nan


# Distance cannot be negative
if "distance_km" in df.columns:

    df.loc[
        df["distance_km"] < 0,
        "distance_km"
    ] = np.nan


# Delivery time cannot be negative
if "Time_taken (min)" in df.columns:

    df.loc[
        df["Time_taken (min)"] < 0,
        "Time_taken (min)"
    ] = np.nan


# ---------------------------------------------------------
# Fill missing numeric values with median
# ---------------------------------------------------------

for column in [
    "Delivery_person_Age",
    "Delivery_person_Ratings",
    "distance_km"
]:

    if column in df.columns:

        df[column] = df[column].fillna(
            df[column].median()
        )


# ---------------------------------------------------------
# Time Order columns
# ---------------------------------------------------------

for column in ["Time_Orderd", "Time_Order_picked"]:

    if column in df.columns:

        df[column] = df[column].fillna("Unknown")


print("Cleaning completed successfully.")


# =========================================================
# 7. BASIC ANALYSIS
# =========================================================

print("\n[7] BASIC ANALYSIS")
print("-" * 60)


total_deliveries = len(df)

average_delivery_time = df[
    "Time_taken (min)"
].mean()

minimum_delivery_time = df[
    "Time_taken (min)"
].min()

maximum_delivery_time = df[
    "Time_taken (min)"
].max()

average_distance = df[
    "distance_km"
].mean()

average_rating = df[
    "Delivery_person_Ratings"
].mean()

average_age = df[
    "Delivery_person_Age"
].mean()


# =========================================================
# 8. DELIVERY SPEED
# =========================================================

# Speed = Distance / Time
# Time is converted from minutes to hours

df["delivery_speed"] = (
    df["distance_km"] /
    (df["Time_taken (min)"] / 60)
)

average_speed = df[
    "delivery_speed"
].mean()


print(f"Total Deliveries       : {total_deliveries:,}")
print(f"Average Delivery Time  : {average_delivery_time:.2f} minutes")
print(f"Minimum Delivery Time  : {minimum_delivery_time:.2f} minutes")
print(f"Maximum Delivery Time  : {maximum_delivery_time:.2f} minutes")
print(f"Average Distance       : {average_distance:.2f} km")
print(f"Average Speed          : {average_speed:.2f} km/h")
print(f"Average Rating         : {average_rating:.2f}")
print(f"Average Age            : {average_age:.2f}")


# =========================================================
# 9. QUESTION 1
# TRAFFIC IMPACT
# =========================================================

print("\n" + "=" * 60)
print("QUESTION 1 — TRAFFIC IMPACT")
print("=" * 60)


traffic_analysis = (
    df.groupby("Road_traffic_density")["Time_taken (min)"]
    .mean()
    .sort_values(ascending=False)
)


print("\nAverage Delivery Time by Traffic:")
print(traffic_analysis)


worst_traffic = traffic_analysis.idxmax()

worst_traffic_time = traffic_analysis.max()


print("\nANSWER:")
print(
    f"{worst_traffic} traffic has the highest "
    f"average delivery time of "
    f"{worst_traffic_time:.2f} minutes."
)


# =========================================================
# 10. QUESTION 2
# DISTANCE IMPACT
# =========================================================

print("\n" + "=" * 60)
print("QUESTION 2 — DISTANCE IMPACT")
print("=" * 60)


# Correlation
distance_correlation = (
    df[
        ["distance_km", "Time_taken (min)"]
    ]
    .corr()
    .iloc[0, 1]
)


print(
    f"\nDistance vs Delivery Time Correlation: "
    f"{distance_correlation:.3f}"
)


# Create distance groups
df["Distance_Group"] = pd.cut(
    df["distance_km"],
    bins=[
        0,
        5,
        10,
        15,
        float("inf")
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
    df.groupby(
        "Distance_Group",
        observed=True
    )["Time_taken (min)"]
    .mean()
)


print("\nAverage Delivery Time by Distance:")
print(distance_analysis)


if distance_correlation > 0:

    distance_conclusion = (
        "Delivery distance has a positive relationship "
        "with delivery time."
    )

elif distance_correlation < 0:

    distance_conclusion = (
        "Delivery distance has a negative relationship "
        "with delivery time."
    )

else:

    distance_conclusion = (
        "Delivery distance has very little linear "
        "relationship with delivery time."
    )


print("\nANSWER:")
print(distance_conclusion)


# =========================================================
# 11. QUESTION 3
# WEATHER + TRAFFIC
# =========================================================

print("\n" + "=" * 60)
print("QUESTION 3 — COMBINED CONDITIONS")
print("=" * 60)


weather_traffic_analysis = (
    df.groupby(
        [
            "Weather_conditions",
            "Road_traffic_density"
        ]
    )["Time_taken (min)"]
    .mean()
    .sort_values(ascending=False)
)


print("\nWeather + Traffic combinations:")
print(weather_traffic_analysis)


worst_combination = (
    weather_traffic_analysis.index[0]
)

worst_combination_time = (
    weather_traffic_analysis.iloc[0]
)


worst_weather = worst_combination[0]

worst_combination_traffic = worst_combination[1]


print("\nANSWER:")

print(
    f"{worst_weather} weather + "
    f"{worst_combination_traffic} traffic "
    f"has the highest average delivery time "
    f"of {worst_combination_time:.2f} minutes."
)


# =========================================================
# 12. BUSINESS INSIGHTS
# =========================================================

print("\n" + "=" * 60)
print("BUSINESS INSIGHTS")
print("=" * 60)


# Insight 1

print("\nInsight 1:")
print(
    f"{worst_traffic} traffic produces the longest "
    f"average delivery time "
    f"({worst_traffic_time:.2f} minutes)."
)


# Insight 2

print("\nInsight 2:")
print(
    f"The distance/time correlation is "
    f"{distance_correlation:.3f}, showing that "
    f"delivery distance has a measurable relationship "
    f"with delivery time."
)


# Insight 3

print("\nInsight 3:")
print(
    f"The most challenging weather + traffic "
    f"combination is "
    f"{worst_weather} + "
    f"{worst_combination_traffic}, "
    f"with an average delivery time of "
    f"{worst_combination_time:.2f} minutes."
)


# =========================================================
# 13. SAVE CLEANED DATA
# =========================================================

df.to_csv(
    "data/cleaned_food_delivery.csv",
    index=False
)


print("\n" + "=" * 60)
print("ANALYSIS COMPLETED")
print("=" * 60)

print(
    "\nCleaned dataset saved as:"
    "\ndata/cleaned_food_delivery.csv"
)