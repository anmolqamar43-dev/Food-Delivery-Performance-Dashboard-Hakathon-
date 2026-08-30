import os
from dotenv import load_dotenv
from openai import OpenAI


# =========================================================
# LOAD ENVIRONMENT VARIABLES
# =========================================================

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")


# =========================================================
# CHECK API KEY
# =========================================================

if not API_KEY:

    raise ValueError(
        "OPENAI_API_KEY not found. "
        "Please add it to your .env file."
    )


# =========================================================
# OPENAI CLIENT
# =========================================================

client = OpenAI(
    api_key=API_KEY
)


# =========================================================
# AI BUSINESS EXPLANATION
# =========================================================

def generate_business_explanation(results):

    prompt = f"""
You are a business data analyst.

We analyzed a food delivery dataset using Python
and Pandas.

The following results were calculated directly
from the dataset:

Total deliveries:
{results["total_deliveries"]}

Average delivery time:
{results["average_delivery_time"]:.2f} minutes

Minimum delivery time:
{results["minimum_delivery_time"]:.2f} minutes

Maximum delivery time:
{results["maximum_delivery_time"]:.2f} minutes

Average delivery distance:
{results["average_distance"]:.2f} km

Average delivery speed:
{results["average_speed"]:.2f} km/h

Average rider rating:
{results["average_rating"]:.2f}

Average rider age:
{results["average_age"]:.2f}

Worst traffic condition:
{results["worst_traffic"]}

Average time under worst traffic:
{results["worst_traffic_time"]:.2f} minutes

Distance/time correlation:
{results["distance_correlation"]:.3f}

Worst weather condition:
{results["worst_weather"]}

Worst traffic under combined conditions:
{results["worst_combination_traffic"]}

Average time under worst weather + traffic:
{results["worst_combination_time"]:.2f} minutes


TASK:

Write a short and easy-to-understand business explanation.

Include:

1. Overall delivery performance
2. Traffic impact
3. Distance impact
4. Weather + traffic impact
5. Three practical business recommendations

IMPORTANT:

- Do not invent numbers.
- Use only the provided results.
- Do not perform new calculations.
- Keep the explanation simple.
- Write for a food delivery company manager.
"""

    response = client.responses.create(
        model="gpt-5-mini",
        input=prompt
    )

    return response.output_text