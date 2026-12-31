
import os
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

# Load local environment variables
load_dotenv()


# ==========================================
# OPENAI CLIENT
# ==========================================
def get_openai_client():

    api_key = os.getenv("GROQ_API_KEY")

    try:
        if not api_key:
            api_key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        pass

    if not api_key:
        raise ValueError("GROQ_API_KEY not found.")

    return OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1"
    )



# ==========================================
# AI BUSINESS EXPLANATION
# ==========================================

def generate_business_explanation(results):
    """
    Generate AI-powered business insights
    from calculated food delivery results.
    """

    try:

        client = get_openai_client()

        prompt = f"""
You are a professional Food Delivery Business Analyst.

Analyze the following calculated dataset results:

{results}

Provide a clear business analysis covering:

1. Overall delivery performance
2. Impact of road traffic
3. Impact of delivery distance
4. Impact of weather conditions
5. Three practical business recommendations

Important Rules:

- Use only the supplied calculated results.
- Never invent statistics or numbers.
- If information is unavailable, mention it clearly.
- Keep explanations simple and professional.
- Focus on actionable business insights.
"""

        response = client.responses.create(
            model="openai/gpt-oss-120b",
            input=prompt
        )

        answer = response.output_text

        if not answer:
            return "AI could not generate a business explanation."

        return answer

    except Exception as error:

        return (
            "AI explanation could not be generated.\n\n"
            f"Error: {str(error)}"
        )


# ==========================================
# AI CHATBOT
# ==========================================

def ask_chatbot(question, context, history=None):
    """
    Answer user questions using food delivery dataset context.
    """

    try:

        client = get_openai_client()

        # Prepare conversation history
        messages = []

        if history:

            for message in history[-10:]:

                role = message.get("role")
                content = message.get("content")

                if role in ["user", "assistant"] and content:
                    messages.append({
                        "role": role,
                        "content": content
                    })

        # Add current question
        messages.append({
            "role": "user",
            "content": question
        })

        response = client.responses.create(
            model="openai/gpt-oss-120b",

            instructions=f"""
You are Food Delivery Analytics Assistant.

Your job is to analyze food delivery data
and answer business-related questions.

ACTUAL DATASET CONTEXT:

{context}

RULES:

1. Use only the supplied dataset information.
2. Never invent numbers, statistics or results.
3. If requested information is unavailable,
   clearly explain that it is not available.
4. Explain insights in simple professional language.
5. Provide practical business recommendations.
6. Keep answers relevant to food delivery analytics.
7. Remember the previous conversation when answering.
""",

            input=messages
        )

        answer = response.output_text

        if not answer:
            return "Sorry, I could not generate an answer. Please try again."

        return answer

    except Exception as error:

        raise RuntimeError(
            f"OpenAI chatbot request failed: {str(error)}"
        ) from error
