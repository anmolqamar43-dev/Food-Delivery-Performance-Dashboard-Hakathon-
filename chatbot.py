
import streamlit as st
from ai_explanation import ask_chatbot


def show_chatbot(df):

    st.title("🤖 Food Delivery AI Assistant")

    st.write(
        "Ask questions about your food delivery dataset "
        "and get AI-powered business insights."
    )

    if df is None or df.empty:
        st.warning("Dataset is empty. Please load your dataset first.")
        return

    # --------------------------------
    # Build Dataset Context
    # --------------------------------

    numeric_summary = df.describe().round(2).to_string()

    categorical_summary = ""

    categorical_columns = [
        "Road_traffic_density",
        "Weather_conditions",
        "Type_of_vehicle",
    ]

    for column in categorical_columns:
        if column in df.columns:
            categorical_summary += (
                f"\n{column} distribution:\n"
                f"{df[column].value_counts().to_string()}\n"
            )

    context = f"""
    FOOD DELIVERY DATASET INFORMATION

    Total records: {len(df)}

    Dataset columns:
    {list(df.columns)}

    Numerical Summary:
    {numeric_summary}

    Categorical Summary:
    {categorical_summary}

    Use this dataset information to answer questions
    accurately. Do not invent statistics or results.
    """

    # --------------------------------
    # Initialize Chat History
    # --------------------------------

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # --------------------------------
    # Clear Chat Button
    # --------------------------------

    if st.button("🗑️ Clear Chat", key="clear_chat"):

        st.session_state.chat_history = []
        st.rerun()

    # --------------------------------
    # Display Previous Messages
    # --------------------------------

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # --------------------------------
    # User Question
    # --------------------------------

    question = st.chat_input(
        "Ask about delivery performance..."
    )

    if question and question.strip():

        question = question.strip()

        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("🤖 Analyzing your question..."):

                try:

                    answer = ask_chatbot(
                        question,
                        context,
                        st.session_state.chat_history[:-1]
                    )

                    if answer:

                        st.markdown(answer)

                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": answer
                        })

                    else:
                        st.warning(
                            "AI could not generate a response. "
                            "Please try again."
                        )

                except Exception as error:

                    st.error(
                        f"Chatbot error: {error}"
                    )

                    st.info(
                        "Please check your OpenAI API key "
                        "and internet connection."
                    )
