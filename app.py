"""
app.py

Email Spam Detection - Streamlit Frontend
----------------------------------------------
A simple web UI that lets a user paste an email/message, sends it to the
FastAPI backend (main.py) at http://127.0.0.1:8000/predict, and displays
whether the message is Spam or Not Spam along with the model's confidence.

Run:
    python -m streamlit run app.py

Make sure the backend is already running:
    python -m uvicorn main:app --reload --port 8000
"""
 
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/predict"
API_HEALTH_URL = "http://127.0.0.1:8000/health"

st.set_page_config(page_title="Email Spam Detection", page_icon="📧", layout="centered")

st.title("📧 Email Spam Detection")
st.subheader("Machine Learning Based Spam Message Classifier")

st.write(
    "Paste an email or text message below and click **Check Message** to find out "
    "whether it is Spam or Not Spam. The prediction is made by a TF-IDF + "
    "Multinomial Naive Bayes model trained locally."
)

message = st.text_area(
    "Enter your email or message here...",
    height=180,
    placeholder="e.g. Congratulations! You have won a free prize, click here to claim...",
)

check_clicked = st.button("Check Message", type="primary")

if check_clicked:
    if not message or message.strip() == "":
        st.warning("Please enter a message before clicking 'Check Message'.")
    else:
        try:
            response = requests.post(API_URL, json={"message": message}, timeout=10)

            if response.status_code == 200:
                result = response.json()
                prediction = result.get("prediction")
                confidence = result.get("confidence")

                st.markdown("---")
                if prediction == "Spam":
                    st.error(f"🚨 SPAM DETECTED\n\nConfidence: {confidence:.2f}%")
                else:
                    st.success(f"✅ NOT SPAM\n\nConfidence: {confidence:.2f}%")

                with st.expander("Show raw API response"):
                    st.json(result)
            else:
                st.error(
                    f"Backend returned an error (status code {response.status_code}). "
                    f"Details: {response.text}"
                )

        except requests.exceptions.ConnectionError:
            st.error(
                "Unable to connect to the FastAPI backend.\n\n"
                "Please start the backend using:\n\n"
                "```\npython -m uvicorn main:app --reload --port 8000\n```"
            )
        except requests.exceptions.Timeout:
            st.error("The request to the backend timed out. Please try again.")
        except Exception as error:
            st.error(f"An unexpected error occurred: {error}")

st.markdown("---")
st.info(
    "ℹ️ This app requires the FastAPI backend to be running separately at "
    "http://127.0.0.1:8000. Start it with:\n\n"
    "`python -m uvicorn main:app --reload --port 8000`"
)

# Optional small backend status indicator in the sidebar
with st.sidebar:
    st.header("Backend Status")
    try:  
        health_response = requests.get(API_HEALTH_URL, timeout=3)
        if health_response.status_code == 200:
            st.success("Backend is online ✅")
        else:
            st.warning("Backend responded with an unexpected status.")
    except Exception:
        st.error("Backend is offline ❌")
        st.caption("Start it with: python -m uvicorn main:app --reload --port 8000")
