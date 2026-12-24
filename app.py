
import streamlit as st
import joblib

# Load trained model and vectorizer
model = joblib.load("sentiment_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

st.title("Product Review Sentiment Analysis")
st.write("Enter a product review to predict its sentiment.")

review = st.text_area("Write your product review:")

if st.button("Analyze Sentiment"):
    if review.strip():
        review_vector = tfidf.transform([review])
        prediction = model.predict(review_vector)[0]

        if prediction == 1:
            st.success("Positive Review 😊")
        else:
            st.error("Negative Review 😞")
    else:
        st.warning("Please enter a review.")