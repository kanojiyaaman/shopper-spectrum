import streamlit as st
import pandas as pd
import pickle

# Load Models
rfm_model = pickle.load(open("models/rfm_kmeans_model.pkl", "rb"))
item_similarity = pd.read_pickle("models/item_similarity.pkl")

# Build cleaned index for matching
original_index = item_similarity.index
cleaned_index = original_index.str.strip().str.lower()
item_similarity.index = cleaned_index
name_lookup = dict(zip(cleaned_index, original_index))  # For showing original names

# Streamlit settings
st.set_page_config(page_title="Shopper Spectrum", layout="wide")
st.title("🛒 Shopper Spectrum: E-Commerce Insights App")
st.markdown("Built with 💡 RFM Segmentation + Collaborative Filtering")

# Sidebar module selection
st.sidebar.header("Choose a Module")
module = st.sidebar.radio("Go to:", ["📦 Product Recommendation", "🧑 Customer Segmentation"])

# ---------------- Product Recommendation -----------------
if module == "📦 Product Recommendation":
    st.header("🔍 Get Similar Products")

    with st.form(key="recommend_form"):
        product_name = st.text_input("Enter a Product Name:").strip()
        show_samples = st.checkbox("Show sample product names")
        submit = st.form_submit_button("🔁 Recommend")

    if show_samples:
        st.write("📌 Sample product names:")
        st.code(list(original_index[:10]), language="python")

    if submit:
        # Normalize input for matching
        product_name_clean = product_name.strip().lower()

        if product_name_clean in item_similarity.index:
            sim_scores = item_similarity.loc[product_name_clean].sort_values(ascending=False)[1:6]
            st.success("🎯 Top 5 Recommended Products:")
            for i, prod in enumerate(sim_scores.index, 1):
                st.write(f"{i}. {name_lookup.get(prod, prod)}")
        else:
            st.warning("⚠️ Product not found! Please try another name or check for typos.")

# ---------------- Customer Segmentation -----------------
elif module == "🧑 Customer Segmentation":
    st.header("📊 Predict Customer Segment")

    recency = st.number_input("Recency (days ago)", min_value=0, step=1)
    frequency = st.number_input("Frequency (number of purchases)", min_value=0, step=1)
    monetary = st.number_input("Monetary Value (₹ spent)", min_value=0.0, step=1.0)

    if st.button("📌 Predict Cluster"):
        input_data = pd.DataFrame([[recency, frequency, monetary]],
                                  columns=['Recency', 'Frequency', 'Monetary'])

        try:
            scaler = pickle.load(open("models/scaler.pkl", "rb"))
            scaled = scaler.transform(input_data)
        except:
            from sklearn.preprocessing import StandardScaler
            st.warning("⚠️ Using default scaling. Please ensure consistent scaling during training and prediction.")
            scaler = StandardScaler()
            scaled = scaler.fit_transform(input_data)

        cluster = rfm_model.predict(scaled)[0]

        labels = {
            0: "💎 High-Value",
            1: "🧍 Regular",
            2: "🔁 Occasional",
            3: "⚠️ At-Risk"
        }

        label = labels.get(cluster, f"Cluster {cluster}")
        st.success(f"📌 Predicted Segment: {label}")

