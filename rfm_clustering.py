import streamlit as st
import pandas as pd
import pickle
from difflib import get_close_matches

# ---------- Load Data ----------
# Load product data
df = pd.read_csv("data/ecommerce.csv", encoding="ISO-8859-1")
products = df["Description"].dropna().unique()

# Load similarity matrix
with open("models/product_similarity.pkl", "rb") as f:
    similarity_matrix = pickle.load(f)

# ---------- Helper Functions ----------

def get_best_match(input_name):
    matches = get_close_matches(input_name, products, n=1, cutoff=0.6)
    return matches[0] if matches else None

def recommend_products(product_name):
    if product_name not in products:
        return []
    index = list(products).index(product_name)
    sim_scores = list(enumerate(similarity_matrix[index]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:6]
    return [products[i[0]] for i in sim_scores]

# ---------- Streamlit UI ----------

st.set_page_config(page_title="Shopper Spectrum", layout="wide")

st.sidebar.title("Choose a Module")
module = st.sidebar.radio("Go to:", ["Product Recommendation", "Customer Segmentation"])

if module == "Product Recommendation":
    st.title("🛍️ Shopper Spectrum: E-Commerce Insights App")
    st.caption("Built with 💡 RFM Segmentation + Collaborative Filtering")

    st.subheader("🔍 Get Similar Products")
    product_input = st.text_input("Enter a Product Name:")

    if st.button("🔁 Recommend"):
        if product_input:
            matched_product = get_best_match(product_input.strip())

            if matched_product:
                st.success(f"Showing results for: **{matched_product}**")
                recommendations = recommend_products(matched_product)

                if recommendations:
                    st.write("### 🧠 You may also like:")
                    for rec in recommendations:
                        st.write(f"✅ {rec}")
                else:
                    st.warning("No similar products found.")
            else:
                st.error("❌ Product not found. Please try another name.")
        else:
            st.warning("⚠️ Please enter a product name.")

elif module == "Customer Segmentation":
    st.title("📊 Customer Segmentation")
    st.info("This module is under development or available in another file.")

