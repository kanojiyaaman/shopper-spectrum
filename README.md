# 🛒 Shopper Spectrum: Customer Segmentation and Product Recommendations in E-Commerce

This project helps e-commerce businesses analyze customer behavior and make smart product recommendations using Machine Learning.

## 🚀 Features

- 🎯 **Product Recommendation** using collaborative filtering
- 👥 **Customer Segmentation** with RFM analysis and clustering
- 📊 Interactive UI with **Streamlit**

---

## 🧠 Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn (KMeans Clustering, Cosine Similarity)
- Streamlit (Frontend Web App)
- Matplotlib, Seaborn (EDA Visualizations)

---

## 📁 Dataset Description

Columns:
- `InvoiceNo` – Transaction number
- `StockCode` – Product code
- `Description` – Product name
- `Quantity` – Purchased quantity
- `InvoiceDate` – Date of transaction
- `UnitPrice` – Price per item
- `CustomerID` – Unique customer ID
- `Country` – Customer location

---

## ⚙️ Installation & Setup

```bash
git clone https://github.com/your-username/shopper-spectrum.git
cd shopper-spectrum
pip install -r requirements.txt
streamlit run app.py

