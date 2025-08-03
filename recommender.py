import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
import numpy as np
import pickle
import os

# Load data
df = pd.read_csv("data/ecommerce.csv", encoding='ISO-8859-1')

# Clean data
df.dropna(subset=['CustomerID'], inplace=True)
df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]

# Build item-user matrix
item_user_matrix = df.pivot_table(index='Description', columns='CustomerID', values='Quantity', aggfunc='sum', fill_value=0)

# Convert to sparse matrix
sparse_matrix = csr_matrix(item_user_matrix.values)

# Compute similarity
item_similarity = cosine_similarity(sparse_matrix)

# Convert to dataframe
similarity_df = pd.DataFrame(item_similarity, index=item_user_matrix.index, columns=item_user_matrix.index)

# Save similarity matrix
os.makedirs("models", exist_ok=True)
similarity_df.to_pickle("models/item_similarity.pkl")

print("✅ Product similarity matrix created and saved.")
