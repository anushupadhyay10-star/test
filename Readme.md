# MovieLens Recommendation Engine Pipeline

This repository contains a complete training pipeline (`train.py`) that trains and exports six different recommendation system algorithms using the MovieLens dataset. The saved model artifacts are saved under the `models/` directory for downstream inference or UI integration (e.g., Streamlit).

---
## To access the data kindly follow the link: https://docs.google.com/spreadsheets/d/194Ajh1awdFCBYBKyji4WpG9qhSKsTyS7/edit?usp=drive_link&ouid=105494567671032647085&rtpof=true&sd=true
## 📌 Features & Algorithms Trained

1. **Popularity-Based Filtering:** Generates movie statistics (average rating, total counts) for quick baseline recommendations.
2. **Content-Based Filtering:** Uses TF-IDF vectorization and Cosine Similarity on movie genres.
3. **Collaborative Filtering:** Computes User-User and Item-Item Cosine Similarity matrices.
4. **Matrix Factorization (SVD):** Trains a Singular Value Decomposition model using `scikit-surprise`.
5. **Neural Collaborative Filtering (NCF):** Implements a PyTorch Multi-Layer Perceptron (MLP) deep learning model with user and item embeddings.

---

## 📁 Required Project Structure

Ensure your project folder is organized as follows before running the training script:

```text
.
├── train.py
├── ratings.dat
├── movies.dat
├── users.dat
├── requirements.txt
└── README.md