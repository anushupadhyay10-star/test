#!/usr/bin/env python
# train.py

import os
import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from surprise import Dataset as SurpriseDataset
from surprise import Reader, SVD
from surprise.model_selection import train_test_split as surprise_train_test_split

os.makedirs("models", exist_ok=True)

print("1. Loading Data...")
ratings = pd.read_csv("ratings.dat", sep="::", engine="python", names=["UserID", "MovieID", "Rating", "Timestamp"])
movies = pd.read_csv("movies.dat", sep="::", engine="python", encoding="latin1", names=["MovieID", "Title", "Genres"])
users = pd.read_csv("users.dat", sep="::", engine="python", names=["UserID", "Gender", "Age", "Occupation", "Zip"])

df = ratings.merge(movies, on="MovieID").merge(users, on="UserID")
train_df, _ = train_test_split(df, test_size=0.2, random_state=42, shuffle=True)

# Save processed metadata for Streamlit
joblib.dump(movies, "models/movies_df.pkl")
joblib.dump(df[["UserID", "MovieID", "Rating", "Title"]], "models/ratings_df.pkl")

print("2. Training Popularity Model...")
movie_stats = train_df.groupby("Title").agg(
    Average_Rating=("Rating", "mean"),
    Rating_Count=("Rating", "count")
).reset_index()
joblib.dump(movie_stats, "models/popularity_model.pkl")

print("3. Training Content-Based Model...")
movies_clean = movies.copy()
movies_clean["Genres_Clean"] = movies_clean["Genres"].str.replace("|", " ", regex=False)

tfidf = TfidfVectorizer()
genre_matrix = tfidf.fit_transform(movies_clean["Genres_Clean"])
cosine_sim = cosine_similarity(genre_matrix, genre_matrix)
movie_indices = pd.Series(movies_clean.index, index=movies_clean["Title"]).drop_duplicates()

joblib.dump(cosine_sim, "models/content_similarity.pkl")
joblib.dump(movie_indices, "models/movie_indices.pkl")

print("4. Training Collaborative Filtering...")
user_movie_matrix = train_df.pivot_table(index="UserID", columns="Title", values="Rating")
user_movie_filled = user_movie_matrix.fillna(0)

user_similarity = pd.DataFrame(
    cosine_similarity(user_movie_filled), 
    index=user_movie_filled.index, 
    columns=user_movie_filled.index
)

movie_user_matrix = user_movie_matrix.T.fillna(0)
movie_similarity = pd.DataFrame(
    cosine_similarity(movie_user_matrix), 
    index=movie_user_matrix.index, 
    columns=movie_user_matrix.index
)

joblib.dump(user_similarity, "models/user_similarity.pkl")
joblib.dump(movie_similarity, "models/movie_similarity.pkl")
joblib.dump(user_movie_matrix, "models/user_movie_matrix.pkl")

print("5. Training Matrix Factorization (SVD)...")
reader = Reader(rating_scale=(1, 5))
surprise_data = SurpriseDataset.load_from_df(df[["UserID", "MovieID", "Rating"]], reader)
sp_trainset, _ = surprise_train_test_split(surprise_data, test_size=0.2, random_state=42)

svd_model = SVD(n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02, random_state=42)
svd_model.fit(sp_trainset)
joblib.dump(svd_model, "models/svd_model.pkl")

print("6. Training Neural Collaborative Filtering (NCF)...")
ncf_ratings = ratings[["UserID", "MovieID", "Rating"]].copy()

user_encoder = LabelEncoder()
movie_encoder = LabelEncoder()

ncf_ratings["user"] = user_encoder.fit_transform(ncf_ratings["UserID"])
ncf_ratings["movie"] = movie_encoder.fit_transform(ncf_ratings["MovieID"])
ncf_ratings["rating"] = (ncf_ratings["Rating"] - 1.0) / 4.0

num_users = ncf_ratings["user"].nunique()
num_movies = ncf_ratings["movie"].nunique()

joblib.dump(user_encoder, "models/user_encoder.pkl")
joblib.dump(movie_encoder, "models/movie_encoder.pkl")
joblib.dump({"num_users": num_users, "num_movies": num_movies}, "models/ncf_meta.pkl")

class NeuralCollaborativeFiltering(nn.Module):
    def __init__(self, num_users, num_movies, embedding_dim=64, dropout=0.3):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.movie_embedding = nn.Embedding(num_movies, embedding_dim)
        self.embedding_dropout = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, user, movie):
        u_emb = self.user_embedding(user)
        m_emb = self.movie_embedding(movie)
        x = torch.cat([u_emb, m_emb], dim=1)
        x = self.embedding_dropout(x)
        return self.mlp(x).squeeze()

ncf_model = NeuralCollaborativeFiltering(num_users, num_movies, embedding_dim=64, dropout=0.3)
torch.save(ncf_model.state_dict(), "models/ncf_model.pt")

print("Training Complete! All artifacts saved in 'models/' directory.")