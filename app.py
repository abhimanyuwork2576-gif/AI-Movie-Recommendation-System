import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Hybrid Movie Recommendation System",
    layout="wide"
)

# --------------------------------------------------
# Load Datasets
# --------------------------------------------------
movies = pd.read_csv("movies.csv")
ratings = pd.read_csv("ratings.csv")

# --------------------------------------------------
# Sidebar
# --------------------------------------------------
with st.sidebar:
    st.header("Project Information")

    st.markdown("""
    **Technology Stack**

    - Python
    - Pandas
    - Scikit-Learn
    - Streamlit

    **Recommendation Techniques**

    - Content-Based Filtering
    - Collaborative Filtering
    - TF-IDF Vectorization
    - Cosine Similarity

    **Project Type**

    Machine Learning Based Recommendation System
    """)

# --------------------------------------------------
# Header
# --------------------------------------------------
st.title("Hybrid Movie Recommendation System Using Machine Learning")

st.markdown("""
This application recommends movies using two different approaches:

1. Content-Based Filtering
2. Collaborative Filtering

The system analyzes movie genres and user rating patterns to generate relevant recommendations.
""")

# --------------------------------------------------
# Dataset Statistics
# --------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    st.metric("Total Movies", len(movies))

with col2:
    st.metric("Total Ratings", len(ratings))

st.markdown("---")

# --------------------------------------------------
# Content-Based Filtering
# --------------------------------------------------
tfidf = TfidfVectorizer(stop_words="english")

tfidf_matrix = tfidf.fit_transform(
    movies["genres"].fillna("")
)

cosine_sim = cosine_similarity(
    tfidf_matrix,
    tfidf_matrix
)

def recommend_movie(title):
    try:
        idx = movies[
            movies["title"] == title
        ].index[0]

        sim_scores = list(
            enumerate(cosine_sim[idx])
        )

        sim_scores = sorted(
            sim_scores,
            key=lambda x: x[1],
            reverse=True
        )

        recommendations = [
            movies.iloc[i[0]]["title"]
            for i in sim_scores[1:6]
        ]

        return recommendations

    except:
        return ["Movie not found in dataset"]

# --------------------------------------------------
# Collaborative Filtering
# --------------------------------------------------
user_movie_matrix = ratings.pivot_table(
    index="userId",
    columns="movieId",
    values="rating"
)

user_movie_matrix_filled = (
    user_movie_matrix.fillna(0)
)

user_similarity = cosine_similarity(
    user_movie_matrix_filled
)

def recommend_for_user(user_id, n=5):
    try:
        similar_users = user_similarity[
            user_id - 1
        ]

        top_user = similar_users.argsort()[-2]

        rec_movies = ratings[
            ratings["userId"] == top_user
        ]["movieId"].head(n)

        recommendations = movies[
            movies["movieId"].isin(rec_movies)
        ]["title"].tolist()

        return recommendations

    except:
        return ["User ID not found"]

# --------------------------------------------------
# Main Layout
# --------------------------------------------------
left_column, right_column = st.columns(2)

# --------------------------------------------------
# Content-Based Recommendation
# --------------------------------------------------
with left_column:

    st.subheader(
        "Content-Based Recommendation"
    )

    movie_name = st.selectbox(
        "Select a Movie",
        movies["title"].dropna().values
    )

    if st.button(
        "Generate Recommendations"
    ):

        with st.spinner(
            "Processing request..."
        ):

            recommendations = recommend_movie(
                movie_name
            )

        st.subheader(
            "Recommended Movies"
        )

        for i, movie in enumerate(
            recommendations,
            start=1
        ):
            st.write(f"{i}. {movie}")

# --------------------------------------------------
# Collaborative Recommendation
# --------------------------------------------------
with right_column:

    st.subheader(
        "Collaborative Filtering Recommendation"
    )

    max_user = int(
        ratings["userId"].max()
    )

    user_id = st.number_input(
        "Enter User ID",
        min_value=1,
        max_value=max_user,
        step=1
    )

    if st.button(
        "Generate User Recommendations"
    ):

        with st.spinner(
            "Processing request..."
        ):

            user_recommendations = (
                recommend_for_user(
                    int(user_id)
                )
            )

        st.subheader(
            "Recommended Movies"
        )

        for i, movie in enumerate(
            user_recommendations,
            start=1
        ):
            st.write(f"{i}. {movie}")

# --------------------------------------------------
# Top Rated Movies
# --------------------------------------------------
st.markdown("---")

st.header("Top Rated Movies")

top_movies = (
    ratings.groupby("movieId")["rating"]
    .mean()
    .sort_values(
        ascending=False
    )
    .head(10)
)

for movie_id in top_movies.index:

    movie_title = movies[
        movies["movieId"] == movie_id
    ]["title"].values

    if len(movie_title) > 0:
        st.write(movie_title[0])

# --------------------------------------------------
# Footer
# --------------------------------------------------
st.markdown("---")

st.markdown("""
### Project Summary

This project implements a Hybrid Movie Recommendation System using Machine Learning techniques.

**Methods Used**
- Content-Based Filtering
- Collaborative Filtering
- TF-IDF Vectorization
- Cosine Similarity Analysis

Developed as part of a Machine Learning Internship Project.
""")