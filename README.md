# AI-Based Movie Recommendation System

## Overview

This project is an AI-based Movie Recommendation System developed as part of the CodSoft AI Internship Program.

The application recommends movies using two recommendation techniques:

* Content-Based Filtering
* Collaborative Filtering

The system analyzes movie genres and user rating patterns to provide personalized movie recommendations through an interactive web interface.

## Features

* Content-Based Movie Recommendation
* User-Based Collaborative Filtering
* TF-IDF Vectorization
* Cosine Similarity Analysis
* Interactive Streamlit Interface
* Top Rated Movies Section
* User-Friendly Recommendation Dashboard

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* Streamlit

## AI Techniques Implemented

### Content-Based Filtering

Movies are recommended based on genre similarity using:

* TF-IDF Vectorization
* Cosine Similarity

### Collaborative Filtering

Movies are recommended based on similarities between users and their movie rating behavior.

## Dataset

The project utilizes:

* movies.csv
* ratings.csv

## Project Structure

AI-Movie-Recommendation-System/

├── app.py

├── movies.csv

├── ratings.csv

├── requirements.txt

├── README.md

└── .gitignore

## Installation

### Clone the Repository

```bash
git clone https://github.com/abhimanyuwork2576-gif/AI-Movie-Recommendation-System.git
```

### Navigate to Project Directory

```bash
cd AI-Movie-Recommendation-System
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Application

```bash
streamlit run app.py
```

## Future Enhancements

* Movie Poster Integration
* Advanced Recommendation Algorithms
* Real-Time Movie Database Integration
* Personalized User Profiles
* Improved Recommendation Accuracy

## Internship Information

This project was developed and submitted as part of the **CodSoft AI Internship Program**.

## Author

**Abhimanyu Singh**

GitHub: https://github.com/abhimanyuwork2576-gif
