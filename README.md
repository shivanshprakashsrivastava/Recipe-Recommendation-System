# Machine Learning-Based Recipe Recommendation System Using Ingredients, Mood, Category and Dietary Preferences

A Machine Learning-based desktop application developed using **Python** and **Tkinter** that recommends recipes based on user-provided ingredients, mood, food category, dietary preferences, and cooking time. The system combines Natural Language Processing (NLP), Machine Learning models, and intelligent filtering techniques to provide personalized recipe recommendations through an interactive graphical user interface.

## Patent

**Patent Status:** Patent Application Filed
**Patent Application Number:** 202511047654
The proposed system introduces an intelligent recipe recommendation methodology that integrates ingredient-based search, personalized filtering, machine learning prediction models, and recommendation techniques to enhance recipe discovery and user experience.

# Project Overview

Finding recipes that match available ingredients and personal preferences is often difficult. Most online platforms provide generic search functionality without considering multiple user preferences simultaneously.

This project addresses that problem by developing a desktop-based recommendation system capable of suggesting recipes based on:

* Available Ingredients
* Mood
* Food Category
* Dietary Preferences
* Cooking Time
* Recipe Similarity

The application works completely offline after setup and provides an intuitive graphical interface for searching, analyzing, and managing recipes.

# Key Features

## Ingredient-Based Recipe Recommendation
Users can enter one or more available ingredients to receive relevant recipe recommendations.
Example:
* Tomato
* Onion
* Potato
* Rice
The recommendation engine ranks recipes according to ingredient similarity.

## Mood-Based Recommendation
Recipes can be filtered according to mood.
Available moods include:
* Sweet
* Spicy
* Sour
* Bitter
The mood prediction model assists users in discovering recipes matching their desired taste profile.

## Category-Based Filtering
Recipes can be filtered by category such as:
* Breakfast
* Lunch
* Dinner
* Snacks
* Dessert
* Side Dish
* Main Course
* Appetizer

## Dietary Preference Filter
The application supports multiple dietary filters including:
* Vegetarian
* Non-Vegetarian
* High Protein
* Sugar Free
* Gluten Free
* Sattvic
This enables personalized recommendations according to dietary needs.

## Cooking Time Filter
Users can specify the maximum cooking time using the time filter.
Only recipes satisfying the selected cooking duration are recommended.

## Recipe Details
Selecting a recipe displays detailed information including:
* Ingredients
* Cooking Instructions
* Cuisine
* Course
* Preparation Time
* Cooking Time
* Total Time
* Servings
* Calories
* Dietary Information

## Dish Analysis
The application analyzes each recipe and provides useful information such as:
* Difficulty Level
* Estimated Cooking Time
* Ingredient Count
* Instruction Steps
* Cuisine Information
* Nutritional Insights

## Smart Pantry
The Smart Pantry allows users to:
* Store available ingredients
* Maintain pantry inventory
* Recommend recipes using pantry items
* Remove ingredients after cooking
This improves recommendation accuracy while reducing food waste.

## Favorites
Users can:
* Add favorite recipes
* Remove recipes
* Access saved recipes instantly

## Similar Recipe Recommendation
After selecting a recipe, the system recommends similar dishes using Natural Language Processing techniques.

## Food ID Search
Recipes can also be searched directly using their unique Food ID.

# Machine Learning Techniques Used
The project combines multiple Machine Learning and NLP techniques.

## TF-IDF Vectorization
Used to convert textual ingredient information into numerical feature vectors for similarity computation.
Purpose:
* Ingredient representation
* Text feature extraction
* Similarity computation

## Cosine Similarity
Used for:
* Ingredient matching
* Similar recipe recommendation
Recipes with higher similarity scores are ranked higher.

## Ridge Regression
Used to estimate cooking time based on recipe characteristics.
Input features include:
* Ingredient Count
* Instruction Steps
* Meat Presence
* Dairy Presence
* Dietary Features

## Logistic Regression
Used for classification tasks including:
* Difficulty Prediction
* Mood Prediction

## Feature Engineering
Several meaningful features are generated from the dataset including:
* Ingredient Count
* Number of Cooking Steps
* Presence of Meat
* Presence of Dairy
* Vegetarian Flag
* High Protein Flag
* Sugar Free Flag
These engineered features improve prediction performance.

# Technologies Used
Programming Language
* Python
GUI
* Tkinter
Machine Learning
* Scikit-learn
Data Processing
* Pandas
* NumPy
Natural Language Processing
* TF-IDF Vectorizer
* Cosine Similarity
Visualization
* Matplotlib
Image Processing
* Pillow

# Project Structure

Recipe-Recommendation-System/
│
├── recipe_recommendation_system.py
├── indian_food_dataset.csv
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
│
├── images/
│   └── System_Architecture.png
│
└── screenshots/

# System Architecture
It illustrates:
* User Input
* Dataset
* Preprocessing
* Machine Learning Models
* Recommendation Engine
* Graphical User Interface

# Dataset
The dataset contains recipe-related information including and downloaded from Kaggle:
* Recipe Name
* Ingredients
* Instructions
* Cuisine
* Course
* Diet
* Preparation Time
* Cooking Time
* Total Time
* Calories
* Servings
* Food ID

# Author

**Shivansh Prakash Srivastava**
Electronics and Communication Engineering
Machine Learning | Embedded Systems 

# License

This project is distributed under the MIT License.

