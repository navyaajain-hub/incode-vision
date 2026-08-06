# Machine Learning Tasks - Incode Vision

This repository contains implementations for two machine learning tasks: a **Linear Regression Model** for house price prediction and a **Spam Email Classifier** using Natural Language Processing (NLP).

## 📁 Repository Structure

incode-vision/
├── regression.py     # Task 02: Linear Regression Model
├── spam.py           # Task 03: Spam Email Classifier
├── Figure_1.tif       # Output visualization plot
└── README.md         # Project documentation


## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.8+ installed on your system. Install all necessary dependencies by running:
pip install numpy pandas matplotlib seaborn scikit-learn


## 📌 Task Details & Execution

### Task 01: Linear Regression Model

* **File:** `regression.py`
* **Description:** Implements a full end-to-end Machine Learning pipeline using `scikit-learn` to predict house prices based on features such as area, number of bedrooms, location, and property age.
* **Key Features:**
* Handles missing values using `SimpleImputer`.
* Feature scaling with `StandardScaler` and categorical encoding with `OneHotEncoder`.
* Evaluates performance using Mean Squared Error (MSE) and $R^2$ Score.
* Visualizes actual vs. predicted values via `matplotlib` and `seaborn`.


**Run command:**
python regression.py

### Task 02: Spam Email Classifier

* **File:** `spam.py`
* **Description:** Builds a text classification model to distinguish between spam and legitimate (ham) messages using Natural Language Processing (NLP).
* **Key Features:**
* Preprocesses text using tokenization, stopword removal, and TF-IDF Vectorization (`TfidfVectorizer`).
* Trains a Naive Bayes (`MultinomialNB`) classification model.
* Evaluates model performance using Accuracy, Precision, Recall, and F1-score metrics.
* Includes an interactive prediction interface for testing custom user messages.


**Run command:**
python spam.py


## 🛠️ Built With

* [Python](https://www.python.org/)
* [scikit-learn](https://scikit-learn.org/)
* [Pandas](https://pandas.pydata.org/)
* [NumPy](https://numpy.org/)
* [Matplotlib](https://matplotlib.org/)
* [Seaborn](https://seaborn.pydata.org/)

![House Price Plot](plot.jpeg)