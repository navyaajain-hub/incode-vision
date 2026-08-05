import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score

# 1. Sample labeled dataset
data = pd.DataFrame({
    'text': [
        "Congratulations! You won a $1,000 gift card, click here to claim now!",
        "Hey, are we still meeting for lunch at 1 PM today?",
        "URGENT: Your account balance is zero. Update your banking details immediately.",
        "Please find attached the report for this week's project status.",
        "Free entry in a 2k a week competition! Text WIN to 80082.",
        "Don't forget to push your code changes to GitHub before EOD.",
        "Claim your cash prize of $5000 now by entering your passcode.",
        "Can you review the pull request when you get a chance?"
    ],
    'label': ['spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham']
})

# 2. Train/Test Split
X = data['text']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# 3. Text Preprocessing & Classifier Pipeline (Stopwords handled inside TF-IDF)
spam_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', lowercase=True)),
    ('classifier', MultinomialNB())
])

# 4. Train Model
spam_pipeline.fit(X_train, y_train)

# 5. Predictions & Evaluation
y_pred = spam_pipeline.predict(X_test)

print("--- Model Evaluation Metrics ---")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.2f}")
print(f"Precision: {precision_score(y_test, y_pred, pos_label='spam'):.2f}")
print(f"Recall:    {recall_score(y_test, y_pred, pos_label='spam'):.2f}")
print(f"F1-score:  {f1_score(y_test, y_pred, pos_label='spam'):.2f}\n")
print(classification_report(y_test, y_pred))

# 6. Interactive Interface Function
def predict_message(message: str):
    prediction = spam_pipeline.predict([message])[0]
    probabilities = spam_pipeline.predict_proba([message])[0]
    classes = spam_pipeline.classes_
    confidence = max(probabilities) * 100
    
    return f"Result: [{prediction.upper()}] with {confidence:.1f}% confidence."

# Test the interface
test_msg_1 = "Win a free brand new iPhone today! Click the link below."
test_msg_2 = "Let me know when you've finished updating the documentation."

print("--- Interactive Testing ---")
print(f"Input: '{test_msg_1}'\n{predict_message(test_msg_1)}\n")
print(f"Input: '{test_msg_2}'\n{predict_message(test_msg_2)}")