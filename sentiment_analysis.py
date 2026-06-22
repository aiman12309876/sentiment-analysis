import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("SENTIMENT ANALYSIS SYSTEM (ENHANCED)")
print("=" * 60)
print()

np.random.seed(42)

positive_reviews = [
    "I absolutely love this product! It's amazing and works perfectly.",
    "Great service and fast shipping! Highly recommend.",
    "Amazing quality! I'm very satisfied with my purchase.",
    "Good value for the price. Very happy with it.",
    "The customer support was very helpful and friendly.",
    "Excellent product! Will definitely buy again.",
    "Fantastic! Exceeded all my expectations.",
    "Works well. Happy with the purchase.",
    "Best product ever! I'm so happy with it.",
    "Really impressed with the quality and design.",
    "The team did an outstanding job. Very professional.",
    "Highly satisfied with my purchase. Worth every penny.",
    "This product changed my life. I love it!",
    "I would give it 10 stars if I could.",
    "Perfect! Exactly what I needed.",
    "Very happy with the service and product.",
    "The quality is top-notch. Highly recommended.",
    "Amazing experience from start to finish.",
    "Couldn't ask for anything better. Love it!",
    "I highly recommend this to everyone I know.",
    "Great value for money. Very pleased.",
    "The best decision I ever made.",
    "Absolutely love it! Will recommend to friends.",
    "Very good product. Meets all my needs.",
    "Super fast delivery and great quality.",
    "I'm very impressed. Works better than expected.",
    "The product is excellent. Very happy.",
    "Highly recommended. Great quality and value.",
    "Perfect product. Exactly as described.",
    "Great experience. Will buy from again."
]

negative_reviews = [
    "This is the worst thing I have ever bought. Completely useless.",
    "Not worth the money. Very disappointed with the quality.",
    "Terrible experience. Will never buy from them again.",
    "I hate this. It broke in one day of use.",
    "Waste of money. Completely useless product.",
    "Horrible quality. Avoid buying this product.",
    "I don't like it. Not what I expected at all.",
    "Very poor quality. Extremely disappointed.",
    "Worst purchase ever. I completely regret it.",
    "The product is faulty and completely useless.",
    "Complete waste of time and money. Terrible.",
    "I'm extremely disappointed with this product.",
    "Does not work as advertised. Very bad quality.",
    "Cheap material and broke immediately.",
    "Terrible customer service. Very rude and unhelpful.",
    "I wish I could return it and get my money back.",
    "False advertising. Very bad quality product.",
    "Not worth the price at all. Very poor quality.",
    "Very unhappy with this purchase. Terrible product.",
    "This is garbage. Do not buy this product.",
    "Worst experience ever. Regret buying it.",
    "I will never buy from them again. Terrible service.",
    "Very bad quality. The product broke very quickly.",
    "Not worth the money. Very disappointed.",
    "I had a terrible experience with this product.",
    "This is the worst product I have ever used.",
    "Terrible quality. Complete waste of money.",
    "I'm very unhappy with this purchase.",
    "The product stopped working after one use.",
    "Worst decision ever. I regret buying this."
]

neutral_reviews = [
    "The product works fine. Nothing special.",
    "This is okay. Not great, not bad.",
    "It's decent for the price. No complaints.",
    "Average product. Does what it says but nothing more.",
    "It's neither good nor bad. Just average.",
    "Decent quality for the price. Satisfactory.",
    "I'm neutral about this product. It works fine.",
    "It's fine. Nothing to complain about.",
    "Does the job but nothing extraordinary.",
    "It's an average product. Nothing special.",
    "The product is okay. No major issues.",
    "It works as expected. Not amazing but fine.",
    "Reasonable quality for the price.",
    "It's acceptable. No problems but not great.",
    "The product is satisfactory. Nothing outstanding.",
    "It's a decent product. Does what it needs to.",
    "Fine quality. Neither good nor bad.",
    "Average experience. Nothing exceptional.",
    "The product is functional but not impressive.",
    "It's acceptable for the price. No complaints.",
    "Decent product. Nothing to write home about.",
    "It works but there are better options.",
    "The product is okay. Serves its purpose.",
    "Average quality. Not great but not terrible.",
    "It's fine. Does the job adequately."
]

data = []
for text in positive_reviews:
    data.append((text, "positive"))
for text in negative_reviews:
    data.append((text, "negative"))
for text in neutral_reviews:
    data.append((text, "neutral"))

df = pd.DataFrame(data, columns=['text', 'sentiment'])

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

df['cleaned_text'] = df['text'].apply(clean_text)

X = df['cleaned_text']
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Naive Bayes': MultinomialNB(),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}

print("[1] Dataset Overview:")
print("-" * 40)
print(f"Total Records: {len(df)}")
print(f"Sentiment Distribution:")
print(df['sentiment'].value_counts())
print()

print("[2] Sample Data:")
print(df[['text', 'sentiment']].head(8))
print()

print("[3] Training Models:")
print("-" * 40)

results = {}
for name, model in models.items():
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    results[name] = {
        'model': model,
        'accuracy': acc,
        'predictions': y_pred
    }
    print(f"{name}: {acc * 100:.2f}%")

best_model = max(results, key=lambda x: results[x]['accuracy'])
print(f"\nBest Model: {best_model} with {results[best_model]['accuracy'] * 100:.2f}% accuracy")

print("\n[4] Classification Report (Best Model):")
print("-" * 40)
y_pred = results[best_model]['predictions']
print(classification_report(y_test, y_pred))

print("\n[5] Sample Predictions:")
print("-" * 40)
sample_indices = np.random.choice(len(X_test), 5, replace=False)
for idx in sample_indices:
    text = X_test.iloc[idx][:50] + "..."
    actual = y_test.iloc[idx]
    pred = y_pred[idx]
    print(f"  Text: {text}")
    print(f"  Actual: {actual}, Predicted: {pred}")
    print()

print("\n[6] Test with New Text:")
print("-" * 40)

def predict_sentiment(text):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    pred = results[best_model]['model'].predict(vec)[0]
    return pred

test_texts = [
    "I am really happy with this product! Highly recommend.",
    "This is terrible. I regret buying it completely.",
    "It's okay, nothing special about it.",
    "Absolutely amazing! Best purchase ever!",
    "Very poor quality. Extremely disappointed.",
    "The product is decent for the price.",
    "I love it! Highly recommended to everyone.",
    "Worst experience ever. Never again.",
    "It works but nothing impressive about it.",
    "Excellent service and great quality!"
]

for text in test_texts:
    sentiment = predict_sentiment(text)
    print(f"  Text: '{text}'")
    print(f"  Sentiment: {sentiment}")
    print()

print("=" * 60)
print("SENTIMENT ANALYSIS SYSTEM READY")
print("=" * 60)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
sentiment_counts = df['sentiment'].value_counts()
colors = ['green' if x == 'positive' else 'red' if x == 'negative' else 'gray' for x in sentiment_counts.index]
plt.bar(sentiment_counts.index, sentiment_counts.values, color=colors)
plt.xlabel('Sentiment')
plt.ylabel('Count')
plt.title('Sentiment Distribution')

plt.subplot(1, 3, 2)
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['negative', 'neutral', 'positive'],
            yticklabels=['negative', 'neutral', 'positive'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')

plt.subplot(1, 3, 3)
best_acc = results[best_model]['accuracy'] * 100
plt.text(0.5, 0.5, f'Best Model: {best_model}\nAccuracy: {best_acc:.1f}%',
         horizontalalignment='center',
         verticalalignment='center',
         fontsize=16, transform=plt.gca().transAxes)
plt.axis('off')
plt.title('Model Performance')

plt.tight_layout()
plt.show()