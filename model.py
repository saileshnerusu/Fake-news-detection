# model.py
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# --------- LOAD DATA ----------
fake_df = pd.read_csv("dataset/fake.csv")
real_df = pd.read_csv("dataset/real.csv")

# CHANGE THIS COLUMN NAME IF NEEDED
TEXT_COLUMN = fake_df.columns[0]  # automatically picks first column (change if needed)

# Keep only the text column
fake_df = fake_df[[TEXT_COLUMN]].copy()
real_df = real_df[[TEXT_COLUMN]].copy()

# Labels: 0 -> fake, 1 -> real
fake_df["label"] = 0
real_df["label"] = 1

df = pd.concat([fake_df, real_df], ignore_index=True)

# --------- CLEAN DATA ----------
df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str)
df = df[df[TEXT_COLUMN].str.strip() != ""]

print("Total samples after cleaning:", len(df))
print(df["label"].value_counts())

# --------- TRAINING ----------
X = df[TEXT_COLUMN].values
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1,2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# Evaluate
y_pred = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save artifacts
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
print("Saved model.pkl and vectorizer.pkl")
TfidfVectorizer(stop_words="english", ngram_range=(1,2), max_df=0.7)