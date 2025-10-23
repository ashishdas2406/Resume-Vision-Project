import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, make_scorer
from sklearn.linear_model import LinearRegression
import pickle

 
df = pd.read_csv('resume_scores.csv')

# Update these column names based on your actual CSV file
texts = df['resume_text']  # Change 'resume_text' to the actual column name for resume text
scores = df['score']  # Change 'score' to the actual column name for scores

# Initialize and fit the Vectorizer
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

# Separate features (X) and target variable (y)
y = scores

# Check the number of features
print(f"Number of features in dataset: {X.shape[1]}")

# Split the data into training and testing sets (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Ensure that the number of features in train and test sets are the same
assert X_train.shape[1] == X_test.shape[1], "Mismatch in number of features between training and test set"

# Train a Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Save the model and vectorizer to files
with open('resume_scoring_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

# Load the model and vectorizer from files (for demonstration purposes)
with open('resume_scoring_model.pkl', 'rb') as f:
    loaded_model = pickle.load(f)

with open('vectorizer.pkl', 'rb') as f:
    loaded_vectorizer = pickle.load(f)

# Get the original text data for the test set based on test indices
test_texts = texts.iloc[y_test.index]

# Transform the original test set resumes using the loaded vectorizer
X_test_transformed = loaded_vectorizer.transform(test_texts)

# Predict on the test set
y_pred = loaded_model.predict(X_test_transformed)

# Calculate Mean Squared Error
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse:.2f}")

# Check if the test set has more than 1 sample for R² score calculation
if len(y_test) > 1:
    r2 = r2_score(y_test, y_pred)
    print(f"R² Score: {r2:.2f}")
else:
    print("R² score is not well-defined for less than 2 samples.")

# Use Cross-Validation to calculate R² score across the entire dataset
r2_scorer = make_scorer(r2_score)
cross_val_r2_scores = cross_val_score(loaded_model, vectorizer.transform(texts), y, cv=5, scoring=r2_scorer)

# Print the cross-validated R² scores
print(f"Cross-Validated R² Scores: {cross_val_r2_scores.tolist()}")
print(f"Mean Cross-Validated R² Score: {np.mean(cross_val_r2_scores):.2f}")
