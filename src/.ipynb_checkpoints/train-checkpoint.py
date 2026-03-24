import mlflow
import pandas as pd
import mlflow.sklearn
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv("../data/processed/qa_processed.csv")

df = df.dropna(axis=0)
X = df['Processed_Question']
y = df['Processed_Answer']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2)
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

mlflow.set_experiment("qa_experiment")

with mlflow.start_run(run_name="qa_run"):
    mlflow.log_params({
        "vectorizer": "tfidf",
        "max_features": 10000,
        "ngram_range": "(1, 2)",
        "classifier": "LinearSVC"
    })

    pipe = Pipeline([
        ("vectorizer", vectorizer),
        ("classifier", LinearSVC(class_weight='balanced'))
    ])

    pipe.named_steps['classifier'].fit(X_train_vec, y_train)

    y_pred = pipe.named_steps['classifier'].predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy}")

    mlflow.log_metric("accuracy", accuracy)

    mlflow.sklearn.log_model(pipe, "qa_pipeline")
