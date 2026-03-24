import mlflow
import pandas as pd
import mlflow.sklearn
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

EXPERIMENT_NAME = "qa_experiment"
RUN_NAME = "qa_run"

df = pd.read_csv("../data/processed/qa_processed.csv")

df = df.dropna(axis=0)
X = df['Processed_Question']
y = df['Processed_Answer']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

mlflow.set_experiment(EXPERIMENT_NAME)

runs = mlflow.search_runs(
    experiment_names=[EXPERIMENT_NAME],
    filter_string=f"tags.mlflow.runName = '{RUN_NAME}'",
    max_results=1
)

if runs.empty:
    raise RuntimeError(f"No MLflow run found with name '{RUN_NAME}'")

run_id = runs.iloc[0].run_id

qa_pipeline = mlflow.sklearn.load_model(model_uri=f"runs:/{run_id}/qa_pipeline")

y_pred = qa_pipeline.predict(X_test)

with mlflow.start_run(run_name='evaluation', run_id=run_id):
    f1 = f1_score(y_test, y_pred, average='macro')
    print(f"F1 score: {f1_score}")
    mlflow.log_metric("f1_score", f1)
