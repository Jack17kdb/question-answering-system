import re
import spacy
import mlflow
import mlflow.sklearn

nlp = spacy.load("en_core_web_sm", disable=['ner'])

EXPERIMENT_NAME = "qa_experiment"
RUN_NAME = "qa_run"

runs = mlflow.search_runs(
    experiment_names=[EXPERIMENT_NAME],
    filter_string=f"tags.mlflow.runName = '{RUN_NAME}'",
    max_results=1
)

if runs.empty:
    raise RuntimeError(f"No MLflow run found with name '{RUN_NAME}'")

run_id = runs.iloc[0].run_id

qa_pipeline = mlflow.sklearn.load_model(model_uri=f"runs:/{run_id}/qa_pipeline")

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text

def preprocess_text(text):
    docs = nlp(clean_text(text))
    tokens = [
        token.lemma_
        for token in docs
        if not token.is_stop and not token.is_punct
    ]
    return " ".join(tokens)

def predict_answer(question):
    processed_question = preprocess_text(question)
    answer = qa_pipeline.predict([processed_question])[0]
    return answer

if __name__ == "__main__":
    question = "Where was beyonce born?"
    answer = predict_answer(question)
    print(f"Question: {question}")
    print(f"Predicted Answer: {answer}")
