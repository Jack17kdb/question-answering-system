import re
import json
import spacy
import pandas as pd

nlp = spacy.load("en_core_web_sm", disable=['ner'])

RAW_DATA_DIR = "../data/raw"
PROCESSED_DATA_DIR = "../data/processed"

def json_to_csv(json_file: str):
    json_path = f"{RAW_DATA_DIR}/{json_file}"

    with open(json_path, "r") as f:
        info = json.load(f)

    qa_pairs = []

    for data in info['data']:
        for paragraph in data['paragraphs']:
            for qas in paragraph['qas']:
                question = qas['question'].strip()
                answer = qas['answers'][0]['text'].strip() or ""
                qa_pairs.append([question, answer])

    df = pd.DataFrame(qa_pairs, columns=["question", "answer"])

    csv_path = f"{RAW_DATA_DIR}/qa.csv"
    df.to_csv(csv_path, index=False)

    print(f"CSV file saved to: {csv_path}")
    return df

def clean_text(text):
    text = text.lower().strip()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    return text

def spacy_preprocess(text):
    docs = nlp(text)
    tokens = [
        token.lemma_
        for token in docs
        if not token.is_stop and not token.is_punct
    ]
    return " ".join(tokens)

def preprocess(csv_file: str):
    csv_path = f"{RAW_DATA_DIR}/{csv_file}"

    df = pd.read_csv(csv_path)
    df = df.dropna(subset=['question', 'answer'])

    df['Cleaned_Question'] = df['question'].apply(clean_text)
    df['Processed_Question'] = df['Cleaned_Question'].apply(spacy_preprocess)

    df['Cleaned_Answer'] = df['answer'].apply(clean_text)
    df['Processed_Answer'] = df['Cleaned_Answer'].apply(spacy_preprocess)

    df = df.drop(['Cleaned_Question', 'Cleaned_Answer'], axis=1)

    processed_csv_path = f"{PROCESSED_DATA_DIR}/qa_processed.csv"
    df.to_csv(processed_csv_path, index=False)

    print(f"Processed CSV file saved to: {processed_csv_path}")
    return df
    
df = json_to_csv("qa_dataset.json")
processed_df = preprocess("qa.csv")

    