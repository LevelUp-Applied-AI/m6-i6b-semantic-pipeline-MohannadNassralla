"""
Module 6 Week B — Integration: NER + Embeddings Semantic Pipeline

This script implements an end-to-end NLP pipeline combining Named Entity Recognition (NER)
using spaCy and Semantic Search using DistilBERT embeddings.
"""

import numpy as np
import pandas as pd
import spacy
import torch
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModel

def load_and_preprocess(filepath):
    """
    Load the climate articles dataset and prepare texts for processing.
    
    Returns:
        pd.DataFrame: Cleaned DataFrame containing a 'text' column.
    """
    try:
        df = pd.read_csv(filepath)
        # Drop rows where text is missing
        df = df.dropna(subset=['text'])
        
        # Filter for English language if column exists
        if 'language' in df.columns:
            df = df[df['language'] == 'en']
            
        # Remove leading/trailing whitespace
        df['text'] = df['text'].str.strip()
        return df
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return None


def run_ner(texts):
    """
    Run named entity recognition on a list of texts using spaCy.
    
    Returns:
        pd.DataFrame: DataFrame with 'text_index', 'entity_text', and 'entity_label'.
    """
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        raise OSError("spaCy model 'en_core_web_sm' not found. Run: python -m spacy download en_core_web_sm")

    entity_data = []
    # Use nlp.pipe for faster batch processing
    for idx, doc in enumerate(nlp.pipe(texts)):
        for ent in doc.ents:
            entity_data.append({
                "text_index": idx,
                "entity_text": ent.text,
                "entity_label": ent.label_
            })
            
    return pd.DataFrame(entity_data)


def compute_embeddings(texts, tokenizer, model):
    """
    Compute DistilBERT embeddings for a list of texts using weighted mean pooling.
    This method accounts for the attention mask to ensure padding tokens don't 
    distort the semantic vector.
    """
    all_embeddings = []
    
    for text in texts:
        # Tokenize with standard parameters
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
        
        with torch.no_grad():
            outputs = model(**inputs)
            
        # Get the last hidden state [batch_size, seq_len, hidden_dim]
        last_hidden_state = outputs.last_hidden_state 
        attention_mask = inputs['attention_mask']
        
        # Expand mask to match embedding dimensions [batch_size, seq_len, 768]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        
        # Calculate weighted mean (summing only non-padding tokens)
        sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        
        mean_pooled = (sum_embeddings / sum_mask).cpu().numpy().flatten()
        all_embeddings.append(mean_pooled)
        
    return np.array(all_embeddings)


def semantic_search(query_embedding, corpus_embeddings, corpus_texts, top_k=5):
    """
    Find the top-k most similar texts to the query using cosine similarity.
    """
    # Ensure query embedding is 2D for sklearn's cosine_similarity
    if len(query_embedding.shape) == 1:
        query_embedding = query_embedding.reshape(1, -1)
        
    scores = cosine_similarity(query_embedding, corpus_embeddings)[0]
    
    # Get indices of the highest scores
    top_indices = np.argsort(scores)[::-1][:top_k]
    
    return [(corpus_texts[i], scores[i]) for i in top_indices]


def enrich_with_entities(search_results, entity_df, corpus_texts):
    """
    Link search results back to their extracted entities using the text_index.
    """
    enriched_results = []
    
    for text, score in search_results:
        try:
            # Match the result text back to its original index in the corpus
            t_idx = corpus_texts.index(text)
        except ValueError:
            continue
            
        # Filter entities that belong to this specific text index
        matching_entities = entity_df[entity_df['text_index'] == t_idx]
        entities_list = [
            {"text": row['entity_text'], "label": row['entity_label']} 
            for _, row in matching_entities.iterrows()
        ]
        
        enriched_results.append({
            "text": text,
            "similarity": float(score),
            "entities": entities_list
        })
        
    return enriched_results


def demonstrate_pipeline(corpus_df, entity_df, embeddings, queries, tokenizer, model):
    """
    Executes the full pipeline for a set of input queries.
    """
    corpus_texts = corpus_df["text"].tolist()
    pipeline_output = {}
    
    for query in queries:
        # 1. Compute embedding for the query
        query_emb = compute_embeddings([query], tokenizer, model)[0]
        
        # 2. Find most similar articles
        search_results = semantic_search(query_emb, embeddings, corpus_texts)
        
        # 3. Attach relevant entities to the search results
        enriched = enrich_with_entities(search_results, entity_df, corpus_texts)
        
        pipeline_output[query] = enriched
        
    return pipeline_output


if __name__ == "__main__":
    # Configuration paths
    DATA_PATH = "data/climate_articles.csv"
    QUERIES_PATH = "data/example_queries.txt"

    # Step 1: Data Loading
    df = load_and_preprocess(DATA_PATH)
    if df is not None:
        texts = df["text"].tolist()
        print(f"--- Loaded {len(texts)} articles ---")

        # Step 2: Named Entity Recognition
        print("Running NER...")
        entities = run_ner(texts)
        print(f"Extracted {len(entities)} entities total.")

        # Step 3: Model Setup and Embedding Computation
        print("Initializing Transformer Model (DistilBERT)...")
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        model = AutoModel.from_pretrained("distilbert-base-uncased")
        model.eval()
        
        print("Computing embeddings (this may take a moment)...")
        embs = compute_embeddings(texts, tokenizer, model)
        print(f"Embedding matrix generated with shape: {embs.shape}")

        # Step 4: Loading Queries
        try:
            with open(QUERIES_PATH) as f:
                queries = [line.strip() for line in f if line.strip()]
        except FileNotFoundError:
            queries = ["Impact of carbon emissions on global warming"]

        # Step 5: Run Full Pipeline
        print("\nStarting Pipeline Demonstration...")
        results = demonstrate_pipeline(df, entities, embs, queries, tokenizer, model)
        
        # Output Formatting
        for q, enriched in results.items():
            print(f"\n{'='*60}")
            print(f"QUERY: {q}")
            print(f"{'='*60}")
            for i, r in enumerate(enriched[:3], 1):
                print(f"\nResult {i} (Similarity: {r['similarity']:.4f})")
                print(f"Text Preview: {r['text'][:150]}...")
                # Format entity list for display
                ents_summary = [f"{e['text']} ({e['label']})" for e in r['entities'][:5]]
                print(f"Top Entities: {', '.join(ents_summary) if ents_summary else 'None'}")