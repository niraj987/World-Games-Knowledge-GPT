import sys
import ollama
import numpy as np
from vector_db_manager import VectorDBManager

EMBEDDING_MODEL = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf'
LANGUAGE_MODEL = 'hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF'

def retrieve(query, db, top_n=3):
    # Retrieve query embedding
    try:
        query_embedding = ollama.embed(model=EMBEDDING_MODEL, input=query)['embeddings'][0]
    except Exception as e:
        print(f"Error calling embedding API: {e}")
        print("Ensure Ollama is running and model is loaded.")
        sys.exit(1)
        
    chunks, embeddings, metadata = db.load_all_chunks()
    if not chunks:
        print("The vector database is empty! Please run: python train.py")
        sys.exit(1)
        
    # Convert query embedding and database embeddings to numpy arrays
    query_vector = np.array(query_embedding, dtype=np.float32)
    
    # Compute vectorized Cosine Similarity: dot(embeddings, query_vector) / (norm(embeddings) * norm(query_vector))
    dot_products = np.dot(embeddings, query_vector)
    db_norms = np.linalg.norm(embeddings, axis=1)
    query_norm = np.linalg.norm(query_vector)
    
    # Avoid division by zero
    norms = db_norms * query_norm
    norms[norms == 0] = 1e-9
    
    similarities = dot_products / norms
    
    # Get top_n indices
    top_indices = np.argsort(similarities)[::-1][:top_n]
    
    # Return (chunk, similarity, metadata) tuples
    results = []
    for idx in top_indices:
        results.append((chunks[idx], float(similarities[idx]), metadata[idx]))
    return results

def main():
    db = VectorDBManager()
    
    input_query = input('Ask me a question about sports/games: ')
    if not input_query.strip():
        print("Query cannot be empty.")
        return
        
    print('\nSearching database for context...')
    retrieved_knowledge = retrieve(input_query, db)
    
    print('\nRetrieved context chunks:')
    for chunk, similarity, meta in retrieved_knowledge:
        print(f" - (similarity: {similarity:.2f}) [{meta['game_category']} from {meta['source_file']}] {chunk}")
        
    # Construct the instruction prompt
    instruction_prompt = f'''You are a helpful chatbot.
Use only the following pieces of context to answer the question. Don't make up any new information:
{'\n'.join([f' - {chunk}' for chunk, similarity, meta in retrieved_knowledge])}
'''

    print('\nGenerating answer...')
    try:
        stream = ollama.chat(
            model=LANGUAGE_MODEL,
            messages=[
                {'role': 'system', 'content': instruction_prompt},
                {'role': 'user', 'content': input_query},
            ],
            stream=True,
        )
        
        print('\nChatbot response:')
        for chunk in stream:
            print(chunk['message']['content'], end='', flush=True)
        print()
    except Exception as e:
        print(f"\nError generating chat response: {e}")

if __name__ == "__main__":
    main()