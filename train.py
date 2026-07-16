import os
import sys
import ollama
import sqlite3
from vector_db_manager import VectorDBManager

EMBEDDING_MODEL = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf'

def parse_game_data(filepath):
    """
    Parses game_data.txt and yields chunks with category metadata.
    """
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return []

    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    chunks = []
    current_category = "General"
    
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        # Check for header pattern (e.g. ===, Category, ===)
        if line.startswith("===") and i + 2 < len(lines):
            next_line = lines[i+1].strip()
            after_next_line = lines[i+2].strip()
            if after_next_line.startswith("==="):
                if "CRICKET" in next_line.upper():
                    current_category = "Cricket"
                elif "FOOTBALL" in next_line.upper():
                    current_category = "Football"
                elif "BASKETBALL" in next_line.upper():
                    current_category = "Basketball"
                elif "TENNIS" in next_line.upper():
                    current_category = "Tennis"
                elif "BADMINTON" in next_line.upper():
                    current_category = "Badminton"
                else:
                    current_category = next_line.title()
                i += 3 # skip the header lines
                continue
        
        # If not a header and not empty, add it as a chunk
        if line and not line.startswith("==="):
            chunks.append({
                "text": line,
                "game_category": current_category,
                "source_file": os.path.basename(filepath)
            })
        i += 1

    return chunks

def parse_clean_points(filepath):
    """
    Parses cricket_and_football_clean_points.txt and yields chunks with category metadata.
    """
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return []

    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    chunks = []
    current_category = "General"
    
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("===") and i + 2 < len(lines):
            next_line = lines[i+1].strip()
            after_next_line = lines[i+2].strip()
            if after_next_line.startswith("==="):
                if "CRICKET" in next_line.upper():
                    current_category = "Cricket"
                elif "FOOTBALL" in next_line.upper():
                    current_category = "Football"
                else:
                    current_category = next_line.title()
                i += 3 # skip header lines
                continue
                
        if line and not line.startswith("==="):
            chunks.append({
                "text": line,
                "game_category": current_category,
                "source_file": os.path.basename(filepath)
            })
        i += 1

    return chunks

def train_on_data():
    db = VectorDBManager()
    
    # 1. Parse files
    print("Parsing files...")
    chunks = []
    chunks.extend(parse_game_data("game_data.txt"))
    chunks.extend(parse_clean_points("cricket_and_football_clean_points.txt"))
    
    print(f"Total parsed chunks from raw files: {len(chunks)}")
    
    # 2. Get already embedded texts from SQLite to avoid duplicate embedding requests
    conn = sqlite3.connect(db.db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT text FROM chunks")
    existing_texts = set(row[0] for row in cursor.fetchall())
    conn.close()
    
    # 3. Filter chunks that need embedding
    new_chunks = [c for c in chunks if c["text"].strip() not in existing_texts]
    print(f"Already embedded: {len(existing_texts)} chunks.")
    print(f"New chunks to embed: {len(new_chunks)} chunks.")
    
    if not new_chunks:
        print("Database is up to date. No training needed.")
        return
        
    # 4. Generate embeddings in batches and save to DB
    print(f"Starting optimized batch training (generating embeddings) using model '{EMBEDDING_MODEL}'...")
    batch_size = 50
    
    for idx in range(0, len(new_chunks), batch_size):
        batch = new_chunks[idx : idx + batch_size]
        texts = [c["text"] for c in batch]
        
        try:
            # Batch call to Ollama embed API
            resp = ollama.embed(model=EMBEDDING_MODEL, input=texts)
            embeddings = resp['embeddings']
            
            chunks_to_add = []
            for i, chunk in enumerate(batch):
                chunk["embedding"] = embeddings[i]
                chunks_to_add.append(chunk)
                
            added = db.add_chunks(chunks_to_add)
            print(f"Committed {added} new chunks. Progress: {min(idx + batch_size, len(new_chunks))}/{len(new_chunks)}")
        except Exception as e:
            print(f"\nError generating embeddings for batch starting at index {idx}. Error: {e}")
            print("Please ensure Ollama is running and model is loaded.")
            sys.exit(1)
            
    print("\nTraining completed successfully!")
    print(f"Current database stats: {db.get_stats()}")

if __name__ == "__main__":
    train_on_data()
