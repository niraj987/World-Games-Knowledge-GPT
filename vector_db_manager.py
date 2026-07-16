import sqlite3
import numpy as np
import os

class VectorDBManager:
    """
    Manages the local SQLite database for storing text chunks and their embeddings.
    Provides utility methods to save, load, and compute vectorized similarity search.
    """
    def __init__(self, db_path="sports_vector_db.db"):
        self.db_path = db_path
        self.init_db()

    def init_db(self):
        """Initializes the database schema if it doesn't already exist."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT UNIQUE,
                embedding BLOB,
                game_category TEXT,
                source_file TEXT
            )
        """)
        conn.commit()
        conn.close()

    def add_chunks(self, chunks_data):
        """
        Inserts new text chunks and their embeddings into the database.
        
        Args:
            chunks_data (list of dict): List containing elements with keys:
                - 'text' (str)
                - 'embedding' (list of float)
                - 'game_category' (str)
                - 'source_file' (str)
        Returns:
            int: Number of new records successfully added.
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        added_count = 0
        for item in chunks_data:
            text = item["text"].strip()
            if not text:
                continue
            embedding = item["embedding"]
            category = item["game_category"]
            source = item["source_file"]
            
            # Convert embedding to float32 numpy array and serialize to raw bytes
            emb_bytes = np.array(embedding, dtype=np.float32).tobytes()
            
            try:
                cursor.execute(
                    "INSERT INTO chunks (text, embedding, game_category, source_file) VALUES (?, ?, ?, ?)",
                    (text, emb_bytes, category, source)
                )
                added_count += 1
            except sqlite3.IntegrityError:
                # Chunk already exists in DB, skip it
                pass
                
        conn.commit()
        conn.close()
        return added_count

    def load_all_chunks(self, category_filter=None):
        """
        Retrieves all chunks, embeddings, and metadata from the SQLite database.
        
        Args:
            category_filter (str, optional): Filter by game category (e.g., 'Cricket').
            
        Returns:
            tuple: (chunks (list of str), embeddings (numpy.ndarray), metadata (list of dict))
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        if category_filter and category_filter != "All Games":
            cursor.execute(
                "SELECT text, embedding, game_category, source_file FROM chunks WHERE game_category = ?",
                (category_filter,)
            )
        else:
            cursor.execute("SELECT text, embedding, game_category, source_file FROM chunks")
            
        rows = cursor.fetchall()
        conn.close()
        
        if not rows:
            return [], np.empty((0, 0)), []
            
        chunks = []
        embeddings = []
        metadata = []
        
        for text, emb_blob, category, source in rows:
            chunks.append(text)
            # Reconstruct the embedding vector from raw bytes
            embedding = np.frombuffer(emb_blob, dtype=np.float32)
            embeddings.append(embedding)
            metadata.append({"game_category": category, "source_file": source})
            
        return chunks, np.stack(embeddings), metadata

    def get_stats(self):
        """Retrieves count statistics of stored chunks grouped by game category."""
        if not os.path.exists(self.db_path):
            return {"Total": 0}
            
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Verify table exists to prevent crash on empty/uninitialized DB file
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='chunks'")
        if not cursor.fetchone():
            conn.close()
            return {"Total": 0}
            
        cursor.execute("SELECT game_category, COUNT(*) FROM chunks GROUP BY game_category")
        rows = cursor.fetchall()
        
        cursor.execute("SELECT COUNT(*) FROM chunks")
        total = cursor.fetchone()[0]
        conn.close()
        
        stats = {row[0]: row[1] for row in rows}
        stats["Total"] = total
        return stats

    def delete_category(self, category):
        """Deletes all chunks belonging to a specific category."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM chunks WHERE game_category = ?", (category,))
        deleted_count = cursor.rowcount
        conn.commit()
        conn.close()
        return deleted_count
