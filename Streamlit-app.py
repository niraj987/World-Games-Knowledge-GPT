import streamlit as st
import ollama
import numpy as np
import os
import sqlite3
import pandas as pd
from vector_db_manager import VectorDBManager
from train import parse_game_data, parse_clean_points

# Set page configuration with a custom title and layout
st.set_page_config(
    page_title="World Games Knowledge GPT",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Constants
EMBEDDING_MODEL = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf'
DEFAULT_LANGUAGE_MODEL = 'hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF'

# --- Custom Premium CSS Injection ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Outfit:wght@400;600;700;800&display=swap');

/* Global Font Setup */
html, body, [class*="css"], .stApp, .main {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

h1, h2, h3, h4, h5, h6 {
    font-family: 'Outfit', sans-serif;
    font-weight: 800;
}

/* Background gradient styling for body */
.stApp {
    background: linear-gradient(180deg, #0B0F19 0%, #0F172A 100%) !important;
}

/* Title Container Styling */
.title-container {
    text-align: center;
    padding: 2.5rem 1.5rem;
    margin-bottom: 2rem;
    background: rgba(21, 29, 48, 0.4);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-radius: 24px;
    border: 1px solid rgba(255, 255, 255, 0.05);
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
}

.gradient-title {
    background: linear-gradient(135deg, #A78BFA 0%, #8B5CF6 50%, #6366F1 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 3.2rem !important;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.5px;
}

.subtitle {
    font-size: 1.25rem;
    color: #9CA3AF;
    margin-top: 0.75rem;
    font-weight: 400;
}

/* Customize native Streamlit bordered container card styling */
div[data-testid="stVerticalBlockBorder"] {
    background-color: rgba(21, 29, 48, 0.3) !important;
    backdrop-filter: blur(12px) !important;
    -webkit-backdrop-filter: blur(12px) !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    border-radius: 16px !important;
    padding: 1.5rem !important;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25) !important;
    transition: border-color 0.3s ease, box-shadow 0.3s ease !important;
}
div[data-testid="stVerticalBlockBorder"]:hover {
    border-color: rgba(139, 92, 246, 0.3) !important;
    box-shadow: 0 10px 35px rgba(139, 92, 246, 0.05) !important;
}

/* Sidebar Custom Styling */
[data-testid="stSidebar"] {
    background-color: #080C14 !important;
    border-right: 1px solid rgba(255, 255, 255, 0.05) !important;
}

/* Stats Card grid layout styling */
.stats-card {
    background: rgba(30, 41, 59, 0.4) !important;
    border: 1px solid rgba(255, 255, 255, 0.05) !important;
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
    transition: transform 0.2s ease, border-color 0.2s ease;
}
.stats-card:hover {
    transform: translateY(-2px);
    border-color: rgba(139, 92, 246, 0.2) !important;
}
.stats-value {
    font-size: 1.8rem;
    font-weight: 800;
    color: #8B5CF6 !important;
    margin-top: 0.25rem;
}

/* Tab customizations */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background-color: transparent;
}
.stTabs [data-baseweb="tab"] {
    height: 48px;
    white-space: pre-wrap;
    background-color: rgba(21, 29, 48, 0.3);
    border-radius: 8px 8px 0px 0px;
    color: #9CA3AF !important;
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-bottom: none;
    font-weight: 600;
    padding: 0px 20px;
}
.stTabs [aria-selected="true"] {
    background-color: rgba(139, 92, 246, 0.15) !important;
    border-top: 3px solid #8B5CF6 !important;
    color: #FFFFFF !important;
}

/* Button overrides */
div.stButton > button {
    background: linear-gradient(135deg, #8B5CF6 0%, #6366F1 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 1.8rem !important;
    font-weight: 600 !important;
    font-size: 0.95rem;
    box-shadow: 0 4px 15px rgba(139, 92, 246, 0.2) !important;
    transition: all 0.3s ease !important;
}
div.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(139, 92, 246, 0.4) !important;
    filter: brightness(1.1) !important;
}
div.stButton > button:active {
    transform: translateY(0) !important;
}
</style>
""", unsafe_allow_html=True)

# Initialize Database Manager
db = VectorDBManager()

# Retrieve Ollama Models List
@st.cache_resource(ttl=60)
def get_available_models():
    try:
        models_resp = ollama.list()
        model_names = [m['name'] for m in models_resp.get('models', [])]
        if not model_names:
            model_names = [DEFAULT_LANGUAGE_MODEL]
        return model_names
    except Exception:
        # Fallback if Ollama service is not responding
        return [DEFAULT_LANGUAGE_MODEL]

available_models = get_available_models()

# --- 1. Sidebar Panel ---
with st.sidebar:
    st.image("https://img.icons8.com/nolan/96/artificial-intelligence.png", width=70)
    st.title("GPT Settings")
    st.markdown("Configure language models and semantic retrieval parameters.")
    st.markdown("---")
    
    # Model Selection
    selected_model = st.selectbox(
        "🧠 Language Model (Ollama)",
        options=available_models,
        index=0 if DEFAULT_LANGUAGE_MODEL in available_models else 0,
        help="Select the LLM model to run queries. Ensure it is pulled in your Ollama installation."
    )
    
    # Database Stats
    st.markdown("### 📊 Database Statistics")
    stats = db.get_stats()
    
    if stats.get("Total", 0) == 0:
        st.warning("⚠️ Database is empty! Run one-time training under the database dashboard.")
    else:
        st.success(f"✓ Active ({stats.get('Total')} facts cached)")
        
        # Display small stat grids
        cols = st.columns(2)
        categories = [cat for cat in stats.keys() if cat != "Total"]
        for idx, cat in enumerate(categories):
            col_target = cols[idx % 2]
            col_target.markdown(
                f"<div class='stats-card'><div style='font-size:0.8rem;color:#AAA;'>{cat}</div><div class='stats-value'>{stats[cat]}</div></div>", 
                unsafe_allow_html=True
            )
            
    st.markdown("---")
    
    # Retrieval Hyperparameters
    st.markdown("### ⚙️ Retrieval Parameters")
    top_n = st.slider("Top N contexts to retrieve", min_value=1, max_value=10, value=3, help="Number of semantic facts sent as prompt context.")
    min_similarity = st.slider("Cosine Similarity Threshold", min_value=0.0, max_value=1.0, value=0.15, step=0.05, help="Ignore retrieved facts scoring below this value.")
    
    # Game Category Filter
    all_categories = ["All Games"] + [cat for cat in stats.keys() if cat != "Total"]
    category_filter = st.selectbox(
        "🎯 Filter search by Game",
        options=all_categories,
        index=0,
        help="Narrow down search context specifically to a single game."
    )

    st.markdown("---")
    # Quick Game Search / Info lookup
    st.markdown("### 🔍 Quick Game Fact Lookup")
    search_query = st.text_input("Type game name to view facts:", placeholder="e.g. Chess, Golf, Hockey")
    
    if search_query:
        matching_cats = [c for c in stats.keys() if c != "Total" and search_query.lower() in c.lower()]
        if matching_cats:
            for cat in matching_cats:
                st.markdown(f"**{cat} Facts ({stats[cat]}):**")
                cat_chunks, _, _ = db.load_all_chunks(cat)
                for chunk in cat_chunks[:3]:
                    st.markdown(f"- *{chunk}*")
                if len(cat_chunks) > 3:
                    st.markdown(f"<div style='font-size:0.8rem;color:#777;margin-left:10px;'>And {len(cat_chunks) - 3} more facts in database.</div>", unsafe_allow_html=True)
        else:
            st.info("No matching game found in database.")

# --- 2. Title Section ---
st.markdown("""
<div class="title-container">
    <h1 class="gradient-title">World Games Knowledge GPT</h1>
    <div class="subtitle">A premium RAG-augmented AI model pre-trained on rules, strategies, and facts for global games</div>
</div>
""", unsafe_allow_html=True)

# Main Application Tabs
tab_chat, tab_database = st.tabs(["💬 Chat Assistant", "⚙️ Knowledge & Training Dashboard"])

# --- 3. TAB 1: Chat Assistant ---
with tab_chat:
    # Check if database has elements
    if stats.get("Total", 0) == 0:
        st.info("👋 Hello! The system requires a quick one-time index training of the document facts before it can answer questions. Please navigate to the **Knowledge & Training Dashboard** tab and click **Run One-Time Training** to build your local database.")
    else:
        # Initialize conversation session state
        if "messages" not in st.session_state:
            st.session_state.messages = []
            
        # Display conversation history using native chat_message components
        for msg in st.session_state.messages:
            role = msg["role"]
            avatar = "👤" if role == "user" else "🏆"
            with st.chat_message(role, avatar=avatar):
                st.markdown(msg["content"])
                
                # Show contexts used if available
                if msg.get("contexts"):
                    with st.expander("🔍 Click to view retrieved sources used for this response", expanded=False):
                        for idx, (txt, sim, meta) in enumerate(msg["contexts"]):
                            st.markdown(f"**Source {idx+1}:** [{meta['game_category']} from `{meta['source_file']}`] (Score: `{sim:.2f}`)\n\n*{txt}*")
                            st.markdown("---")
        
        # User input query
        query_input = st.chat_input("Ask a question about any game (e.g., How does the LBW rule work in cricket?)")
        
        if query_input:
            # Display user message instantly
            with st.chat_message("user", avatar="👤"):
                st.markdown(query_input)
            
            # 1. Semantic Retrieval using SQLite & Vectorized NumPy Cosine Similarity
            with st.spinner("Searching cached game database..."):
                # Call database load with category filter
                chunks, embeddings, metadata = db.load_all_chunks(category_filter)
                
                retrieved_knowledge = []
                if chunks:
                    # Request query embedding from Ollama
                    try:
                        resp = ollama.embed(model=EMBEDDING_MODEL, input=query_input)
                        query_vector = np.array(resp['embeddings'][0], dtype=np.float32)
                        
                        # NumPy Cosine Similarity
                        dot_products = np.dot(embeddings, query_vector)
                        db_norms = np.linalg.norm(embeddings, axis=1)
                        query_norm = np.linalg.norm(query_vector)
                        
                        norms = db_norms * query_norm
                        norms[norms == 0] = 1e-9 # avoid division by zero
                        
                        similarities = dot_products / norms
                        
                        # Filter by similarity threshold & package results
                        for idx, sim in enumerate(similarities):
                            if sim >= min_similarity:
                                retrieved_knowledge.append((chunks[idx], float(sim), metadata[idx]))
                                
                        # Sort descending
                        retrieved_knowledge.sort(key=lambda x: x[1], reverse=True)
                        retrieved_knowledge = retrieved_knowledge[:top_n]
                    except Exception as e:
                        st.error(f"Error querying embedding model: {e}. Is Ollama running?")
            
            # 2. LLM Generation
            with st.chat_message("assistant", avatar="🏆"):
                # Render context if found
                if retrieved_knowledge:
                    with st.expander("🔍 Click to view retrieved sources used for this response", expanded=True):
                        for idx, (txt, sim, meta) in enumerate(retrieved_knowledge):
                            st.markdown(f"**Source {idx+1}:** [{meta['game_category']} from `{meta['source_file']}`] (Score: `{sim:.2f}`)\n\n*{txt}*")
                            st.markdown("---")
                else:
                    st.info("ℹ️ No specific context matches found in database. Answering using model's general knowledge.")
                
                response_placeholder = st.empty()
                full_response = ""
                
                # Construct instructions with context
                if retrieved_knowledge:
                    context_str = "\n".join([f" - {chunk}" for chunk, sim, meta in retrieved_knowledge])
                    system_instruction = f"""You are a highly capable sports chatbot called Sports GPT.
Use ONLY the following pieces of context to answer the user's question. Be informative, complete, and do not make up any facts or extrapolate beyond the context:
{context_str}
"""
                else:
                    system_instruction = "You are a highly capable sports chatbot called Sports GPT. Answer the user's question based on your general knowledge of game rules and history."
                    
                try:
                    # Call Ollama chat streaming
                    stream = ollama.chat(
                        model=selected_model,
                        messages=[
                            {'role': 'system', 'content': system_instruction},
                            # Provide limited chat history for multi-turn coherence
                            *[
                                {'role': 'user' if m['role'] == 'user' else 'assistant', 'content': m['content']}
                                for m in st.session_state.messages[-4:]
                            ],
                            {'role': 'user', 'content': query_input}
                        ],
                        stream=True,
                    )
                    
                    # Stream tokens
                    for chunk in stream:
                        token = chunk['message']['content']
                        full_response += token
                        response_placeholder.markdown(full_response + "▌")
                        
                    # Final response write without cursor
                    response_placeholder.markdown(full_response)
                    
                    # Append user & assistant messages to session state
                    st.session_state.messages.append({
                        "role": "user",
                        "content": query_input,
                        "contexts": None
                    })
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": full_response,
                        "contexts": retrieved_knowledge
                    })
                    
                    # Trigger rerun to sync states cleanly
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"Error calling model '{selected_model}': {e}. Please ensure it is running in Ollama.")

# --- 4. TAB 2: Knowledge & Training Dashboard ---
with tab_database:
    st.subheader("🛠️ Database Ingestion & Training Center")
    st.markdown("Train the GPT model by processing, embedding, and caching files. SQLite will store facts to ensure sub-millisecond loads and queries.")
    
    col_dash_left, col_dash_right = st.columns([1, 1])
    
    with col_dash_left:
        with st.container(border=True):
            st.markdown("### 📥 Train Primary Dataset")
            st.write("This embeds all lines in `game_data.txt` and `cricket_and_football_clean_points.txt` using the Ollama embedding model. The results are cached permanently in the local SQLite file.")
            
            if st.button("Run One-Time Training"):
                with st.spinner("Processing documents..."):
                    # Clean up existing database or update it
                    try:
                        # Check if files exist
                        if not os.path.exists("game_data.txt") and not os.path.exists("cricket_and_football_clean_points.txt"):
                            st.error("❌ Raw files (game_data.txt, cricket_and_football_clean_points.txt) are missing from the folder.")
                        else:
                            chunks = []
                            if os.path.exists("game_data.txt"):
                                chunks.extend(parse_game_data("game_data.txt"))
                            if os.path.exists("cricket_and_football_clean_points.txt"):
                                chunks.extend(parse_clean_points("cricket_and_football_clean_points.txt"))
                                
                            # Query already embedded texts
                            conn = sqlite3.connect(db.db_path)
                            cursor = conn.cursor()
                            cursor.execute("SELECT text FROM chunks")
                            existing_texts = set(row[0] for row in cursor.fetchall())
                            conn.close()
                            
                            new_chunks = [c for c in chunks if c["text"].strip() not in existing_texts]
                            
                            if not new_chunks:
                                st.info("ℹ️ Database is already fully trained with primary datasets!")
                            else:
                                st.write(f"Embedding {len(new_chunks)} new chunks...")
                                p_bar = st.progress(0)
                                status_msg = st.empty()
                                
                                chunks_to_add = []
                                batch_size = 50
                                
                                for idx in range(0, len(new_chunks), batch_size):
                                    batch = new_chunks[idx : idx + batch_size]
                                    status_msg.text(f"Processing chunks {idx+1} to {min(idx+batch_size, len(new_chunks))} of {len(new_chunks)}...")
                                    resp = ollama.embed(model=EMBEDDING_MODEL, input=[c["text"] for c in batch])
                                    embeddings = resp['embeddings']
                                    chunks_to_add = []
                                    for i, chunk in enumerate(batch):
                                        chunk["embedding"] = embeddings[i]
                                        chunks_to_add.append(chunk)
                                    db.add_chunks(chunks_to_add)
                                    p_bar.progress(min(idx + batch_size, len(new_chunks)) / len(new_chunks))
                                    
                                st.success(f"🎉 Successfully completed training! Embedded and saved {len(new_chunks)} facts.")
                                st.rerun()
                    except Exception as ex:
                        st.error(f"Error during training execution: {ex}")
        
        st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
        
        with st.container(border=True):
            st.markdown("### 🧹 Clean Database")
            st.write("Wipe existing vector database tables or delete specific sports categories.")
            
            cat_to_del = st.selectbox("Category to delete:", options=["Choose Category"] + [c for c in stats.keys() if c != "Total"])
            if st.button("Delete Selected Category"):
                if cat_to_del and cat_to_del != "Choose Category":
                    deleted_rows = db.delete_category(cat_to_del)
                    st.success(f"Deleted {deleted_rows} facts under '{cat_to_del}'.")
                    st.rerun()
                else:
                    st.warning("Please choose a category to delete.")
                    
            if st.button("Reset / Clear Entire Database", type="secondary"):
                if os.path.exists(db.db_path):
                    os.remove(db.db_path)
                    db.init_db()
                    st.success("Wiped entire database. Please run training again.")
                    st.rerun()
        
    with col_dash_right:
        with st.container(border=True):
            st.markdown("### 📤 Train and Ingest Custom Game Facts")
            st.write("Expand the model's intelligence! Upload a text file (`.txt`) containing single-sentence facts or paragraphs about *any game* (e.g., Rugby, Golf, Esports) to train the model on them.")
            
            new_category = st.text_input("Game / Category Name:", placeholder="e.g., Rugby, Golf, Volleyball")
            uploaded_file = st.file_uploader("Upload fact sheets (text file only)", type=["txt"])
            
            if st.button("Train & Ingest Uploaded Data"):
                if not new_category.strip():
                    st.error("Please enter a category name for the uploaded document.")
                elif not uploaded_file:
                    st.error("Please upload a text file.")
                else:
                    with st.spinner("Parsing and embedding file lines..."):
                        try:
                            text_content = uploaded_file.read().decode("utf-8")
                            lines = text_content.split("\n")
                            
                            chunks = []
                            for line in lines:
                                line_clean = line.strip()
                                # Skip headers or dividers in uploaded text
                                if line_clean and not line_clean.startswith("==="):
                                    chunks.append(line_clean)
                                    
                            if not chunks:
                                st.warning("No readable lines found in the file.")
                            else:
                                # Filter already existing
                                conn = sqlite3.connect(db.db_path)
                                cursor = conn.cursor()
                                cursor.execute("SELECT text FROM chunks")
                                existing_texts = set(row[0] for row in cursor.fetchall())
                                conn.close()
                                
                                new_chunks = [c for c in chunks if c not in existing_texts]
                                
                                if not new_chunks:
                                    st.success("All facts in this document are already cached.")
                                else:
                                    st.write(f"Generating embeddings for {len(new_chunks)} custom facts...")
                                    file_pbar = st.progress(0)
                                    file_status = st.empty()
                                    
                                    batch_size = 50
                                    all_chunks_to_add = []
                                    for idx in range(0, len(new_chunks), batch_size):
                                        batch = new_chunks[idx : idx + batch_size]
                                        file_status.text(f"Embedding {idx+1} to {min(idx+batch_size, len(new_chunks))} of {len(new_chunks)}...")
                                        resp = ollama.embed(model=EMBEDDING_MODEL, input=batch)
                                        embeddings = resp['embeddings']
                                        for i, text in enumerate(batch):
                                            all_chunks_to_add.append({
                                                "text": text,
                                                "embedding": embeddings[i],
                                                "game_category": new_category.strip().title(),
                                                "source_file": uploaded_file.name
                                            })
                                        file_pbar.progress(min(idx + batch_size, len(new_chunks)) / len(new_chunks))
                                        
                                    added_custom = db.add_chunks(all_chunks_to_add)
                                    st.success(f"Ingested {added_custom} new facts for category '{new_category.strip().title()}'!")
                                    st.rerun()
                        except Exception as exc:
                            st.error(f"Inference error processing uploaded file: {exc}")
                            
        st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
        
        with st.container(border=True):
            st.markdown("### 📈 Database Distribution Chart")
            
            # Load count into a pandas dataframe for visual plot
            if stats.get("Total", 0) > 0:
                df_data = [{"Category": k, "Facts Count": v} for k, v in stats.items() if k != "Total"]
                df = pd.DataFrame(df_data)
                st.bar_chart(data=df, x="Category", y="Facts Count", use_container_width=True)
            else:
                st.info("Incorporate data to view the facts distribution graph.")