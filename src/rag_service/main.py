import os
import sys
import asyncio
from dotenv import load_dotenv

# Load environment variables immediately before importing anything that initializes models
load_dotenv()

import chromadb
from google import genai
from rag_service.agents.qa_agent import qa_agent
from rag_service.models.schema import RAGDeps

# High-quality longer documents to demonstrate chunking
SAMPLE_DOCUMENTS = [
    {
        "index": 0,
        "title": "ChromaDB Features and Architecture",
        "text": "ChromaDB is a developer-friendly, open-source vector database designed to make it easy to build AI applications with embeddings. By default, it supports standard similarity metrics like cosine similarity, L2 distance, and inner product. It allows developers to store embeddings, document text, and metadata side-by-side. ChromaDB is lightweight and can run in-memory (ephemeral), in persistent local storage, or in a client-server setup. Developers use ChromaDB to implement semantic search, recommendation engines, and context retrieval in RAG systems."
    },
    {
        "index": 1,
        "title": "Retrieval-Augmented Generation (RAG) Explained",
        "text": "Retrieval-Augmented Generation (RAG) is a powerful design pattern that enhances Large Language Models (LLMs) by retrieving relevant facts from an external knowledge base before generating responses. In a standard RAG pipeline, the user's query is embedded, and a vector search is performed against a vector database. The retrieved context documents are then combined with the original query in a prompt context. This approach minimizes model hallucinations, ensures answers are grounded in factual sources, and allows the model to reference real-time information without needing retraining."
    },
    {
        "index": 2,
        "title": "PydanticAI Framework and Capabilities",
        "text": "PydanticAI is an advanced agentic framework built by the creators of Pydantic for developing production-grade AI applications. It leverages Pydantic models for native type checking, runtime validations, and output structure formatting. The framework simplifies agent construction, enabling developers to declare tools with clean docstring interfaces and inject dependencies seamlessly via RunContext. It is fully asynchronous and supports multiple LLM backends, offering a clean, type-safe path from prototyping to production deployments."
    },
    {
        "index": 3,
        "title": "Google Gemini Models and API Capabilities",
        "text": "Google's Gemini 1.5 Flash is a cutting-edge multimodal model optimized for speed, cost-effectiveness, and high-frequency calls. It features a massive context window of up to 1 million tokens, allowing it to process entire codebases, audio files, or hours of video. In addition to Gemini models, Google provides dedicated embedding models like gemini-embedding-2, which are designed to compute high-quality vector representations of text. These models are accessible via the Google GenAI SDK and offer free tier options for developer experimentation."
    }
]

def chunk_text(text: str, chunk_size: int = 250, overlap: int = 50) -> list[str]:
    """Splits text into chunks of maximum size, trying to split on word/punctuation boundaries."""
    chunks = []
    if not text:
        return chunks
    
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            boundary = -1
            # Search backward for a word/sentence boundary
            for i in range(end, max(start, end - 30), -1):
                if text[i] in (' ', '\n', '.', ',', ';', '!', '?'):
                    boundary = i
                    break
            if boundary != -1:
                end = boundary + 1
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
            
        start = end - overlap
        if start >= len(text) or end >= len(text):
            break
            
    return chunks

async def main():
    api_key = os.getenv("GOOGLE_API_KEY")
    client = genai.Client(api_key=api_key)
    
    db_path = os.path.join(os.getcwd(), "chromadb_data")
    print(f"📦 Initializing ChromaDB persistent client at: {db_path}")
    
    chroma_client = chromadb.PersistentClient(path=db_path)
    collection_name = "rag_google_embeddings"
    
    # We will use cosine similarity for the collection
    collection = chroma_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )
    
    if collection.count() == 0:
        print("\n✂️ Chunking documents and generating Google Embeddings...")
        
        chunk_texts = []
        chunk_embeddings = []
        chunk_metadatas = []
        chunk_ids = []
        
        for doc in SAMPLE_DOCUMENTS:
            doc_index = doc["index"]
            doc_title = doc["title"]
            doc_text = doc["text"]
            
            chunks = chunk_text(doc_text, chunk_size=250, overlap=50)
            print(f"\nDocument {doc_index} ('{doc_title}') split into {len(chunks)} chunks:")
            
            for chunk_idx, chunk in enumerate(chunks):
                # Generate Google embedding using gemini-embedding-2
                response = client.models.embed_content(
                    model="gemini-embedding-2",
                    contents=chunk
                )
                embedding = response.embeddings[0].values
                
                chunk_id = f"chunk_{doc_index}_{chunk_idx}"
                chunk_metadata = {
                    "document_index": doc_index,
                    "chunk_index": chunk_idx,
                    "title": doc_title
                }
                
                chunk_texts.append(chunk)
                chunk_embeddings.append(embedding)
                chunk_metadatas.append(chunk_metadata)
                chunk_ids.append(chunk_id)
                
                # Show document embedding visualization
                embedding_preview = [round(v, 4) for v in embedding[:5]]
                print(f"  - Chunk {chunk_idx} (len: {len(chunk)} chars): '{chunk[:50]}...'")
                print(f"    Embedding preview (first 5 of {len(embedding)} dimensions): {embedding_preview}")
                
        # Insert all into ChromaDB
        print("\n📥 Adding chunks and custom embeddings to ChromaDB...")
        collection.add(
            documents=chunk_texts,
            embeddings=chunk_embeddings,
            metadatas=chunk_metadatas,
            ids=chunk_ids
        )
        print(f"✅ Loaded {collection.count()} chunks into collection '{collection_name}' successfully.")
    else:
        print(f"✅ Collection '{collection_name}' already contains {collection.count()} chunks.")
        
        # Display sample chunk and its embedding to let the user "see the document embedding"
        sample_res = collection.get(limit=1, include=["documents", "embeddings", "metadatas"])
        if sample_res and sample_res.get("embeddings") is not None and len(sample_res["embeddings"]) > 0:
            doc_text = sample_res["documents"][0]
            emb = sample_res["embeddings"][0]
            metadata = sample_res["metadatas"][0]
            print("\n👁️ Loaded existing collection. Here is a sample chunk embedding:")
            print(f"Document Index: {metadata.get('document_index')}, Chunk Index: {metadata.get('chunk_index')}")
            print(f"Text: '{doc_text[:80]}...'")
            print(f"Embedding preview (first 5 of {len(emb)} dimensions): {[round(v, 4) for v in emb[:5]]}")
            
    # Setup dependencies
    deps = RAGDeps(vector_collection=collection)
    
    # Get user query from command line arguments, or use a default one
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = "How does RAG help language models, and what embedding model is used?"
        
    print(f"\n🔍 Query: '{query}'")
    print("🤖 Invoking RAG QA Agent...")
    
    # Run the agent
    response = await qa_agent.run(query, deps=deps)
    
    print("\n✨ Agent Response:")
    print(f"Answer: {response.output.answer}")
    print(f"Confidence: {response.output.confidence:.2f}")
    print("Sources Used:")
    if response.output.sources:
        for source in response.output.sources:
            print(f" - [Doc {source.document_index}] (Relevance Score: {source.relevance_score:.2f}): {source.relevant_text}")
    else:
        print(" - No direct sources matched or utilized.")

if __name__ == "__main__":
    asyncio.run(main())
