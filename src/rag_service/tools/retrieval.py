import os
from typing import Any
from pydantic_ai import RunContext
from google import genai
from rag_service.models.schema import RAGDeps

async def retrieve_documents(ctx: RunContext[RAGDeps], query: str, limit: int = 3) -> list[dict[str, Any]]:
    """
    Retrieve relevant document snippets from the ChromaDB vector database using Google Embeddings.

    Args:
        query: The search query to locate relevant context.
        limit: The maximum number of documents to retrieve. Default is 3.
    """
    collection = ctx.deps.vector_collection
    
    # Initialize the GenAI client to generate query embeddings
    api_key = os.getenv("GOOGLE_API_KEY")
    client = genai.Client(api_key=api_key)
    
    # Generate the query embedding using gemini-embedding-2
    try:
        response = client.models.embed_content(
            model="gemini-embedding-2",
            contents=query
        )
        query_embedding = response.embeddings[0].values
    except Exception as e:
        print(f"⚠️ Error generating embedding for query: {e}")
        # Fallback to text query if something goes wrong with custom embedding
        results = collection.query(
            query_texts=[query],
            n_results=limit
        )
        return _format_results(results, limit)
        
    # Query ChromaDB collection using the query embedding
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=limit
    )
    
    return _format_results(results, limit)

def _format_results(results: Any, limit: int) -> list[dict[str, Any]]:
    formatted_results = []
    if results and "documents" in results and results["documents"]:
        documents = results["documents"][0]
        ids = results["ids"][0]
        distances = results.get("distances", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0] or [{} for _ in range(len(documents))]
        
        for i in range(len(documents)):
            dist = distances[i] if i < len(distances) else 0.5
            # For cosine distance, we want to map it to a similarity score [0.0, 1.0].
            # Cosine distance ranges from 0 to 2, so score = 1.0 - (dist / 2.0).
            score = max(0.0, min(1.0, 1.0 - (dist / 2.0)))
            
            doc_idx = i
            if metadatas[i] and "document_index" in metadatas[i]:
                try:
                    doc_idx = int(metadatas[i]["document_index"])
                except (ValueError, TypeError):
                    pass
            else:
                try:
                    doc_idx = int(ids[i].replace("chunk_", "").split("_")[0])
                except ValueError:
                    pass

            formatted_results.append({
                "document_index": doc_idx,
                "text": documents[i],
                "score": score
            })
            
    return formatted_results
