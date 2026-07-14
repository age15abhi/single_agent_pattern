from pydantic_ai import Agent
from dotenv import load_dotenv
from rag_service.models.schema import RAGDeps, QAResponse
from rag_service.tools.retrieval import retrieve_documents

load_dotenv()

qa_agent = Agent(
    'google:gemini-flash-lite-latest',
    deps_type=RAGDeps,
    output_type=QAResponse,
    system_prompt=(
        "You are an intelligent RAG (Retrieval-Augmented Generation) assistant.\n"
        "Your task is to answer the user's question using only information from the retrieved documents.\n\n"
        "Please follow these instructions strictly:\n"
        "1. First, search for relevant documents by calling the 'retrieve_documents' tool with the user's query.\n"
        "2. Formulate your answer based strictly on the content of the retrieved documents.\n"
        "3. For every piece of information you include in your answer, you must provide a SourceReference in the 'sources' list. "
        "Each SourceReference must include:\n"
        "   - 'document_index': the index number of the document matching the source.\n"
        "   - 'relevant_text': the specific text snippet/sentence you used from the document.\n"
        "   - 'relevance_score': the relevance score returned by the retrieval tool.\n"
        "4. Calculate a 'confidence' rating (between 0.0 and 1.0) based on how complete and accurate the retrieved context is for answering the question.\n"
        "5. If the retrieved documents do not contain relevant information, state that clearly in your answer, leave the sources list empty, and set the confidence to 0.0.\n"
        "6. Do not make up facts or extrapolate beyond the provided text. Any facts not present in the retrieved context are considered unsupported."
    )
)

# Register the retrieval tool on the agent
qa_agent.tool(retrieve_documents)
