"""
CarbonWiseAI - Standalone RAG Chain Test Script
Optimized for Llama 3.1 8B Instant
"""

import os
import sys
from typing import Dict, Any

from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents.stuff import create_stuff_documents_chain

from dotenv import load_dotenv
load_dotenv()

# Configuration
DB_FAISS_PATH = "vectorstore/db_faiss"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Llama 3.1 8B Instant Configuration
GROQ_MODEL_NAME = "llama-3.1-8b-instant"  # Changed to Llama 3.1

def initialize_components():
    """Initialize all components"""
    print("🔧 Initializing CarbonWiseAI components...")
    
    # Load vector store
    print("  - Loading vector store...")
    embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    if not os.path.exists(DB_FAISS_PATH):
        print(f"❌ Vector store not found at {DB_FAISS_PATH}")
        print("Please run llm_memory.py first to create the vector store.")
        sys.exit(1)
    
    vectorstore = FAISS.load_local(
        DB_FAISS_PATH, 
        embedding_model, 
        allow_dangerous_deserialization=True
    )
    print("  ✅ Vector store loaded")
    
    # Initialize LLM with Llama 3.1 specific settings
    print("  - Initializing Llama 3.1 LLM...")
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
    if not GROQ_API_KEY:
        print("❌ GROQ_API_KEY not found in environment variables")
        print("Please add your GROQ_API_KEY to the .env file")
        sys.exit(1)
    
    # Optimized settings for Llama 3.1
    llm = ChatGroq(
        model=GROQ_MODEL_NAME,  # Using llama-3.1-8b-instant
        temperature=0.3,  # Lower temperature for more consistent responses
        max_tokens=2048,  # Llama 3.1 supports up to 8192 tokens
        api_key=GROQ_API_KEY,
    )
    print("  ✅ Llama 3.1 LLM initialized")
    
    return vectorstore, llm

def create_rag_chain(vectorstore, llm):
    """Create the RAG chain optimized for Llama 3.1"""
    print("  - Creating RAG chain for Llama 3.1...")
    
    # Optimized prompt for Llama 3.1 (uses a slightly different format than Mixtral)
    prompt = ChatPromptTemplate.from_template("""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are CarbonWiseAI, a senior carbon credit and emissions consultant. You are helpful, accurate, and strictly use only the provided context to answer questions.

Your task is to answer the user's query using ONLY the information provided in the context below.

<|eot_id|><|start_header_id|>user<|end_header_id|>

CONTEXT INFORMATION:
{context}

USER QUERY:
{input}

INSTRUCTIONS:
- Use ONLY the information from the context above
- If the answer is not clearly available in the context, say: "The provided context does not contain enough information to answer this question."
- Be accurate, structured, and concise
- If the user provides carbon-related data, analyze it based on the context
- Keep responses professional but accessible

Please provide your answer:<|eot_id|><|start_header_id|>assistant<|end_header_id|>

""")
    
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(
        vectorstore.as_retriever(search_kwargs={'k': 5}), 
        combine_docs_chain
    )
    
    print("  ✅ RAG chain created")
    return rag_chain

def process_query(rag_chain, query: str) -> Dict[str, Any]:
    """Process a single query"""
    try:
        response = rag_chain.invoke({'input': query})
        return {
            "answer": response["answer"],
            "context": response["context"]
        }
    except Exception as e:
        return {
            "answer": f"Error: {str(e)}",
            "context": []
        }

def main():
    """Main execution"""
    print("\n" + "="*60)
    print("🌿 CarbonWiseAI - Llama 3.1 Testing Console")
    print("="*60 + "\n")
    
    # Initialize components
    vectorstore, llm = initialize_components()
    rag_chain = create_rag_chain(vectorstore, llm)
    
    print("\n✅ System ready with Llama 3.1 8B Instant!")
    print("You can now ask questions about carbon credits and emissions.")
    print("Type 'exit' or 'quit' to end the session.\n")
    print("-"*60)
    
    # Interactive loop
    while True:
        try:
            query = input("\n💬 Your question: ").strip()
            
            if query.lower() in ['exit', 'quit', 'bye']:
                print("\n👋 Goodbye! Thank you for using CarbonWiseAI.")
                break
            
            if not query:
                continue
            
            print("\n🤔 Processing your query with Llama 3.1...")
            result = process_query(rag_chain, query)
            
            print("\n" + "="*60)
            print("📝 ANSWER:")
            print("="*60)
            print(result["answer"])
            
            # Show sources
            if result["context"]:
                print("\n" + "="*60)
                print("📚 SOURCES:")
                print("="*60)
                for i, doc in enumerate(result["context"][:3], 1):
                    source = doc.metadata.get('source', 'Unknown')
                    print(f"\n{i}. {source}")
                    print(f"   Preview: {doc.page_content[:150]}...")
            
            print("\n" + "-"*60)
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            continue

if __name__ == "__main__":
    main()