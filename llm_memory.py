"""
CarbonWiseAI - Document Processing and Vector Store Creation
Run this file first to process your documents and create the FAISS vector store
"""

import os
import logging
from typing import List, Dict
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('document_processing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Configuration
DATA_PATH = "data/"
VECTORSTORE_PATH = "vectorstore/db_faiss"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

def load_documents(data_path: str, file_types: List[str] = None) -> List:
    """
    Load documents from the specified directory
    
    Args:
        data_path: Path to the directory containing documents
        file_types: List of file patterns to load (e.g., ['*.pdf', '*.txt'])
    
    Returns:
        List of loaded documents
    """
    if file_types is None:
        file_types = ['*.pdf', '*.txt', '*.md']
    
    documents = []
    
    for file_type in file_types:
        try:
            logger.info(f"Loading {file_type} files from {data_path}")
            
            # Choose appropriate loader based on file type
            if file_type == '*.pdf':
                loader = DirectoryLoader(
                    data_path,
                    glob=file_type,
                    loader_cls=PyPDFLoader,
                    show_progress=True,
                    use_multithreading=True,
                    loader_kwargs={'extract_images': False}
                )
            else:
                loader = DirectoryLoader(
                    data_path,
                    glob=file_type,
                    loader_cls=TextLoader,
                    show_progress=True,
                    use_multithreading=True,
                    loader_kwargs={'encoding': 'utf-8'}
                )
            
            loaded_docs = loader.load()
            documents.extend(loaded_docs)
            logger.info(f"Loaded {len(loaded_docs)} {file_type} files")
            
        except Exception as e:
            logger.error(f"Error loading {file_type} files: {e}")
    
    return documents

def create_chunks(documents: List, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> List:
    """
    Create text chunks from documents with metadata preservation
    
    Args:
        documents: List of documents to split
        chunk_size: Size of each chunk in characters
        chunk_overlap: Overlap between chunks
    
    Returns:
        List of document chunks
    """
    logger.info(f"Creating chunks with size={chunk_size}, overlap={chunk_overlap}")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True
    )
    
    chunks = text_splitter.split_documents(documents)
    
    # Add chunk metadata
    for i, chunk in enumerate(chunks):
        chunk.metadata['chunk_index'] = i
        chunk.metadata['chunk_size'] = len(chunk.page_content)
        chunk.metadata['processing_date'] = str(Path(__file__).stat().st_mtime)
    
    logger.info(f"Created {len(chunks)} chunks")
    
    # Log chunk size distribution
    chunk_sizes = [len(chunk.page_content) for chunk in chunks]
    logger.info(f"Chunk size stats - Min: {min(chunk_sizes)}, Max: {max(chunk_sizes)}, Avg: {sum(chunk_sizes)/len(chunk_sizes):.0f}")
    
    return chunks

def get_embedding_model():
    """
    Get the embedding model for vectorization
    
    Returns:
        HuggingFaceEmbeddings instance
    """
    logger.info("Initializing embedding model")
    
    model_kwargs = {
        'device': 'cpu',
        'trust_remote_code': True
    }
    
    encode_kwargs = {
        'normalize_embeddings': True,
        'batch_size': 32
    }
    
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )
    
    logger.info("Embedding model initialized successfully")
    return embedding_model

def create_vectorstore(chunks: List, embedding_model, save_path: str):
    """
    Create and save FAISS vector store
    
    Args:
        chunks: List of document chunks
        embedding_model: Embedding model for vectorization
        save_path: Path to save the vector store
    """
    logger.info("Creating FAISS vector store")
    
    try:
        # Create vector store
        vectorstore = FAISS.from_documents(chunks, embedding_model)
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Save vector store
        vectorstore.save_local(save_path)
        logger.info(f"Vector store saved to {save_path}")
        
        # Test the vector store
        test_query = "carbon emissions"
        test_results = vectorstore.similarity_search(test_query, k=3)
        logger.info(f"Test query '{test_query}' returned {len(test_results)} results")
        
        return vectorstore
        
    except Exception as e:
        logger.error(f"Error creating vector store: {e}")
        raise

def analyze_documents(documents: List):
    """
    Analyze loaded documents and print statistics
    
    Args:
        documents: List of loaded documents
    """
    logger.info("=" * 50)
    logger.info("DOCUMENT ANALYSIS")
    logger.info("=" * 50)
    
    # Document types
    doc_types = {}
    for doc in documents:
        source = doc.metadata.get('source', 'unknown')
        ext = Path(source).suffix if source != 'unknown' else 'unknown'
        doc_types[ext] = doc_types.get(ext, 0) + 1
    
    logger.info("Document types found:")
    for ext, count in doc_types.items():
        logger.info(f"  {ext}: {count} files")
    
    # Total pages/content
    total_chars = sum(len(doc.page_content) for doc in documents)
    logger.info(f"Total characters: {total_chars:,}")
    logger.info(f"Average document length: {total_chars/len(documents):,.0f} chars")
    
    logger.info("=" * 50)

def main():
    """Main execution function"""
    logger.info("=" * 50)
    logger.info("Starting CarbonWiseAI Document Processing")
    logger.info("=" * 50)
    
    # Check if data directory exists
    if not os.path.exists(DATA_PATH):
        logger.warning(f"Data directory '{DATA_PATH}' does not exist")
        logger.info(f"Creating data directory...")
        os.makedirs(DATA_PATH)
        logger.info(f"Please add your PDF/TXT files to the '{DATA_PATH}' directory")
        return
    
    # Load documents
    documents = load_documents(DATA_PATH)
    
    if not documents:
        logger.warning(f"No documents found in {DATA_PATH}")
        logger.info(f"Please add PDF or TXT files to the '{DATA_PATH}' directory")
        logger.info("Example files to add:")
        logger.info("  - Carbon credit methodologies")
        logger.info("  - GHG Protocol documents")
        logger.info("  - Industry emission factors")
        logger.info("  - Regulatory guidelines")
        return
    
    logger.info(f"Total documents loaded: {len(documents)}")
    
    # Analyze documents
    analyze_documents(documents)
    
    # Create chunks
    text_chunks = create_chunks(documents)
    
    # Get embeddings
    embedding_model = get_embedding_model()
    
    # Create and save vector store
    vectorstore = create_vectorstore(text_chunks, embedding_model, VECTORSTORE_PATH)
    
    logger.info("=" * 50)
    logger.info("✅ Document processing completed successfully!")
    logger.info(f"Vector store saved to: {VECTORSTORE_PATH}")
    logger.info("You can now run the chat interface: streamlit run chatinterface.py")
    logger.info("=" * 50)

if __name__ == "__main__":
    main()