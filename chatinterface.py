"""
CarbonWiseAI - Carbon Credit Consulting Chatbot
Main Streamlit application file
"""

import os
import streamlit as st
from typing import List, Dict, Any
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import re
from datetime import datetime
import tempfile
import json

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Using langchain_classic consistently
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.memory import ConversationBufferMemory

from dotenv import load_dotenv
load_dotenv()


# ========== CUSTOM CSS FOR BETTER UI ==========
def apply_custom_css():
    """Apply custom CSS styling to the Streamlit app"""
    st.markdown("""
        <style>
        /* Main container styling - Remove white backgrounds */
        .main {
            padding: 0rem 1rem;
            background: transparent;
        }
        
        /* Chat message styling */
        .stChatMessage {
            padding: 1rem;
            border-radius: 10px;
            margin-bottom: 1rem;
            animation: fadeIn 0.5s ease-in;
        }
        
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        /* Header styling */
        .main-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 2rem;
            border-radius: 10px;
            margin-bottom: 2rem;
            color: white;
            text-align: center;
            animation: slideDown 0.5s ease-out;
        }
        
        @keyframes slideDown {
            from { transform: translateY(-20px); opacity: 0; }
            to { transform: translateY(0); opacity: 1; }
        }
        
        .main-header h1 {
            margin: 0;
            font-size: 2.5rem;
        }
        
        .main-header p {
            margin: 0.5rem 0 0;
            opacity: 0.9;
        }
        
        /* Sidebar styling */
        .css-1d391kg {
            background-color: #f8f9fa;
        }
        
        /* Button styling */
        .stButton > button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 0.5rem 1rem;
            border-radius: 5px;
            transition: all 0.3s ease;
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 8px rgba(0,0,0,0.2);
        }
        
        /* Info boxes */
        .info-box {
            background-color: #e8f5e9;
            border-left: 4px solid #4caf50;
            padding: 1rem;
            border-radius: 5px;
            margin: 1rem 0;
        }
        
        .warning-box {
            background-color: #fff3e0;
            border-left: 4px solid #ff9800;
            padding: 1rem;
            border-radius: 5px;
            margin: 1rem 0;
        }
        
        /* Success message styling */
        .success-message {
            background-color: #d4edda;
            color: #155724;
            padding: 0.75rem;
            border-radius: 5px;
            margin: 0.5rem 0;
        }
        
        /* Ensure chat input is always visible */
        .stChatInput {
            position: sticky;
            bottom: 0;
            background-color: black;
            padding: 1rem;
            z-index: 100;
        }
        </style>
    """, unsafe_allow_html=True)

# ========== DOCUMENT PROCESSING CLASS ==========
class DocumentProcessor:
    """Handle document upload and processing"""
    
    def __init__(self):
        self.temp_dir = tempfile.mkdtemp()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
    def process_uploaded_file(self, uploaded_file) -> List:
        """Process uploaded file and return document chunks"""
        try:
            # Save uploaded file temporarily
            file_path = os.path.join(self.temp_dir, uploaded_file.name)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Load document based on file type
            if uploaded_file.name.endswith('.pdf'):
                loader = PyPDFLoader(file_path)
                documents = loader.load()
            elif uploaded_file.name.endswith('.txt'):
                loader = TextLoader(file_path, encoding='utf-8')
                documents = loader.load()
            elif uploaded_file.name.endswith('.csv'):
                # Handle CSV files
                df = pd.read_csv(file_path)
                documents = self._process_csv(df, uploaded_file.name)
            else:
                st.error(f"Unsupported file type: {uploaded_file.name}")
                return []
            
            # Add metadata
            for doc in documents:
                doc.metadata['source'] = uploaded_file.name
                doc.metadata['upload_date'] = datetime.now().isoformat()
                doc.metadata['file_type'] = uploaded_file.type
            
            # Split into chunks
            chunks = self.text_splitter.split_documents(documents)
            
            return chunks
            
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
            return []
    
    def _process_csv(self, df: pd.DataFrame, filename: str) -> List:
        """Process CSV file into documents"""
        from langchain.schema import Document
        
        documents = []
        
        # Create summary document
        summary = f"CSV Report: {filename}\n"
        summary += f"Columns: {', '.join(df.columns)}\n"
        summary += f"Rows: {len(df)}\n\n"
        summary += "Data Summary:\n"
        summary += df.describe().to_string()
        
        documents.append(Document(
            page_content=summary,
            metadata={"source": filename, "type": "summary"}
        ))
        
        # Create individual row documents for key data points
        for idx, row in df.iterrows():
            # Check for carbon/emissions related columns
            carbon_columns = [col for col in df.columns if any(x in col.lower() for x in ['emission', 'co2', 'carbon', 'tco2', 'footprint'])]
            if carbon_columns:
                row_content = f"Row {idx + 1}: " + ", ".join([f"{col}: {val}" for col, val in row.items()])
                documents.append(Document(
                    page_content=row_content,
                    metadata={"source": filename, "row": idx, "type": "data"}
                ))
        
        return documents

# ========== CARBON CREDIT CONSULTANT CLASS ==========
class CarbonCreditConsultant:
    """Enhanced Carbon Credit Consulting Assistant"""
    
    def __init__(self):
        self.db_path = "vectorstore/db_faiss"
        self.embedding_model = None
        self.vectorstore = None
        self.uploaded_vectorstore = None
        self.llm = None
        self.rag_chain = None
        self.has_uploaded_docs = False
        # Using langchain_classic memory
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        
    def initialize_embeddings(self):
        """Initialize the embedding model"""
        try:
            self.embedding_model = HuggingFaceEmbeddings(
                model_name='sentence-transformers/all-MiniLM-L6-v2',
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            return True
        except Exception as e:
            st.error(f"Error initializing embeddings: {str(e)}")
            return False
    
    def load_vectorstore(self):
        """Load main FAISS vector store with error handling"""
        try:
            if not self.embedding_model:
                self.initialize_embeddings()
                
            if os.path.exists(self.db_path):
                self.vectorstore = FAISS.load_local(
                    self.db_path, 
                    self.embedding_model, 
                    allow_dangerous_deserialization=True
                )
                return True
            else:
                st.warning(f"Main vector store not found at {self.db_path}")
                st.info("You can still upload your own documents for analysis.")
                return False
        except Exception as e:
            st.error(f"Error loading vector store: {str(e)}")
            return False
    
    def add_uploaded_documents(self, chunks: List):
        """Add uploaded documents to a separate vector store"""
        try:
            if not self.embedding_model:
                self.initialize_embeddings()
            
            # Create vector store from uploaded documents
            self.uploaded_vectorstore = FAISS.from_documents(
                chunks, 
                self.embedding_model
            )
            self.has_uploaded_docs = True
            return True
        except Exception as e:
            st.error(f"Error adding uploaded documents: {str(e)}")
            return False
    
    def initialize_llm(self):
        """Initialize Groq LLM with Llama 3.1"""
        GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
        if not GROQ_API_KEY:
            st.error("GROQ_API_KEY not found in environment variables")
            st.info("Please add your GROQ_API_KEY to the .env file")
            return False
        
        try:
            self.llm = ChatGroq(
                model="llama-3.1-8b-instant",
                temperature=0.3,
                max_tokens=2048,
                api_key=GROQ_API_KEY,
            )
            return True
        except Exception as e:
            st.error(f"Error initializing LLM: {str(e)}")
            return False
    
    def create_enhanced_prompt(self):
        """Create enhanced prompt template with uploaded document context"""
        return ChatPromptTemplate.from_template("""
You are CarbonWiseAI, a senior carbon credit and emissions consultant.

**IMPORTANT:** The user may have uploaded their own documents (sustainability reports, carbon data, etc.). 
If uploaded documents are provided in the context, prioritize that information when answering questions about their specific data.

---------------------
CONTEXT:
{context}
---------------------

USER QUERY:
{input}

INSTRUCTIONS:
- If uploaded documents are in the context, use that information FIRST for questions about their specific data
- Use only the given context. Do NOT use outside knowledge
- If the answer is not available in the context, say:
  "The provided context does not contain enough information to answer this question."
- Be accurate, structured, and concise
- When analyzing uploaded data, provide specific insights from their documents
- If you see numbers or metrics in the context, include them in your response

ANSWER:
""")
    
    def setup_rag_chain(self):
        """Setup the RAG chain with combined retrieval"""
        if not self.llm:
            return False
        
        try:
            prompt = self.create_enhanced_prompt()
            
            # Create combine documents chain
            combine_docs_chain = create_stuff_documents_chain(
                self.llm, 
                prompt
            )
            
            # Simple approach: Use uploaded docs if available, otherwise use main vectorstore
            if self.has_uploaded_docs and self.uploaded_vectorstore:
                # Use uploaded documents as primary source
                retriever = self.uploaded_vectorstore.as_retriever(search_kwargs={'k': 8})
            elif self.vectorstore:
                # Use main knowledge base
                retriever = self.vectorstore.as_retriever(search_kwargs={'k': 5})
            else:
                st.warning("No vector stores available. Please upload documents.")
                return False
            
            # Create retrieval chain
            self.rag_chain = create_retrieval_chain(
                retriever, 
                combine_docs_chain
            )
            return True
        except Exception as e:
            st.error(f"Error setting up RAG chain: {str(e)}")
            return False
    
    def process_query(self, query: str) -> Dict[str, Any]:
        """Process user query with enhanced context"""
        try:
            # Process through RAG chain
            response = self.rag_chain.invoke({'input': query})
            
            answer = response.get('answer', 'No answer generated')
            context = response.get('context', [])
            
            # Get relevant documents with scores from appropriate source
            if self.has_uploaded_docs and self.uploaded_vectorstore:
                docs_with_scores = self.uploaded_vectorstore.similarity_search_with_score(query, k=3)
            elif self.vectorstore:
                docs_with_scores = self.vectorstore.similarity_search_with_score(query, k=3)
            else:
                docs_with_scores = []
            
            context_with_scores = [
                {
                    "content": doc.page_content[:300],
                    "score": float(score),
                    "metadata": doc.metadata
                }
                for doc, score in docs_with_scores
            ]
            
            # Update memory
            self.memory.save_context(
                {"input": query},
                {"output": answer}
            )
            
            return {
                "answer": answer,
                "context": context_with_scores,
                "sources": [doc.metadata for doc in context[:3]] if context else []
            }
        except Exception as e:
            import traceback
            error_details = traceback.format_exc()
            print(f"Error details: {error_details}")
            return {
                "answer": f"⚠️ Error processing your query: {str(e)}\n\nPlease try rephrasing your question.",
                "context": [],
                "sources": []
            }
    
    def clear_memory(self):
        """Clear conversation memory"""
        self.memory.clear()
    
    def clear_uploaded_docs(self):
        """Clear uploaded documents"""
        self.uploaded_vectorstore = None
        self.has_uploaded_docs = False

# ========== UTILITY FUNCTIONS ==========
def create_data_visualization(data_text: str):
    """Create visualizations from carbon data if present"""
    try:
        # Look for carbon-related numbers
        carbon_pattern = r'(\d+(?:\.\d+)?)\s*(?:tons?|tCO2|kgCO2|metric tons?|MTCO2)'
        matches = re.findall(carbon_pattern, data_text, re.IGNORECASE)
        
        if len(matches) >= 2:
            values = [float(m) for m in matches[:5]]
            fig = go.Figure(data=[
                go.Bar(
                    x=[f"Value {i+1}" for i in range(len(values))],
                    y=values,
                    marker_color='#667eea',
                    text=values,
                    textposition='auto',
                )
            ])
            fig.update_layout(
                title="Carbon Emissions Data Detected",
                xaxis_title="Data Points",
                yaxis_title="CO₂ Equivalent (tons)",
                template="plotly_white",
                height=400,
                showlegend=False
            )
            return fig
    except Exception as e:
        print(f"Visualization error: {e}")
    return None

def display_sidebar():
    """Display sidebar content"""
    with st.sidebar:
        st.markdown("## 🌿 CarbonWiseAI")
        st.markdown("---")
        
        st.markdown("### 📊 Carbon Dashboard")
        
        # Quick stats
        col1, col2 = st.columns(2)
        with col1:
            st.metric(
                "Global Carbon Market", 
                "$887B", 
                "▲ 12%",
                help="Total value of global carbon markets in 2023"
            )
        with col2:
            st.metric(
                "Global Emissions", 
                "36.8 Gt", 
                "▼ 2%",
                help="Global CO₂ emissions in 2023"
            )
        
        st.markdown("---")
        
        # Document Upload Section
        st.markdown("### 📄 Upload Your Report")
        st.markdown("Upload sustainability reports, carbon data, or ESG documents for personalized analysis:")
        
        uploaded_files = st.file_uploader(
            "Choose files",
            type=["pdf", "txt", "csv"],
            accept_multiple_files=True,
            key="file_uploader",
            help="Upload PDF, TXT, or CSV files containing your sustainability data"
        )
        
        if uploaded_files:
            doc_processor = DocumentProcessor()
            all_chunks = []
            
            with st.spinner("📚 Processing uploaded documents..."):
                for file in uploaded_files:
                    chunks = doc_processor.process_uploaded_file(file)
                    if chunks:
                        all_chunks.extend(chunks)
                        st.success(f"✅ Processed: {file.name}")
                
                if all_chunks and 'consultant' in st.session_state:
                    if st.session_state.consultant.add_uploaded_documents(all_chunks):
                        st.success(f"✨ {len(all_chunks)} document chunks added to knowledge base!")
                        st.session_state.uploaded_docs_count = len(uploaded_files)
                        # Rebuild RAG chain with uploaded docs
                        if st.session_state.consultant.setup_rag_chain():
                            st.success("✅ RAG chain updated with uploaded documents!")
                    else:
                        st.error("Failed to process uploaded documents")
        
        # Clear uploaded documents button
        if 'uploaded_docs_count' in st.session_state and st.session_state.uploaded_docs_count > 0:
            if st.button("🗑️ Clear Uploaded Documents", use_container_width=True, key="clear_docs"):
                if 'consultant' in st.session_state:
                    st.session_state.consultant.clear_uploaded_docs()
                st.session_state.uploaded_docs_count = 0
                # Rebuild RAG chain without uploaded docs
                st.session_state.consultant.setup_rag_chain()
                st.success("Uploaded documents cleared!")
                st.rerun()
        
        st.markdown("---")
        
        # Query templates
        st.markdown("### 🔍 Quick Queries")
        query_templates = [
            "What are carbon credits and how do they work?",
            "How to calculate my organization's carbon footprint?",
            "What are the best strategies to reduce emissions?",
            "Explain the carbon credit trading process",
            "What are ESG reporting requirements?",
            "Industry benchmarks for carbon emissions",
            "How to verify carbon credits?"
        ]
        
        for template in query_templates:
            if st.button(template, key=template[:30], use_container_width=True):
                st.session_state.quick_query = template
                st.rerun()
        
        st.markdown("---")
        
        # Settings section
        st.markdown("### ⚙️ Settings")
        
        # Clear conversation button
        if st.button("🗑️ Clear Conversation", use_container_width=True, key="clear_conv"):
            if 'consultant' in st.session_state:
                st.session_state.consultant.clear_memory()
            st.session_state.messages = []
            st.success("Conversation cleared!")
            st.rerun()
        
        st.markdown("---")
        
        # About section
        st.markdown("### ℹ️ About")
        st.info(
            "**CarbonWiseAI** provides AI-powered carbon credit consulting. "
            "Upload your sustainability reports to get personalized insights based on your data.\n\n"
            "⚠️ **Disclaimer**: This is an AI assistant. For official compliance "
            "decisions, please consult certified professionals."
        )
        
        st.markdown("---")
        st.caption("Version 2.0 | Powered by Groq AI (Llama 3.1)")

# ========== MAIN APPLICATION ==========
def main():
    """Main application entry point"""
    # Page configuration
    st.set_page_config(
        page_title="CarbonWiseAI - Carbon Credit Consultant",
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Apply custom CSS
    apply_custom_css()
    
    # Display sidebar
    display_sidebar()
    
    # Main header
    st.markdown("""
    <div class="main-header">
        <h1>🌿 CarbonWiseAI Consultant</h1>
        <p>Your AI-powered carbon credit and emissions expert</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    if 'consultant' not in st.session_state:
        with st.spinner("🌿 Initializing CarbonWiseAI..."):
            st.session_state.consultant = CarbonCreditConsultant()
            
            # Initialize components
            if st.session_state.consultant.initialize_embeddings():
                st.session_state.consultant.load_vectorstore()
                if st.session_state.consultant.initialize_llm():
                    if st.session_state.consultant.setup_rag_chain():
                        st.success("✅ CarbonWiseAI is ready!")
                    else:
                        st.warning("⚠️ No knowledge base loaded. Please upload documents to get started.")
                else:
                    st.error("Failed to initialize LLM")
            else:
                st.error("Failed to initialize embeddings")
    
    if 'uploaded_docs_count' not in st.session_state:
        st.session_state.uploaded_docs_count = 0
    
    if 'messages' not in st.session_state:
        st.session_state.messages = []
        
        # Add welcome message
        welcome_msg = """Hello! I'm CarbonWiseAI, your carbon credit consultant. 🌿

I can help you with:
- 📊 Carbon footprint analysis
- 💚 Carbon credit information
- 📈 Emissions reduction strategies
- 📋 ESG reporting guidance
- 🔍 Regulatory compliance

**📄 To get personalized insights, upload your sustainability reports or carbon data in the sidebar!**

How can I assist you today?"""
        st.session_state.messages.append({'role': 'assistant', 'content': welcome_msg})
    
    # Display uploaded docs status
    if st.session_state.uploaded_docs_count > 0:
        st.info(f"📄 **{st.session_state.uploaded_docs_count} document(s) uploaded** - I can now answer questions based on your data!")
    
    # Create a container for chat messages
    chat_container = st.container()
    
    # Display chat history in container
    with chat_container:
        for message in st.session_state.messages:
            with st.chat_message(message['role']):
                st.markdown(message['content'])
                
                # Show visualizations for data analysis if present
                if message['role'] == 'user' and len(message['content']) > 20:
                    fig = create_data_visualization(message['content'])
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
    
    # Handle quick query (set from sidebar buttons)
    if 'quick_query' in st.session_state and st.session_state.quick_query:
        prompt = st.session_state.quick_query
        del st.session_state.quick_query
        # Process the quick query immediately
        if prompt:
            # Add user message
            st.session_state.messages.append({'role': 'user', 'content': prompt})
            
            # Process and add assistant response
            with st.chat_message('assistant'):
                with st.spinner("🌿 Analyzing your query..."):
                    response = st.session_state.consultant.process_query(prompt)
                    st.markdown(response["answer"])
                    
                    # Show sources if available
                    if response["sources"]:
                        with st.expander("📚 View Sources"):
                            for i, source in enumerate(response["sources"][:3], 1):
                                source_name = source.get('source', 'Unknown')
                                if source.get('page'):
                                    st.markdown(f"**Source {i}:** {source_name} (Page {source['page']})")
                                else:
                                    st.markdown(f"**Source {i}:** {source_name}")
                    
                    # Add to history
                    st.session_state.messages.append({
                        'role': 'assistant', 
                        'content': response["answer"]
                    })
            st.rerun()
    
    # Chat input - always available at the bottom
    prompt = st.chat_input(
        "Ask about carbon credits, emissions, sustainability, or upload your carbon data...",
        key="chat_input_main"
    )
    
    if prompt:
        # Add user message
        st.session_state.messages.append({'role': 'user', 'content': prompt})
        
        # Process and add assistant response
        with st.chat_message('assistant'):
            with st.spinner("🌿 Analyzing your query..."):
                response = st.session_state.consultant.process_query(prompt)
                
                # Display answer
                st.markdown(response["answer"])
                
                # Show sources if available
                if response["sources"]:
                    with st.expander("📚 View Sources"):
                        for i, source in enumerate(response["sources"][:3], 1):
                            source_name = source.get('source', 'Unknown')
                            if source.get('page'):
                                st.markdown(f"**Source {i}:** {source_name} (Page {source['page']})")
                            else:
                                st.markdown(f"**Source {i}:** {source_name}")
                
                # Add to history
                st.session_state.messages.append({
                    'role': 'assistant', 
                    'content': response["answer"]
                })
        
        # Rerun to update the display
        st.rerun()

if __name__ == "__main__":
    main()