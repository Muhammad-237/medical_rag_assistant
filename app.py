"""
Medical RAG Assistant - Main Streamlit Application
Beautiful UI with Medical Theme
"""
import streamlit as st
import os
import tempfile
from datetime import datetime
from pathlib import Path
import time
import json

# Import our modules
from config import Config
from rag_system import MedicalRAGSystem
from llm_integration import GeminiLLM

# Page configuration
st.set_page_config(
    page_title="Medical RAG Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/your-repo/medical-rag-assistant',
        'Report a bug': 'https://github.com/your-repo/medical-rag-assistant/issues',
        'About': 'Medical RAG Assistant - AI-powered medical information system'
    }
)

# Custom CSS for beautiful medical theme
def load_css():
    st.markdown("""
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global Styles */
    .main {
        font-family: 'Inter', sans-serif;
    }
    
    /* Header Styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
    }
    
    .main-header h1 {
        color: white;
        text-align: center;
        margin: 0;
        font-size: 3rem;
        font-weight: 700;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .main-header p {
        color: rgba(255,255,255,0.9);
        text-align: center;
        margin: 0.5rem 0 0 0;
        font-size: 1.2rem;
        font-weight: 300;
    }
    
    /* Sidebar Styling */
    .css-1d391kg {
        background-color: #f8f9ff;
    }
    
    /* Chat Message Styling */
    .chat-message {
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 15px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }
    
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        margin-left: 2rem;
    }
    
    .assistant-message {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        margin-right: 2rem;
    }
    
    /* Info Cards */
    .info-card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 5px 20px rgba(0,0,0,0.1);
        margin: 1rem 0;
        border-left: 5px solid #667eea;
    }
    
    .info-card h3 {
        color: #333;
        margin-top: 0;
        font-weight: 600;
    }
    
    .info-card p {
        color: #666;
        margin-bottom: 0;
    }
    
    /* Status indicators */
    .status-success {
        background-color: #d4edda;
        color: #155724;
        padding: 0.75rem 1rem;
        border-radius: 10px;
        border: 1px solid #c3e6cb;
        margin: 1rem 0;
    }
    
    .status-error {
        background-color: #f8d7da;
        color: #721c24;
        padding: 0.75rem 1rem;
        border-radius: 10px;
        border: 1px solid #f5c6cb;
        margin: 1rem 0;
    }
    
    .status-warning {
        background-color: #fff3cd;
        color: #856404;
        padding: 0.75rem 1rem;
        border-radius: 10px;
        border: 1px solid #ffeaa7;
        margin: 1rem 0;
    }
    
    /* Button Styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 1.5rem;
        font-weight: 500;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
    }
    
    /* File Uploader Styling */
    .uploadedFile {
        border: 2px dashed #667eea;
        border-radius: 10px;
        padding: 2rem;
        text-align: center;
        background-color: #f8f9ff;
    }
    
    /* Metrics Styling */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 5px 20px rgba(0,0,0,0.1);
        text-align: center;
        margin: 0.5rem;
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #667eea;
        display: block;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #666;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Progress Bar */
    .stProgress > div > div > div > div {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Hide Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Scrollbar styling */
    ::-webkit-scrollbar {
        width: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: #f1f1f1;
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: #555;
    }
    </style>
    """, unsafe_allow_html=True)

def render_header():
    """Render the main header"""
    st.markdown("""
    <div class="main-header">
        <h1>🏥 Medical RAG Assistant</h1>
        <p>AI-Powered Medical Information System with Gemini 2.5 Flash</p>
    </div>
    """, unsafe_allow_html=True)

def render_sidebar():
    """Render the sidebar with navigation and controls"""
    with st.sidebar:
        st.markdown("### 🔧 Control Panel")
        
        # Navigation
        page = st.selectbox(
            "Navigate",
            ["💬 Chat Assistant", "📚 Knowledge Base", "📊 Statistics", "⚙️ Settings"],
            index=0
        )
        
        st.markdown("---")
        
        # API Status Check
        st.markdown("### 🔌 System Status")
        if st.button("Check API Connection", key="check_api"):
            with st.spinner("Checking connection..."):
                try:
                    llm = GeminiLLM()
                    if llm.check_connection():
                        st.success("✅ Gemini API Connected")
                    else:
                        st.error("❌ API Connection Failed")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
        
        st.markdown("---")
        
        # Quick Stats
        if 'rag_system' in st.session_state and st.session_state.rag_system is not None:
            stats = st.session_state.rag_system.get_knowledge_base_stats()
            st.markdown("### 📈 Quick Stats")
            st.metric("Documents", stats.get('total_documents', 0))
            st.metric("Status", stats.get('status', 'Unknown').title())
        else:
            st.markdown("### 📈 Quick Stats")
            st.metric("Documents", 0)
            st.metric("Status", "Not Initialized")
        
        st.markdown("---")
        
        # Footer
        st.markdown("""
        <div style="text-align: center; color: #666; font-size: 0.8rem; margin-top: 2rem;">
            <p>Medical RAG Assistant v1.0</p>
            <p>Powered by Gemini 2.5 Flash</p>
        </div>
        """, unsafe_allow_html=True)
        
        return page

def initialize_session_state():
    """Initialize session state variables"""
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = None
    
    if 'llm' not in st.session_state:
        st.session_state.llm = None
    
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    if 'system_initialized' not in st.session_state:
        st.session_state.system_initialized = False

def initialize_systems():
    """Initialize RAG and LLM systems"""
    if not st.session_state.system_initialized:
        try:
            with st.spinner("Initializing Medical RAG Assistant..."):
                # Validate configuration first
                try:
                    Config.validate()
                except ValueError as e:
                    st.error(f"❌ Configuration error: {str(e)}")
                    return False
                
                # Initialize systems
                try:
                    # Try standard RAG system first
                    st.session_state.rag_system = MedicalRAGSystem()
                    st.info("✅ Using ChromaDB vector storage")
                except Exception as chroma_error:
                    st.warning(f"ChromaDB initialization failed: {chroma_error}")
                    st.info("🔄 Falling back to simple file-based storage...")
                    try:
                        from simple_rag import SimpleMedicalRAGSystem
                        st.session_state.rag_system = SimpleMedicalRAGSystem()
                        st.info("✅ Using simple file-based vector storage")
                    except Exception as simple_error:
                        raise Exception(f"Both RAG systems failed. ChromaDB: {chroma_error}, Simple: {simple_error}")
                
                st.session_state.llm = GeminiLLM()
                st.session_state.system_initialized = True
                
                st.success("✅ System initialized successfully!")
                time.sleep(1)
                st.rerun()
                
        except Exception as e:
            st.error(f"❌ System initialization failed: {str(e)}")
            st.session_state.system_initialized = False
            st.session_state.rag_system = None
            st.session_state.llm = None
            
            # Show specific error messages
            if "GOOGLE_API_KEY" in str(e):
                st.warning("🔑 Please set your Google API key in the .env file")
                st.code('GOOGLE_API_KEY=your_actual_gemini_api_key_here')
            elif "No module named" in str(e):
                st.warning("📦 Some required packages are missing. Please run: pip install -r requirements.txt")
            
            return False
    
    return True

def chat_page():
    """Render the chat interface page"""
    st.markdown("## 💬 Medical Chat Assistant")
    
    # Check if system is initialized
    if not st.session_state.get('system_initialized', False) or st.session_state.get('rag_system') is None:
        if not initialize_systems():
            st.error("퉴c System initialization failed. Please check your configuration.")
            return
    
    # Chat interface
    chat_container = st.container()
    
    # Display chat history
    with chat_container:
        if st.session_state.chat_history:
            for i, message in enumerate(st.session_state.chat_history):
                if message["is_user"]:
                    st.markdown(f"""
                    <div class="chat-message user-message">
                        <strong>👤 You:</strong><br>
                        {message["message"]}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="chat-message assistant-message">
                        <strong>🏥 Medical Assistant:</strong><br>
                        {message["message"]},
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="info-card">
                <h3>Welcome to Medical RAG Assistant! 👋</h3>
                <p>I'm here to help you with medical information and questions. You can:</p>
                <ul>
                    <li>Ask medical questions and get evidence-based answers</li>
                    <li>Upload medical documents to expand my knowledge base</li>
                    <li>Get summaries of complex medical information</li>
                </ul>
                <p><strong>Note:</strong> I provide educational information only. Always consult healthcare professionals for medical advice.</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Chat input
    user_input = st.chat_input("Ask me anything about medical topics...")
    
    if user_input:
        # Add user message to history
        st.session_state.chat_history.append({
            "message": user_input,
            "is_user": True,
            "timestamp": datetime.now()
        })
        
        # Get context from RAG system
        with st.spinner("Searching knowledge base..."):
            context_result = st.session_state.rag_system.retrieve_context(user_input)
        
        # Generate response
        with st.spinner("Generating response..."):
            response_result = st.session_state.llm.generate_response(
                user_input,
                context_result.get("context", ""),
                st.session_state.chat_history
            )
        
        # Add assistant response to history
        if response_result["success"]:
            st.session_state.chat_history.append({
                "message": response_result["response"],
                "is_user": False,
                "timestamp": datetime.now(),
                "sources": context_result.get("sources", []),
                "confidence": context_result.get("confidence_scores", [])
            })
        else:
            st.session_state.chat_history.append({
                "message": f"I apologize, but I encountered an error: {response_result.get('error', 'Unknown error')}",
                "is_user": False,
                "timestamp": datetime.now()
            })
        
        st.rerun()
    
    # Clear chat button
    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

def knowledge_base_page():
    """Render the knowledge base management page"""
    st.markdown("## 📚 Knowledge Base Management")
    
    # Check if system is initialized
    if not st.session_state.get('system_initialized', False) or st.session_state.get('rag_system') is None:
        if not initialize_systems():
            st.error("퉴c System initialization failed. Please check your configuration.")
            return
    
    # Knowledge base stats
    stats = st.session_state.rag_system.get_knowledge_base_stats()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <span class="metric-value">{stats.get('total_documents', 0)}</span>
            <span class="metric-label">Documents</span>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <span class="metric-value">{stats.get('status', 'Unknown').title()}</span>
            <span class="metric-label">Status</span>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <span class="metric-value">{len(st.session_state.chat_history)}</span>
            <span class="metric-label">Chat Messages</span>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # File upload section
    st.markdown("### 📤 Upload Medical Documents")
    
    uploaded_files = st.file_uploader(
        "Choose medical documents to add to the knowledge base",
        type=Config.ALLOWED_FILE_TYPES,
        accept_multiple_files=True,
        help="Supported formats: PDF, TXT, DOCX, MD"
    )
    
    if uploaded_files:
        if st.button("Process Documents", key="process_docs"):
            progress_bar = st.progress(0)
            status_placeholder = st.empty()
            results_placeholder = st.empty()
            
            successful_uploads = 0
            failed_uploads = 0
            
            for i, uploaded_file in enumerate(uploaded_files):
                # Update progress
                progress = (i + 1) / len(uploaded_files)
                progress_bar.progress(progress)
                status_placeholder.text(f"Processing {uploaded_file.name}...")
                
                try:
                    # Save uploaded file temporarily
                    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                        tmp_file.write(uploaded_file.getbuffer())
                        tmp_file_path = tmp_file.name
                    
                    # Process the file
                    result = st.session_state.rag_system.add_document_from_file(
                        tmp_file_path,
                        uploaded_file.name.split('.')[-1],
                        uploaded_file.name
                    )
                    
                    # Clean up temporary file
                    try:
                        os.unlink(tmp_file_path)
                    except:
                        pass  # Ignore cleanup errors
                    
                    # Show result
                    if result["success"]:
                        st.success(f"✅ {result['message']}")
                        successful_uploads += 1
                    else:
                        st.error(f"❌ {result['message']}")
                        failed_uploads += 1
                        
                except Exception as e:
                    st.error(f"❌ Error processing {uploaded_file.name}: {str(e)}")
                    failed_uploads += 1
                    # Clean up temporary file if it exists
                    try:
                        if 'tmp_file_path' in locals():
                            os.unlink(tmp_file_path)
                    except:
                        pass
            
            progress_bar.progress(1.0)
            status_placeholder.text("Processing completed!")
            
            # Show summary
            if successful_uploads > 0 and failed_uploads == 0:
                st.success(f"🎉 Successfully processed all {successful_uploads} documents!")
            elif successful_uploads > 0 and failed_uploads > 0:
                st.warning(f"⚠️ Processed {successful_uploads} documents successfully, {failed_uploads} failed.")
            elif failed_uploads > 0:
                st.error(f"❌ Failed to process all {failed_uploads} documents.")
            
            time.sleep(2)
            st.rerun()
    
    st.markdown("---")
    
    # Text input section
    st.markdown("### ✏️ Add Text Content")
    
    text_input = st.text_area(
        "Enter medical text content directly",
        height=200,
        placeholder="Paste medical articles, research papers, or other relevant text content here..."
    )
    
    if text_input.strip():
        source_name = st.text_input("Source name (optional)", placeholder="e.g., 'Medical Article - Heart Disease'")
        
        if st.button("Add Text Content", key="add_text"):
            result = st.session_state.rag_system.add_text_content(
                text_input,
                source_name or "Manual Input"
            )
            
            if result["success"]:
                st.success(f"✅ {result['message']}")
            else:
                st.error(f"❌ {result['message']}")
            
            time.sleep(1)
            st.rerun()
    
    st.markdown("---")
    
    # Management actions
    st.markdown("### 🔧 Management Actions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🔄 Refresh Stats", key="refresh_stats"):
            st.rerun()
    
    with col2:
        if st.button("🗑️ Clear Knowledge Base", key="clear_kb"):
            if st.session_state.get('confirm_clear', False):
                result = st.session_state.rag_system.clear_knowledge_base()
                if result["success"]:
                    st.success("✅ Knowledge base cleared successfully")
                    st.session_state.confirm_clear = False
                else:
                    st.error(f"❌ {result['message']}")
                time.sleep(1)
                st.rerun()
            else:
                st.session_state.confirm_clear = True
                st.warning("⚠️ Click again to confirm clearing the knowledge base")

def statistics_page():
    """Render the statistics page"""
    st.markdown("## 📊 System Statistics")
    
    if not st.session_state.get('system_initialized', False) or st.session_state.get('rag_system') is None:
        if not initialize_systems():
            st.error("퉴c System initialization failed. Please check your configuration.")
            return
    
    # Get comprehensive stats
    kb_stats = st.session_state.rag_system.get_knowledge_base_stats()
    
    # Main metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="📄 Total Documents",
            value=kb_stats.get('total_documents', 0),
            delta=None
        )
    
    with col2:
        st.metric(
            label="💬 Chat Messages",
            value=len(st.session_state.chat_history),
            delta=None
        )
    
    with col3:
        user_messages = sum(1 for msg in st.session_state.chat_history if msg["is_user"])
        st.metric(
            label="❓ User Questions",
            value=user_messages,
            delta=None
        )
    
    with col4:
        st.metric(
            label="🤖 AI Responses",
            value=len(st.session_state.chat_history) - user_messages if st.session_state.chat_history else 0,
            delta=None
        )
    
    st.markdown("---")
    
    # Chat activity over time (simplified)
    if st.session_state.chat_history:
        st.markdown("### 📈 Recent Activity")
        
        # Show recent messages
        recent_messages = st.session_state.chat_history[-10:]
        for msg in recent_messages:
            timestamp = msg.get('timestamp', datetime.now()).strftime("%H:%M:%S")
            role = "👤 User" if msg["is_user"] else "🏥 Assistant"
            preview = msg["message"][:100] + "..." if len(msg["message"]) > 100 else msg["message"]
            st.text(f"{timestamp} - {role}: {preview}")
    
    st.markdown("---")
    
    # System information
    st.markdown("### 🔧 System Information")
    
    info_data = {
        "Model": Config.MODEL_NAME,
        "Embedding Model": Config.EMBEDDING_MODEL,
        "Max Tokens": Config.MAX_TOKENS,
        "Temperature": Config.TEMPERATURE,
        "Knowledge Base Status": kb_stats.get('status', 'Unknown'),
        "Vector DB Directory": Config.VECTOR_DB_PERSIST_DIR
    }
    
    for key, value in info_data.items():
        st.text(f"{key}: {value}")

def settings_page():
    """Render the settings page"""
    st.markdown("## ⚙️ Settings")
    
    st.markdown("### 🔑 API Configuration")
    
    # Check current API key status
    api_key_status = "✅ Configured" if Config.GOOGLE_API_KEY else "❌ Not Set"
    st.text(f"Google API Key Status: {api_key_status}")
    
    if not Config.GOOGLE_API_KEY:
        st.warning("Please set your Google API key in the .env file to use the Medical RAG Assistant.")
        st.code('GOOGLE_API_KEY=your_gemini_api_key_here')
    
    st.markdown("---")
    
    st.markdown("### 📋 Configuration")
    
    # Display current configuration
    config_data = {
        "App Title": Config.APP_TITLE,
        "Model Name": Config.MODEL_NAME,
        "Max Tokens": Config.MAX_TOKENS,
        "Temperature": Config.TEMPERATURE,
        "Chunk Size": Config.CHUNK_SIZE,
        "Chunk Overlap": Config.CHUNK_OVERLAP,
        "Max File Size (MB)": Config.MAX_FILE_SIZE_MB,
        "Allowed File Types": ", ".join(Config.ALLOWED_FILE_TYPES)
    }
    
    for key, value in config_data.items():
        st.text(f"{key}: {value}")
    
    st.markdown("---")
    
    st.markdown("### 🏥 Medical Disclaimer")
    st.info("""
    **Important Medical Disclaimer:**
    
    This Medical RAG Assistant is an AI-powered tool designed to provide educational and informational content about medical topics. It is NOT intended to:
    
    - Replace professional medical advice, diagnosis, or treatment
    - Provide specific medical diagnoses or treatment recommendations
    - Serve as a substitute for consultation with qualified healthcare professionals
    
    **Always consult with healthcare professionals for:**
    - Medical emergencies
    - Specific health concerns
    - Treatment decisions
    - Medication advice
    - Diagnosis of symptoms
    
    The information provided by this assistant should be used for educational purposes only.
    """)

def main():
    """Main application function"""
    # Load custom CSS
    load_css()
    
    # Initialize session state
    initialize_session_state()
    
    # Render header
    render_header()
    
    # Render sidebar and get selected page
    selected_page = render_sidebar()
    
    # Render selected page
    if selected_page == "💬 Chat Assistant":
        chat_page()
    elif selected_page == "📚 Knowledge Base":
        knowledge_base_page()
    elif selected_page == "📊 Statistics":
        statistics_page()
    elif selected_page == "⚙️ Settings":
        settings_page()

if __name__ == "__main__":
    main()