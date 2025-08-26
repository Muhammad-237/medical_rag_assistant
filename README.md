# 🏥 Medical RAG Assistant

A beautiful, AI-powered Medical Retrieval-Augmented Generation (RAG) Assistant built with Python, Streamlit, and Google's Gemini 2.5 Flash API. This application provides intelligent medical information retrieval and question-answering capabilities with a stunning medical-themed user interface.

## ✨ Features

- **🤖 Advanced AI Integration**: Powered by Google's Gemini 2.5 Flash for state-of-the-art medical information processing
- **📚 Intelligent Document Processing**: Upload and process medical documents (PDF, DOCX, TXT, MD)
- **🔍 Smart Retrieval System**: Vector-based similarity search using ChromaDB and sentence transformers
- **💬 Interactive Chat Interface**: Beautiful chat interface for medical consultations
- **🎨 Medical-Themed UI**: Professional, responsive design with medical color schemes
- **📊 Analytics Dashboard**: Comprehensive statistics and system monitoring
- **⚕️ Medical Safety**: Built-in medical disclaimers and safety guidelines
- **🔒 Secure Configuration**: Environment-based API key management

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- Google API Key for Gemini (Get it from [Google AI Studio](https://makersuite.google.com/app/apikey))

### Installation

1. **Clone or download the project:**
   ```bash
   cd "Medical Rag Assistant"
   ```

2. **Activate the virtual environment:**
   ```bash
   # On Windows
   med\Scripts\activate
   
   # On macOS/Linux
   source med/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure API Key:**
   
   Edit the `.env` file and add your Google API key:
   ```env
   GOOGLE_API_KEY=your_actual_gemini_api_key_here
   ```

5. **Run the application:**
   ```bash
   streamlit run app.py
   ```

6. **Open your browser:**
   
   The app will automatically open at `http://localhost:8501`

## 🎯 Usage Guide

### Getting Started

1. **System Initialization**: On first launch, the system will initialize the RAG components and connect to the Gemini API.

2. **Check API Connection**: Use the "Check API Connection" button in the sidebar to verify your setup.

### Adding Medical Knowledge

#### Upload Documents
1. Go to the "📚 Knowledge Base" page
2. Use the file uploader to add medical documents
3. Supported formats: PDF, TXT, DOCX, MD
4. Click "Process Documents" to add them to the knowledge base

#### Add Text Content
1. Navigate to the "✏️ Add Text Content" section
2. Paste medical articles or research content
3. Provide a source name for reference
4. Click "Add Text Content"

### Asking Medical Questions

1. Go to the "💬 Chat Assistant" page
2. Type your medical question in the chat input
3. The system will:
   - Search the knowledge base for relevant information
   - Generate an AI-powered response using Gemini 2.5 Flash
   - Provide sources and confidence scores
   - Include appropriate medical disclaimers

### Monitoring System

- **📊 Statistics Page**: View system metrics, document counts, and activity
- **⚙️ Settings Page**: Check configuration and API status
- **🔧 Control Panel**: Quick access to system functions in the sidebar

## 🏗️ Architecture

### Components

1. **RAG System (`rag_system.py`)**:
   - Document processing and chunking
   - Vector embeddings with Sentence Transformers
   - ChromaDB for vector storage and retrieval

2. **LLM Integration (`llm_integration.py`)**:
   - Gemini 2.5 Flash API integration
   - Medical-focused prompt engineering
   - Safety and content filtering

3. **Streamlit UI (`app.py`)**:
   - Multi-page application with beautiful medical theme
   - Chat interface with message history
   - Document upload and management
   - Real-time statistics and monitoring

4. **Configuration (`config.py`)**:
   - Centralized configuration management
   - Environment variable handling
   - System validation

### Data Flow

```
User Question → RAG Retrieval → Context + Question → Gemini API → Medical Response
     ↑                ↑                    ↑              ↑           ↓
Knowledge Base ← Document Upload    Prompt Engineering  Safety    User Interface
```

## 🔧 Configuration

### Environment Variables

Edit the `.env` file to configure:

```env
# Required: Your Google API Key
GOOGLE_API_KEY=your_gemini_api_key_here

# Optional: Customize these settings
APP_TITLE="Medical RAG Assistant"
MAX_TOKENS=2048
TEMPERATURE=0.3
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
```

### Model Settings

The application uses:
- **LLM**: Gemini 2.5 Flash (`gemini-2.0-flash-exp`)
- **Embeddings**: SentenceTransformers (`all-MiniLM-L6-v2`)
- **Vector DB**: ChromaDB with cosine similarity

## 🛡️ Medical Safety

### Built-in Safety Features

- **Medical Disclaimers**: Automatic addition of medical disclaimers to all responses
- **Professional Guidance**: Encourages consultation with healthcare professionals
- **Content Filtering**: Gemini's built-in safety filters for medical content
- **Educational Focus**: Emphasizes educational rather than diagnostic information

### Important Notes

⚠️ **This application is for educational purposes only and should never replace professional medical advice, diagnosis, or treatment.**

## 📱 User Interface

### Pages Overview

1. **💬 Chat Assistant**: Interactive medical Q&A interface
2. **📚 Knowledge Base**: Document upload and management
3. **📊 Statistics**: System metrics and activity monitoring
4. **⚙️ Settings**: Configuration and system information

### Design Features

- **Responsive Design**: Works on desktop and mobile devices
- **Medical Theme**: Professional color scheme with medical iconography
- **Smooth Animations**: CSS transitions and hover effects
- **Dark/Light Compatibility**: Streamlit's native theme support

## 🔍 Troubleshooting

### Common Issues

1. **API Key Error**:
   - Ensure your Google API key is correctly set in the `.env` file
   - Verify the key has access to Gemini API

2. **Installation Issues**:
   - Make sure you're using Python 3.8+
   - Try updating pip: `pip install --upgrade pip`

3. **Memory Issues**:
   - Large documents may require more RAM
   - Consider processing documents in smaller batches

4. **Slow Performance**:
   - Initial embedding creation can take time
   - Subsequent queries should be faster due to caching

### Getting Help

If you encounter issues:
1. Check the sidebar "System Status" for connection problems
2. Review the error messages in the Streamlit interface
3. Ensure all dependencies are properly installed

## 🤝 Contributing

Contributions are welcome! Please consider:

- Adding new document format support
- Improving the UI/UX design
- Enhancing the medical safety features
- Adding more comprehensive error handling

## 📄 License

This project is intended for educational and research purposes. Please ensure compliance with medical regulations and guidelines in your jurisdiction.

## 🙏 Acknowledgments

- **Google AI**: For the powerful Gemini 2.5 Flash API
- **Streamlit**: For the excellent web framework
- **LangChain**: For document processing capabilities
- **ChromaDB**: For vector storage and retrieval
- **Sentence Transformers**: For embedding generation

---

**Happy Medical Research! 🏥✨**