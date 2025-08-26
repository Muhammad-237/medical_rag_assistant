"""
Configuration module for Medical RAG Assistant
"""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    """Configuration class for the Medical RAG Assistant"""
    
    # API Configuration
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
    
    # App Configuration
    APP_TITLE = "🏥 Medical RAG Assistant"
    APP_SUBTITLE = "AI-Powered Medical Information Assistant"
    MAX_TOKENS = 2048
    TEMPERATURE = 0.3
    
    # Vector Database Configuration
    VECTOR_DB_PERSIST_DIR = "./vector_db"
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    
    # File Upload Configuration
    MAX_FILE_SIZE_MB = 50
    ALLOWED_FILE_TYPES = ["pdf", "txt", "docx", "md"]
    
    # UI Configuration
    SIDEBAR_WIDTH = 300
    CHAT_HEIGHT = 600
    
    # Model Configuration
    MODEL_NAME = "gemini-2.0-flash-exp"
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    
    @classmethod
    def validate(cls):
        """Validate configuration"""
        if not cls.GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY is required. Please set it in the .env file.")
        
        return True