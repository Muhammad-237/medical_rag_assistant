"""
Gemini 2.5 Flash API Integration for Medical RAG Assistant
"""
import google.generativeai as genai
from typing import Optional, Dict, Any
import logging

from config import Config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GeminiLLM:
    """Gemini 2.5 Flash API integration for medical responses"""
    
    def __init__(self):
        """Initialize Gemini client"""
        try:
            if not Config.GOOGLE_API_KEY:
                raise ValueError("Google API key not found. Please set GOOGLE_API_KEY in .env file.")
            
            genai.configure(api_key=Config.GOOGLE_API_KEY)
            
            # Configure the model
            self.generation_config = {
                "temperature": Config.TEMPERATURE,
                "top_p": 0.95,
                "top_k": 40,
                "max_output_tokens": Config.MAX_TOKENS,
            }
            
            # Safety settings for medical content
            self.safety_settings = [
                {
                    "category": "HARM_CATEGORY_HARASSMENT",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE"
                },
                {
                    "category": "HARM_CATEGORY_HATE_SPEECH",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE"
                },
                {
                    "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE"
                },
                {
                    "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE"
                }
            ]
            
            # Initialize the model
            self.model = genai.GenerativeModel(
                model_name=Config.MODEL_NAME,
                generation_config=self.generation_config,
                safety_settings=self.safety_settings
            )
            
            logger.info("Gemini LLM initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing Gemini LLM: {str(e)}")
            raise
    
    def create_medical_prompt(self, query: str, context: str = "", chat_history: list = None) -> str:
        """Create a medical-focused prompt for the LLM"""
        
        system_prompt = """You are a Medical RAG Assistant, an AI-powered healthcare information system. Your role is to provide accurate, helpful, and evidence-based medical information while maintaining appropriate medical disclaimers.

IMPORTANT GUIDELINES:
1. Always provide a medical disclaimer that you are an AI assistant and not a replacement for professional medical advice
2. Encourage users to consult healthcare professionals for serious concerns
3. Be accurate and evidence-based in your responses
4. Use clear, understandable language while maintaining medical accuracy
5. If you're uncertain about something, acknowledge it clearly
6. Focus on educational and informational content
7. Do not provide specific diagnoses or treatment recommendations
8. Always cite relevant sources when available

RESPONSE STRUCTURE:
- Provide a clear, informative answer based on the context
- Include relevant medical information
- Add appropriate disclaimers
- Suggest consulting healthcare professionals when appropriate"""

        # Add chat history context if available
        history_context = ""
        if chat_history:
            recent_history = chat_history[-3:]  # Last 3 exchanges
            history_parts = []
            for msg in recent_history:
                role = "User" if msg["is_user"] else "Assistant"
                history_parts.append(f"{role}: {msg['message'][:200]}...")
            history_context = f"\n\nRecent conversation context:\n{chr(10).join(history_parts)}"
        
        # Build the complete prompt
        if context.strip():
            prompt = f"""{system_prompt}

RELEVANT MEDICAL INFORMATION FROM KNOWLEDGE BASE:
{context}

{history_context}

USER QUESTION: {query}

Please provide a comprehensive, medically accurate response based on the provided context and following the guidelines above."""
        else:
            prompt = f"""{system_prompt}

{history_context}

USER QUESTION: {query}

Note: No specific context was found in the knowledge base. Please provide a general medical information response while following the guidelines above and recommending consulting healthcare professionals for specific medical concerns."""
        
        return prompt
    
    def generate_response(self, query: str, context: str = "", chat_history: list = None) -> Dict[str, Any]:
        """Generate a medical response using Gemini"""
        try:
            # Create the prompt
            prompt = self.create_medical_prompt(query, context, chat_history)
            
            # Generate response
            response = self.model.generate_content(prompt)
            
            # Check if response was blocked
            if response.prompt_feedback:
                if hasattr(response.prompt_feedback, 'block_reason'):
                    return {
                        "success": False,
                        "response": "I apologize, but I cannot provide a response to this query due to safety guidelines. Please rephrase your question or consult a healthcare professional directly.",
                        "error": "Content blocked by safety filters"
                    }
            
            # Extract the response text
            if response.candidates and len(response.candidates) > 0:
                response_text = response.candidates[0].content.parts[0].text
                
                # Add medical disclaimer if not already present
                if "disclaimer" not in response_text.lower() and "not a substitute" not in response_text.lower():
                    response_text += "\n\n⚠️ **Medical Disclaimer**: This information is for educational purposes only and is not a substitute for professional medical advice, diagnosis, or treatment. Always consult your healthcare provider for medical concerns."
                
                return {
                    "success": True,
                    "response": response_text,
                    "model_used": Config.MODEL_NAME,
                    "token_count": len(response_text.split())
                }
            else:
                return {
                    "success": False,
                    "response": "I apologize, but I wasn't able to generate a response. Please try rephrasing your question.",
                    "error": "No response generated"
                }
                
        except Exception as e:
            logger.error(f"Error generating response: {str(e)}")
            return {
                "success": False,
                "response": "I apologize, but I encountered an error while processing your request. Please try again or consult a healthcare professional for immediate medical concerns.",
                "error": str(e)
            }
    
    def generate_document_summary(self, document_content: str, document_name: str = "document") -> Dict[str, Any]:
        """Generate a summary of a medical document"""
        try:
            prompt = f"""Please provide a comprehensive summary of the following medical document titled "{document_name}".

DOCUMENT CONTENT:
{document_content[:4000]}  # Limit content to avoid token limits

Please provide:
1. Main topics covered
2. Key medical concepts
3. Important findings or recommendations
4. Target audience (if apparent)
5. Overall significance

Keep the summary clear, accurate, and professionally focused."""

            response = self.model.generate_content(prompt)
            
            if response.candidates and len(response.candidates) > 0:
                summary_text = response.candidates[0].content.parts[0].text
                return {
                    "success": True,
                    "summary": summary_text,
                    "document_name": document_name
                }
            else:
                return {
                    "success": False,
                    "summary": f"Unable to generate summary for {document_name}",
                    "error": "No response generated"
                }
                
        except Exception as e:
            logger.error(f"Error generating document summary: {str(e)}")
            return {
                "success": False,
                "summary": f"Error generating summary for {document_name}",
                "error": str(e)
            }
    
    def check_connection(self) -> bool:
        """Check if the Gemini API connection is working"""
        try:
            # Simple test query
            test_response = self.model.generate_content("Hello, this is a connection test.")
            return test_response.candidates and len(test_response.candidates) > 0
        except Exception as e:
            logger.error(f"Connection check failed: {str(e)}")
            return False