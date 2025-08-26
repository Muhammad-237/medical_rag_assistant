"""
RAG System for Medical Document Processing and Retrieval
"""
import os
import tempfile
from typing import List, Optional
from pathlib import Path

# Disable ChromaDB telemetry to prevent errors
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"

import chromadb
from chromadb.config import Settings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain.schema import Document
from sentence_transformers import SentenceTransformer
import numpy as np

from config import Config


class DocumentProcessor:
    """Handles document loading and preprocessing"""
    
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
        )
    
    def load_document(self, file_path: str, file_type: str) -> List[Document]:
        """Load document based on file type"""
        try:
            documents = []
            
            if file_type.lower() == 'pdf':
                try:
                    loader = PyPDFLoader(file_path)
                    documents = loader.load()
                except Exception as pdf_error:
                    print(f"PDF loading error: {pdf_error}")
                    # Fallback: try to read as text
                    try:
                        with open(file_path, 'rb') as f:
                            content = f.read().decode('utf-8', errors='ignore')
                        documents = [Document(page_content=content, metadata={"source": file_path})]
                    except Exception as fallback_error:
                        raise Exception(f"Failed to load PDF: {pdf_error}. Fallback also failed: {fallback_error}")
                        
            elif file_type.lower() in ['txt', 'md']:
                try:
                    loader = TextLoader(file_path, encoding='utf-8')
                    documents = loader.load()
                except UnicodeDecodeError:
                    # Try different encodings
                    for encoding in ['latin-1', 'cp1252', 'iso-8859-1']:
                        try:
                            loader = TextLoader(file_path, encoding=encoding)
                            documents = loader.load()
                            break
                        except:
                            continue
                    if not documents:
                        raise Exception("Could not decode text file with any encoding")
                        
            elif file_type.lower() == 'docx':
                try:
                    loader = Docx2txtLoader(file_path)
                    documents = loader.load()
                except Exception as docx_error:
                    raise Exception(f"Failed to load DOCX file: {docx_error}")
            else:
                raise ValueError(f"Unsupported file type: {file_type}")
            
            if not documents:
                raise Exception("No content extracted from the document")
                
            return self.text_splitter.split_documents(documents)
        
        except Exception as e:
            raise Exception(f"Error loading document {file_path}: {str(e)}")
    
    def process_text(self, text: str) -> List[Document]:
        """Process raw text into chunks"""
        documents = [Document(page_content=text)]
        return self.text_splitter.split_documents(documents)


class VectorStore:
    """Manages vector storage and retrieval using ChromaDB"""
    
    def __init__(self):
        self.embedding_model = SentenceTransformer(Config.EMBEDDING_MODEL)
        
        # Create ChromaDB client with compatible settings
        try:
            # Ensure directory exists
            os.makedirs(Config.VECTOR_DB_PERSIST_DIR, exist_ok=True)
            
            self.client = chromadb.PersistentClient(
                path=Config.VECTOR_DB_PERSIST_DIR,
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True,
                    is_persistent=True
                )
            )
        except Exception as e:
            print(f"Warning: Error creating persistent client, using memory client: {e}")
            # Fallback to in-memory client
            self.client = chromadb.Client(Settings(
                anonymized_telemetry=False,
                allow_reset=True
            ))
        
        # Create or get collection
        try:
            self.collection = self.client.get_collection(name="medical_documents")
        except Exception:
            try:
                self.collection = self.client.create_collection(
                    name="medical_documents",
                    metadata={"hnsw:space": "cosine"}
                )
            except Exception as e:
                # If collection creation fails, try without metadata
                print(f"Warning: Creating collection without metadata: {e}")
                self.collection = self.client.create_collection(name="medical_documents")
    
    def add_documents(self, documents: List[Document], source: str = "unknown"):
        """Add documents to vector store"""
        try:
            texts = [doc.page_content for doc in documents]
            embeddings = self.embedding_model.encode(texts).tolist()
            
            # Generate unique IDs
            existing_count = self.collection.count()
            ids = [f"doc_{existing_count + i}" for i in range(len(documents))]
            
            # Prepare metadata
            metadatas = []
            for i, doc in enumerate(documents):
                metadata = doc.metadata.copy()
                metadata["source"] = source
                metadata["chunk_id"] = i
                metadatas.append(metadata)
            
            # Add to collection
            self.collection.add(
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
            
            return len(documents)
        
        except Exception as e:
            raise Exception(f"Error adding documents to vector store: {str(e)}")
    
    def similarity_search(self, query: str, k: int = 5) -> List[tuple]:
        """Search for similar documents"""
        try:
            query_embedding = self.embedding_model.encode([query]).tolist()
            
            results = self.collection.query(
                query_embeddings=query_embedding,
                n_results=k,
                include=["documents", "metadatas", "distances"]
            )
            
            # Format results
            formatted_results = []
            for i in range(len(results['documents'][0])):
                formatted_results.append((
                    results['documents'][0][i],
                    results['metadatas'][0][i],
                    results['distances'][0][i]
                ))
            
            return formatted_results
        
        except Exception as e:
            raise Exception(f"Error searching vector store: {str(e)}")
    
    def get_collection_info(self):
        """Get information about the collection"""
        return {
            "document_count": self.collection.count(),
            "collection_name": self.collection.name
        }
    
    def clear_collection(self):
        """Clear all documents from collection"""
        try:
            # Delete the existing collection
            self.client.delete_collection(name="medical_documents")
            # Create a new empty collection
            self.collection = self.client.create_collection(
                name="medical_documents",
                metadata={"hnsw:space": "cosine"}
            )
            return True
        except Exception as e:
            raise Exception(f"Error clearing collection: {str(e)}")


class MedicalRAGSystem:
    """Main RAG system combining document processing and vector storage"""
    
    def __init__(self):
        self.document_processor = DocumentProcessor()
        self.vector_store = VectorStore()
    
    def add_document_from_file(self, file_path: str, file_type: str, source_name: str = None):
        """Add a document from file to the knowledge base"""
        try:
            # Process document
            documents = self.document_processor.load_document(file_path, file_type)
            
            # Add to vector store
            source = source_name or Path(file_path).name
            count = self.vector_store.add_documents(documents, source)
            
            return {
                "success": True,
                "message": f"Successfully added {count} document chunks from {source}",
                "chunk_count": count
            }
        
        except Exception as e:
            return {
                "success": False,
                "message": f"Error processing document: {str(e)}",
                "chunk_count": 0
            }
    
    def add_text_content(self, text: str, source_name: str = "manual_input"):
        """Add text content directly to the knowledge base"""
        try:
            documents = self.document_processor.process_text(text)
            count = self.vector_store.add_documents(documents, source_name)
            
            return {
                "success": True,
                "message": f"Successfully added {count} text chunks",
                "chunk_count": count
            }
        
        except Exception as e:
            return {
                "success": False,
                "message": f"Error processing text: {str(e)}",
                "chunk_count": 0
            }
    
    def retrieve_context(self, query: str, max_results: int = 5) -> dict:
        """Retrieve relevant context for a query"""
        try:
            results = self.vector_store.similarity_search(query, k=max_results)
            
            context_parts = []
            sources = set()
            
            for doc, metadata, distance in results:
                context_parts.append(doc)
                sources.add(metadata.get("source", "unknown"))
            
            return {
                "context": "\n\n".join(context_parts),
                "sources": list(sources),
                "result_count": len(results),
                "confidence_scores": [1 - d for _, _, d in results]  # Convert distance to similarity
            }
        
        except Exception as e:
            return {
                "context": "",
                "sources": [],
                "result_count": 0,
                "error": str(e)
            }
    
    def get_knowledge_base_stats(self):
        """Get statistics about the knowledge base"""
        try:
            info = self.vector_store.get_collection_info()
            return {
                "total_documents": info["document_count"],
                "collection_name": info["collection_name"],
                "status": "ready" if info["document_count"] > 0 else "empty"
            }
        except Exception as e:
            return {
                "total_documents": 0,
                "collection_name": "unknown",
                "status": "error",
                "error": str(e)
            }
    
    def clear_knowledge_base(self):
        """Clear the entire knowledge base"""
        try:
            self.vector_store.clear_collection()
            return {"success": True, "message": "Knowledge base cleared successfully"}
        except Exception as e:
            return {"success": False, "message": f"Error clearing knowledge base: {str(e)}"}