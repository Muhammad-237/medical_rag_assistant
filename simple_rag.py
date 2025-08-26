"""
Simple RAG System - Lightweight fallback implementation
Uses file-based storage instead of ChromaDB for better compatibility
"""
import os
import json
import pickle
from typing import List, Dict, Any, Tuple
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from config import Config


class SimpleVectorStore:
    """Simple file-based vector storage"""
    
    def __init__(self, persist_dir: str = "./simple_vector_db"):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(exist_ok=True)
        
        self.embeddings_file = self.persist_dir / "embeddings.pkl"
        self.documents_file = self.persist_dir / "documents.json"
        self.metadata_file = self.persist_dir / "metadata.json"
        
        self.embedding_model = SentenceTransformer(Config.EMBEDDING_MODEL)
        
        # Load existing data
        self.load_data()
    
    def load_data(self):
        """Load existing embeddings and documents"""
        try:
            if self.embeddings_file.exists():
                with open(self.embeddings_file, 'rb') as f:
                    self.embeddings = pickle.load(f)
            else:
                self.embeddings = []
            
            if self.documents_file.exists():
                with open(self.documents_file, 'r', encoding='utf-8') as f:
                    self.documents = json.load(f)
            else:
                self.documents = []
            
            if self.metadata_file.exists():
                with open(self.metadata_file, 'r', encoding='utf-8') as f:
                    self.metadata = json.load(f)
            else:
                self.metadata = []
                
        except Exception as e:
            print(f"Warning: Error loading data, starting fresh: {e}")
            self.embeddings = []
            self.documents = []
            self.metadata = []
    
    def save_data(self):
        """Save embeddings and documents to files"""
        try:
            with open(self.embeddings_file, 'wb') as f:
                pickle.dump(self.embeddings, f)
            
            with open(self.documents_file, 'w', encoding='utf-8') as f:
                json.dump(self.documents, f, ensure_ascii=False, indent=2)
            
            with open(self.metadata_file, 'w', encoding='utf-8') as f:
                json.dump(self.metadata, f, ensure_ascii=False, indent=2)
                
        except Exception as e:
            print(f"Error saving data: {e}")
    
    def add_documents(self, texts: List[str], metadatas: List[Dict] = None):
        """Add documents to the vector store"""
        try:
            if metadatas is None:
                metadatas = [{"source": "unknown"}] * len(texts)
            
            # Generate embeddings
            new_embeddings = self.embedding_model.encode(texts)
            
            # Add to storage
            for i, (text, metadata, embedding) in enumerate(zip(texts, metadatas, new_embeddings)):
                self.documents.append(text)
                self.metadata.append(metadata)
                self.embeddings.append(embedding.tolist())
            
            # Save to files
            self.save_data()
            
            return len(texts)
            
        except Exception as e:
            raise Exception(f"Error adding documents: {e}")
    
    def similarity_search(self, query: str, k: int = 5) -> List[Tuple[str, Dict, float]]:
        """Search for similar documents"""
        try:
            if not self.documents:
                return []
            
            # Generate query embedding
            query_embedding = self.embedding_model.encode([query])
            
            # Calculate similarities
            embeddings_array = np.array(self.embeddings)
            similarities = cosine_similarity(query_embedding, embeddings_array)[0]
            
            # Get top k results
            top_indices = np.argsort(similarities)[::-1][:k]
            
            results = []
            for idx in top_indices:
                results.append((
                    self.documents[idx],
                    self.metadata[idx],
                    float(similarities[idx])
                ))
            
            return results
            
        except Exception as e:
            print(f"Error in similarity search: {e}")
            return []
    
    def count(self) -> int:
        """Get the number of documents"""
        return len(self.documents)
    
    def clear(self):
        """Clear all documents"""
        try:
            self.documents = []
            self.metadata = []
            self.embeddings = []
            
            # Remove files
            for file_path in [self.embeddings_file, self.documents_file, self.metadata_file]:
                if file_path.exists():
                    file_path.unlink()
                    
            return True
        except Exception as e:
            print(f"Error clearing data: {e}")
            return False


class SimpleMedicalRAGSystem:
    """Simple RAG system using file-based storage"""
    
    def __init__(self):
        from rag_system import DocumentProcessor  # Import the existing processor
        self.document_processor = DocumentProcessor()
        self.vector_store = SimpleVectorStore()
    
    def add_document_from_file(self, file_path: str, file_type: str, source_name: str = None):
        """Add a document from file to the knowledge base"""
        try:
            # Process document
            documents = self.document_processor.load_document(file_path, file_type)
            
            # Prepare data for vector store
            texts = [doc.page_content for doc in documents]
            metadatas = []
            source = source_name or Path(file_path).name
            
            for i, doc in enumerate(documents):
                metadata = doc.metadata.copy()
                metadata["source"] = source
                metadata["chunk_id"] = i
                metadatas.append(metadata)
            
            # Add to vector store
            count = self.vector_store.add_documents(texts, metadatas)
            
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
            
            texts = [doc.page_content for doc in documents]
            metadatas = []
            
            for i, doc in enumerate(documents):
                metadata = doc.metadata.copy()
                metadata["source"] = source_name
                metadata["chunk_id"] = i
                metadatas.append(metadata)
            
            count = self.vector_store.add_documents(texts, metadatas)
            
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
    
    def retrieve_context(self, query: str, max_results: int = 5) -> Dict:
        """Retrieve relevant context for a query"""
        try:
            results = self.vector_store.similarity_search(query, k=max_results)
            
            context_parts = []
            sources = set()
            confidence_scores = []
            
            for doc, metadata, similarity in results:
                context_parts.append(doc)
                sources.add(metadata.get("source", "unknown"))
                confidence_scores.append(similarity)
            
            return {
                "context": "\n\n".join(context_parts),
                "sources": list(sources),
                "result_count": len(results),
                "confidence_scores": confidence_scores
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
            count = self.vector_store.count()
            return {
                "total_documents": count,
                "collection_name": "simple_vector_store",
                "status": "ready" if count > 0 else "empty"
            }
        except Exception as e:
            return {
                "total_documents": 0,
                "collection_name": "simple_vector_store",
                "status": "error",
                "error": str(e)
            }
    
    def clear_knowledge_base(self):
        """Clear the entire knowledge base"""
        try:
            success = self.vector_store.clear()
            if success:
                return {"success": True, "message": "Knowledge base cleared successfully"}
            else:
                return {"success": False, "message": "Error clearing knowledge base"}
        except Exception as e:
            return {"success": False, "message": f"Error clearing knowledge base: {str(e)}"}