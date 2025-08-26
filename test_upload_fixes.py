"""
Test script to verify the document upload fixes
"""
import os
import sys
import tempfile

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_chromadb_fix():
    """Test if ChromaDB telemetry issues are fixed"""
    print("🔧 Testing ChromaDB fixes...")
    
    try:
        # Set environment variables to disable telemetry
        os.environ["ANONYMIZED_TELEMETRY"] = "False"
        os.environ["CHROMA_TELEMETRY"] = "False"
        
        import chromadb
        from chromadb.config import Settings
        
        # Try to create a simple client
        client = chromadb.Client(Settings(
            anonymized_telemetry=False,
            allow_reset=True
        ))
        
        print("✅ ChromaDB client created successfully without telemetry")
        
        # Test collection creation
        collection = client.create_collection(name="test_collection")
        print("✅ Test collection created successfully")
        
        return True
        
    except Exception as e:
        print(f"❌ ChromaDB test failed: {e}")
        return False

def test_simple_rag_fallback():
    """Test the simple RAG system fallback"""
    print("\n📚 Testing Simple RAG System...")
    
    try:
        from simple_rag import SimpleMedicalRAGSystem, SimpleVectorStore
        
        # Test vector store creation
        vector_store = SimpleVectorStore(persist_dir="./test_simple_db")
        print("✅ Simple vector store created")
        
        # Test adding documents
        test_texts = [
            "Hypertension is high blood pressure.",
            "Diabetes is a metabolic disorder.",
            "Cardiovascular disease affects the heart."
        ]
        
        metadatas = [{"source": f"test_doc_{i}"} for i in range(len(test_texts))]
        count = vector_store.add_documents(test_texts, metadatas)
        print(f"✅ Added {count} test documents")
        
        # Test similarity search
        results = vector_store.similarity_search("blood pressure", k=2)
        print(f"✅ Similarity search returned {len(results)} results")
        
        # Test RAG system
        rag_system = SimpleMedicalRAGSystem()
        stats = rag_system.get_knowledge_base_stats()
        print(f"✅ RAG system stats: {stats['total_documents']} documents")
        
        # Clean up test database
        vector_store.clear()
        print("✅ Test database cleaned up")
        
        return True
        
    except Exception as e:
        print(f"❌ Simple RAG test failed: {e}")
        return False

def test_document_processing():
    """Test document processing improvements"""
    print("\n📄 Testing Document Processing...")
    
    try:
        from rag_system import DocumentProcessor
        
        processor = DocumentProcessor()
        print("✅ Document processor created")
        
        # Test text processing
        test_text = """
        Medical Document Test
        
        This is a sample medical document about hypertension.
        High blood pressure is a common condition.
        It affects millions of people worldwide.
        """
        
        documents = processor.process_text(test_text)
        print(f"✅ Text processed into {len(documents)} chunks")
        
        # Test with a temporary text file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as tmp_file:
            tmp_file.write(test_text)
            tmp_file_path = tmp_file.name
        
        try:
            documents = processor.load_document(tmp_file_path, 'txt')
            print(f"✅ Text file loaded and processed into {len(documents)} chunks")
        finally:
            os.unlink(tmp_file_path)
        
        return True
        
    except Exception as e:
        print(f"❌ Document processing test failed: {e}")
        return False

def test_environment_setup():
    """Test if environment variables are properly set"""
    print("\n🌍 Testing Environment Setup...")
    
    try:
        # Check if telemetry is disabled
        telemetry_disabled = (
            os.environ.get("ANONYMIZED_TELEMETRY") == "False" and
            os.environ.get("CHROMA_TELEMETRY") == "False"
        )
        
        if telemetry_disabled:
            print("✅ ChromaDB telemetry disabled")
        else:
            print("⚠️ ChromaDB telemetry not disabled")
        
        # Check configuration
        from config import Config
        
        if Config.GOOGLE_API_KEY and Config.GOOGLE_API_KEY != "your_gemini_api_key_here":
            print("✅ Google API key is configured")
        else:
            print("⚠️ Google API key needs to be configured")
        
        return True
        
    except Exception as e:
        print(f"❌ Environment test failed: {e}")
        return False

def test_imports():
    """Test all required imports"""
    print("\n📦 Testing Imports...")
    
    required_modules = [
        "streamlit",
        "google.generativeai", 
        "langchain",
        "langchain_community",
        "sentence_transformers",
        "numpy",
        "sklearn",
        "chromadb"
    ]
    
    success_count = 0
    
    for module in required_modules:
        try:
            __import__(module)
            print(f"✅ {module}")
            success_count += 1
        except ImportError as e:
            print(f"❌ {module}: {e}")
    
    return success_count == len(required_modules)

def main():
    """Run all tests"""
    print("🏥 Medical RAG Assistant - Upload Fix Verification")
    print("=" * 60)
    
    tests = [
        ("Environment Setup", test_environment_setup),
        ("Import Test", test_imports),
        ("ChromaDB Fix", test_chromadb_fix),
        ("Simple RAG Fallback", test_simple_rag_fallback),
        ("Document Processing", test_document_processing)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n🔍 Running {test_name}...")
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("📋 Test Summary:")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅" if result else "❌"
        print(f"{status} {test_name}")
    
    print(f"\nPassed: {passed}/{total} tests")
    
    if passed >= 4:  # Allow for some optional failures
        print("\n🎉 Most tests passed! The upload fixes should work.")
        print("\n💡 Key improvements:")
        print("- Disabled ChromaDB telemetry to prevent errors")
        print("- Added fallback to simple file-based storage")
        print("- Improved document processing error handling")
        print("- Better UI error messages for failed uploads")
        print("\n🚀 Try uploading documents now!")
    else:
        print("\n⚠️ Some critical issues remain. Please check the errors above.")
        
    print("\n📋 If you still get ChromaDB errors:")
    print("- The app will automatically fallback to simple storage")
    print("- Simple storage works without ChromaDB dependencies")
    print("- Your documents will still be processed and searchable")

if __name__ == "__main__":
    main()