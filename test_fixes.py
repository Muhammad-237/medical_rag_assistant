"""
Test script to verify the fixes for the Medical RAG Assistant
"""
import os
import sys

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test that all imports work correctly"""
    print("🧪 Testing imports...")
    
    try:
        from config import Config
        print("✅ Config module imported successfully")
        
        from rag_system import MedicalRAGSystem, DocumentProcessor, VectorStore
        print("✅ RAG system modules imported successfully")
        
        from llm_integration import GeminiLLM
        print("✅ LLM integration module imported successfully")
        
        return True
    except Exception as e:
        print(f"❌ Import error: {e}")
        return False

def test_config():
    """Test configuration loading"""
    print("\n🔧 Testing configuration...")
    
    try:
        from config import Config
        
        # Test basic config attributes
        print(f"App Title: {Config.APP_TITLE}")
        print(f"Model Name: {Config.MODEL_NAME}")
        print(f"Max Tokens: {Config.MAX_TOKENS}")
        
        # Test API key check without revealing the key
        if hasattr(Config, 'GOOGLE_API_KEY'):
            if Config.GOOGLE_API_KEY and Config.GOOGLE_API_KEY != "your_gemini_api_key_here":
                print("✅ API key is configured")
            else:
                print("⚠️ API key needs to be set in .env file")
        
        return True
    except Exception as e:
        print(f"❌ Config error: {e}")
        return False

def test_rag_system_initialization():
    """Test RAG system can be initialized without errors"""
    print("\n📚 Testing RAG system initialization...")
    
    try:
        from rag_system import DocumentProcessor
        
        # Test document processor (lightest component)
        processor = DocumentProcessor()
        print("✅ Document processor initialized successfully")
        
        # Test text processing
        sample_text = "This is a test medical document about hypertension."
        documents = processor.process_text(sample_text)
        print(f"✅ Text processing works - created {len(documents)} chunks")
        
        return True
    except Exception as e:
        print(f"❌ RAG system error: {e}")
        return False

def test_app_structure():
    """Test that the main app file has proper structure"""
    print("\n🎨 Testing app structure...")
    
    try:
        # Read the app file and check for key functions
        with open("app.py", 'r', encoding='utf-8') as f:
            content = f.read()
        
        required_functions = [
            "def initialize_systems(",
            "def chat_page(",
            "def knowledge_base_page(",
            "def statistics_page(",
            "def render_sidebar(",
            "def main("
        ]
        
        for func in required_functions:
            if func in content:
                print(f"✅ Found: {func}")
            else:
                print(f"❌ Missing: {func}")
                return False
        
        # Check for proper null checks
        if "st.session_state.get('rag_system') is None" in content:
            print("✅ Null checks implemented")
        else:
            print("❌ Missing null checks")
            return False
        
        return True
    except Exception as e:
        print(f"❌ App structure error: {e}")
        return False

def main():
    """Run all tests"""
    print("🏥 Medical RAG Assistant - Fix Verification")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_imports),
        ("Configuration Test", test_config),
        ("RAG System Test", test_rag_system_initialization),
        ("App Structure Test", test_app_structure)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n🔍 Running {test_name}...")
        result = test_func()
        results.append((test_name, result))
    
    # Summary
    print("\n" + "=" * 50)
    print("📋 Test Summary:")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅" if result else "❌"
        print(f"{status} {test_name}")
    
    print(f"\nPassed: {passed}/{total} tests")
    
    if passed == total:
        print("\n🎉 All tests passed! The fixes should work correctly.")
        print("\n🚀 You can now run the app with: streamlit run app.py")
    else:
        print("\n⚠️ Some issues remain. Please check the errors above.")
    
    print("\n💡 Key fixes implemented:")
    print("- Fixed deprecated LangChain imports")
    print("- Added null checks for session state")
    print("- Improved error handling in initialization")
    print("- Better error messages for troubleshooting")

if __name__ == "__main__":
    main()