"""
Quick Setup Guide for Medical RAG Assistant
Resolves common installation and upload issues
"""

print("🏥 Medical RAG Assistant - Quick Setup Guide")
print("=" * 50)

print("\n📦 Step 1: Install Required Packages")
print("Run these commands one by one:")
print("pip install streamlit")
print("pip install google-generativeai")
print("pip install sentence-transformers")
print("pip install chromadb==0.4.24")
print("pip install scikit-learn")
print("pip install langchain langchain-community")
print("pip install python-dotenv")
print("pip install PyPDF2 python-docx")

print("\n🔑 Step 2: Configure API Key")
print("1. Get your Gemini API key from: https://makersuite.google.com/app/apikey")
print("2. Edit the .env file in this directory")
print("3. Replace 'your_gemini_api_key_here' with your actual API key")

print("\n🚀 Step 3: Run the Application")
print("streamlit run app.py")

print("\n🛠️ Troubleshooting Document Upload Issues:")
print("The app now includes these fixes:")
print("✅ Disabled ChromaDB telemetry (prevents PostHog errors)")
print("✅ Fallback to simple file storage if ChromaDB fails")
print("✅ Better error handling for different file types")
print("✅ Improved UI feedback for failed uploads")

print("\n📚 Upload Tips:")
print("- Supported formats: PDF, TXT, DOCX, MD")
print("- If ChromaDB fails, the app uses simple file storage")
print("- Both storage methods provide the same functionality")
print("- Error messages will guide you if something goes wrong")

print("\n⚡ Quick Test:")
print("1. Start the app: streamlit run app.py")
print("2. Go to 'Knowledge Base' page")
print("3. Try uploading the included 'sample_medical_document.md'")
print("4. Go to 'Chat Assistant' and ask about hypertension")

print("\n🔧 If you still get errors:")
print("1. Make sure all packages are installed")
print("2. Check that your API key is correctly set")
print("3. The app will automatically use fallback storage if needed")
print("4. Check the Streamlit error messages for specific guidance")

print("\n📖 For complete instructions, see README.md")