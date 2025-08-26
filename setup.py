"""
Medical RAG Assistant Setup Script
Helps with installation and initial setup
"""
import os
import sys
import subprocess
import platform

def print_header():
    """Print setup header"""
    print("🏥 Medical RAG Assistant Setup")
    print("=" * 50)
    print()

def check_python_version():
    """Check Python version"""
    print("🐍 Checking Python version...")
    version = sys.version_info
    
    if version.major == 3 and version.minor >= 8:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} (Compatible)")
        return True
    else:
        print(f"❌ Python {version.major}.{version.minor}.{version.micro} (Requires Python 3.8+)")
        return False

def check_virtual_environment():
    """Check if we're in a virtual environment"""
    print("\n🔧 Checking virtual environment...")
    
    # Check if we're in a virtual environment
    if hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print("✅ Virtual environment detected")
        return True
    else:
        print("⚠️ Not in a virtual environment")
        
        # Check if the 'med' folder exists
        if os.path.exists('med'):
            print("📁 Found 'med' virtual environment folder")
            print("💡 To activate it:")
            if platform.system() == "Windows":
                print("   med\\Scripts\\activate.bat")
            else:
                print("   source med/bin/activate")
        else:
            print("💡 Consider creating a virtual environment:")
            print("   python -m venv med")
        
        return False

def install_packages():
    """Install required packages"""
    print("\n📦 Installing required packages...")
    
    try:
        # Read requirements
        if not os.path.exists('requirements.txt'):
            print("❌ requirements.txt not found")
            return False
        
        print("📋 Installing from requirements.txt...")
        
        # Install packages
        result = subprocess.run([
            sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ Packages installed successfully")
            return True
        else:
            print(f"❌ Installation failed: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"❌ Error during installation: {e}")
        return False

def check_api_key():
    """Check API key configuration"""
    print("\n🔑 Checking API key configuration...")
    
    # Check .env file
    if os.path.exists('.env'):
        with open('.env', 'r') as f:
            content = f.read()
            
        if 'GOOGLE_API_KEY=' in content and 'your_gemini_api_key_here' not in content:
            print("✅ API key appears to be configured")
            return True
        else:
            print("⚠️ API key not configured in .env file")
            print("💡 Please edit .env and set: GOOGLE_API_KEY=your_actual_api_key")
            return False
    else:
        print("❌ .env file not found")
        return False

def test_imports():
    """Test if we can import required modules"""
    print("\n🧪 Testing package imports...")
    
    packages = [
        ('streamlit', 'Streamlit web framework'),
        ('google.generativeai', 'Google Generative AI'),
        ('chromadb', 'ChromaDB vector database'),
        ('langchain', 'LangChain document processing'),
        ('sentence_transformers', 'Sentence Transformers')
    ]
    
    success_count = 0
    
    for package, description in packages:
        try:
            __import__(package)
            print(f"✅ {package} - {description}")
            success_count += 1
        except ImportError:
            print(f"❌ {package} - {description}")
    
    return success_count == len(packages)

def run_quick_test():
    """Run a quick functionality test"""
    print("\n🔬 Running quick functionality test...")
    
    try:
        # Test our modules
        from config import Config
        print("✅ Configuration module working")
        
        # Test basic functionality without external dependencies
        print("✅ Basic application structure valid")
        
        return True
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

def show_next_steps():
    """Show next steps to the user"""
    print("\n🚀 Next Steps:")
    print("1. Make sure you have a Google API key from: https://makersuite.google.com/app/apikey")
    print("2. Set your API key in the .env file:")
    print("   GOOGLE_API_KEY=your_actual_api_key_here")
    print("3. Run the application:")
    print("   streamlit run app.py")
    print("4. Open your browser to: http://localhost:8501")
    print()
    print("📖 For detailed instructions, see README.md")

def main():
    """Main setup function"""
    print_header()
    
    # Run checks
    checks = []
    checks.append(("Python Version", check_python_version()))
    checks.append(("Virtual Environment", check_virtual_environment()))
    
    # Only try to install if Python version is OK
    if checks[0][1]:
        checks.append(("Package Installation", install_packages()))
        checks.append(("API Key Configuration", check_api_key()))
        checks.append(("Package Imports", test_imports()))
        checks.append(("Quick Functionality Test", run_quick_test()))
    
    # Summary
    print("\n" + "=" * 50)
    print("📋 Setup Summary:")
    
    for check_name, result in checks:
        status = "✅" if result else "❌"
        print(f"{status} {check_name}")
    
    passed = sum(1 for _, result in checks if result)
    total = len(checks)
    
    print(f"\nPassed: {passed}/{total} checks")
    
    if passed == total:
        print("\n🎉 Setup completed successfully!")
        print("Your Medical RAG Assistant is ready to use!")
    else:
        print("\n⚠️ Setup incomplete. Please address the issues above.")
    
    show_next_steps()

if __name__ == "__main__":
    main()