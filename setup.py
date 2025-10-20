#!/usr/bin/env python3
"""
InsightPulse Setup Script
Run this script to set up your environment and test the application
"""

import os
import subprocess
import sys

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} is compatible")
    return True

def setup_environment():
    """Set up the Python environment"""
    print("🚀 Setting up InsightPulse...")
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Create virtual environment
    if not os.path.exists("venv"):
        if not run_command("python -m venv venv", "Creating virtual environment"):
            return False
    else:
        print("✅ Virtual environment already exists")
    
    # Determine activation script path
    if os.name == 'nt':  # Windows
        activate_script = "venv\\Scripts\\activate"
        pip_command = "venv\\Scripts\\pip"
    else:  # Unix/Linux/macOS
        activate_script = "venv/bin/activate"
        pip_command = "venv/bin/pip"
    
    # Install dependencies
    if not run_command(f"{pip_command} install -r requirements.txt", "Installing dependencies"):
        return False
    
    # Check if .env exists
    if not os.path.exists(".env"):
        print("⚠️  .env file not found. Please create it with your OpenAI API key:")
        print("   OPENAI_API_KEY=your_openai_api_key_here")
        return False
    
    print("✅ Environment setup complete!")
    return True

def test_application():
    """Test if the application can start"""
    print("\n🧪 Testing application...")
    
    # Check if all required files exist
    required_files = ["app.py", "utils.py", "summarizer_prompt.py", "requirements.txt", "sample_feedback.csv"]
    for file in required_files:
        if not os.path.exists(file):
            print(f"❌ Required file {file} not found")
            return False
        print(f"✅ {file} found")
    
    # Try to import required modules
    try:
        import streamlit
        import pandas
        import openai
        import sklearn
        import plotly
        print("✅ All required modules can be imported")
    except ImportError as e:
        print(f"❌ Missing module: {e}")
        return False
    
    print("✅ Application test passed!")
    return True

def main():
    """Main setup function"""
    print("📊 InsightPulse Setup Script")
    print("=" * 50)
    
    # Setup environment
    if not setup_environment():
        print("\n❌ Setup failed. Please check the errors above.")
        return False
    
    # Test application
    if not test_application():
        print("\n❌ Application test failed. Please check the errors above.")
        return False
    
    print("\n🎉 Setup complete! You can now run the application:")
    print("\nTo start the app:")
    if os.name == 'nt':  # Windows
        print("   venv\\Scripts\\activate")
    else:  # Unix/Linux/macOS
        print("   source venv/bin/activate")
    print("   streamlit run app.py")
    
    print("\n📋 Next steps:")
    print("1. Make sure your OpenAI API key is set in .env")
    print("2. Run: streamlit run app.py")
    print("3. Upload sample_feedback.csv to test")
    print("4. Check out DEMO_SCRIPT.md for interview preparation")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
