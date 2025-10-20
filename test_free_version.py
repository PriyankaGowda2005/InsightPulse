#!/usr/bin/env python3
"""
Test script for InsightPulse free version
This script tests if all free models can be loaded and work correctly
"""

import sys
import os

def test_imports():
    """Test if all required packages can be imported"""
    print("🧪 Testing package imports...")
    
    try:
        import streamlit
        print("✅ Streamlit imported")
    except ImportError as e:
        print(f"❌ Streamlit import failed: {e}")
        return False
    
    try:
        import pandas
        print("✅ Pandas imported")
    except ImportError as e:
        print(f"❌ Pandas import failed: {e}")
        return False
    
    try:
        import sklearn
        print("✅ Scikit-learn imported")
    except ImportError as e:
        print(f"❌ Scikit-learn import failed: {e}")
        return False
    
    try:
        import numpy
        print("✅ NumPy imported")
    except ImportError as e:
        print(f"❌ NumPy import failed: {e}")
        return False
    
    try:
        import plotly
        print("✅ Plotly imported")
    except ImportError as e:
        print(f"❌ Plotly import failed: {e}")
        return False
    
    return True

def test_huggingface_api():
    """Test Hugging Face API key and enhanced models"""
    print("\n🤗 Testing Hugging Face API integration...")
    
    try:
        from dotenv import load_dotenv
        import os
        load_dotenv()
        
        hf_key = os.getenv("HUGGINGFACE_API_KEY")
        if hf_key:
            print(f"✅ Hugging Face API key found: {hf_key[:10]}...")
            
            # Test API key validity
            try:
                from huggingface_hub import HfApi
                api = HfApi(token=hf_key)
                user_info = api.whoami()
                print(f"✅ API key valid - User: {user_info['name']}")
                return True
            except Exception as e:
                print(f"❌ API key invalid: {e}")
                return False
        else:
            print("⚠️  No Hugging Face API key found (optional)")
            print("   App will work with free models")
            return True
            
    except Exception as e:
        print(f"❌ Hugging Face API test failed: {e}")
        return False

def test_free_models():
    """Test if free models can be loaded"""
    print("\n🤖 Testing free AI models...")
    
    # Test sentence transformers
    try:
        from sentence_transformers import SentenceTransformer
        print("✅ Sentence Transformers imported")
        
        # Try to load a small model
        print("📥 Loading embedding model...")
        model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✅ Embedding model loaded successfully")
        
        # Test embedding generation
        test_text = ["This is a test feedback"]
        embeddings = model.encode(test_text)
        print(f"✅ Generated embeddings: shape {embeddings.shape}")
        
    except Exception as e:
        print(f"❌ Sentence Transformers failed: {e}")
        return False
    
    # Test VADER sentiment
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        analyzer = SentimentIntensityAnalyzer()
        print("✅ VADER Sentiment imported")
        
        # Test sentiment analysis
        test_text = "This is great!"
        scores = analyzer.polarity_scores(test_text)
        print(f"✅ Sentiment analysis works: {scores}")
        
    except Exception as e:
        print(f"❌ VADER Sentiment failed: {e}")
        return False
    
    # Test TextBlob
    try:
        from textblob import TextBlob
        blob = TextBlob("This is a test")
        print("✅ TextBlob imported and working")
    except Exception as e:
        print(f"❌ TextBlob failed: {e}")
        return False
    
    return True

def test_app_imports():
    """Test if the app modules can be imported"""
    print("\n📱 Testing app modules...")
    
    try:
        from utils import get_embeddings, cluster_embeddings, generate_free_analysis
        print("✅ Utils module imported")
    except Exception as e:
        print(f"❌ Utils import failed: {e}")
        return False
    
    try:
        from summarizer_prompt import build_summary_prompt
        print("✅ Prompts module imported")
    except Exception as e:
        print(f"❌ Prompts import failed: {e}")
        return False
    
    return True

def main():
    """Main test function"""
    print("🚀 InsightPulse Free Version Test")
    print("=" * 50)
    
    # Test imports
    if not test_imports():
        print("\n❌ Basic imports failed. Please install requirements:")
        print("pip install -r requirements.txt")
        return False
    
    # Test Hugging Face API
    if not test_huggingface_api():
        print("\n❌ Hugging Face API test failed. Continuing with free models...")
    
    # Test free models
    if not test_free_models():
        print("\n❌ Free models failed. This might be due to:")
        print("- Missing dependencies")
        print("- Network issues (models download on first use)")
        print("- Insufficient disk space")
        return False
    
    # Test app modules
    if not test_app_imports():
        print("\n❌ App modules failed. Check file structure.")
        return False
    
    print("\n🎉 All tests passed! InsightPulse free version is ready to use.")
    print("\nNext steps:")
    print("1. Run: streamlit run app.py")
    print("2. Upload sample_feedback.csv")
    print("3. Click 'Analyze Feedback'")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
