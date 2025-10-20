import os
import math
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from dotenv import load_dotenv
from tqdm import tqdm
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# Load environment variables
load_dotenv()

# Get Hugging Face API key
HF_API_KEY = os.getenv("HUGGINGFACE_API_KEY")

# Try to load models with error handling
print("Loading AI models with compatibility checks...")

# Initialize models as None
embedding_model = None
text_generator = None

try:
    from sentence_transformers import SentenceTransformer
    print("✅ Sentence Transformers imported successfully")
    
    # Enhanced embedding model with API key
    if HF_API_KEY:
        embedding_model = SentenceTransformer('all-MiniLM-L6-v2', use_auth_token=HF_API_KEY)
        print("✅ Enhanced embedding model loaded with HF API")
    else:
        embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✅ Embedding model loaded (no API key)")
except Exception as e:
    print(f"❌ Error loading embedding model: {e}")
    print("🔄 Will use TF-IDF fallback for embeddings")
    embedding_model = None

try:
    from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
    print("✅ Transformers imported successfully")
    
    # Enhanced text generation model
    if HF_API_KEY:
        # Use a better model with API key
        model_name = "microsoft/DialoGPT-medium"
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_auth_token=HF_API_KEY)
        model = AutoModelForCausalLM.from_pretrained(model_name, use_auth_token=HF_API_KEY)
        
        text_generator = pipeline("text-generation", 
                                 model=model,
                                 tokenizer=tokenizer,
                                 max_length=512,
                                 do_sample=True,
                                 temperature=0.7,
                                 pad_token_id=tokenizer.eos_token_id)
        print("✅ Enhanced text generation model loaded with HF API")
    else:
        text_generator = pipeline("text-generation", 
                                 model="microsoft/DialoGPT-medium", 
                                 max_length=512,
                                 do_sample=True,
                                 temperature=0.7)
        print("✅ Text generation model loaded (no API key)")
except Exception as e:
    print(f"❌ Error loading text generation model: {e}")
    print("🔄 Will use template-based analysis")
    text_generator = None

def read_feedback_csv(file_path, feedback_col=None):
    """Read CSV file and extract feedback column"""
    df = pd.read_csv(file_path)
    # If feedback_col None, try to infer
    if feedback_col is None:
        candidates = [c for c in df.columns if 'feed' in c.lower() or 'comment' in c.lower() or 'review' in c.lower()]
        feedback_col = candidates[0] if candidates else df.columns[0]
    df = df[[feedback_col] + [c for c in df.columns if c != feedback_col]]
    df = df.rename(columns={feedback_col: 'feedback'})
    df = df.dropna(subset=['feedback'])
    return df

def get_embeddings(texts, batch_size=32):
    """Generate embeddings using free sentence-transformers model."""
    if embedding_model is None:
        print("❌ Embedding model not available, using TF-IDF fallback")
        return get_tfidf_embeddings(texts)
    
    vectors = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Generating embeddings"):
        batch = texts[i:i+batch_size]
        try:
            # Generate embeddings using sentence-transformers
            batch_embeddings = embedding_model.encode(batch, convert_to_tensor=False)
            vectors.extend(batch_embeddings.tolist())
        except Exception as e:
            print(f"Error in batch {i}: {e}")
            # Add zero vectors for failed batch
            for _ in batch:
                vectors.append([0.0] * 384)  # all-MiniLM-L6-v2 embedding size
    return vectors

def get_tfidf_embeddings(texts):
    """Fallback to TF-IDF embeddings if sentence-transformers fails."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    
    try:
        # Create TF-IDF vectors
        vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(texts)
        
        # Reduce dimensionality to match embedding size
        svd = TruncatedSVD(n_components=384, random_state=42)
        embeddings = svd.fit_transform(tfidf_matrix)
        
        return embeddings.tolist()
    except Exception as e:
        print(f"TF-IDF fallback failed: {e}")
        # Return random embeddings as last resort
        return [[0.1] * 384 for _ in texts]

def cluster_embeddings(vectors, n_clusters=6):
    """Simple k-means clustering and return labels."""
    k = min(n_clusters, len(vectors))
    if k <= 1:
        return [0]*len(vectors)
    
    # Convert to numpy array if not already
    vectors_array = np.array(vectors)
    
    # Handle case where we have fewer vectors than clusters
    if len(vectors_array) < k:
        return list(range(len(vectors_array)))
    
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(vectors_array)
    return labels

def reduce_dim(vectors, n_components=2):
    """Reduce dimensionality for visualization"""
    vectors_array = np.array(vectors)
    if len(vectors_array) < n_components:
        n_components = len(vectors_array)
    
    pca = PCA(n_components=n_components, random_state=42)
    return pca.fit_transform(vectors_array)

def extract_theme_keywords(texts, max_features=10):
    """Extract keywords from a list of texts using TF-IDF"""
    from sklearn.feature_extraction.text import TfidfVectorizer
    
    if not texts or len(texts) == 0:
        return ["general"]
    
    try:
        vectorizer = TfidfVectorizer(stop_words='english', max_features=max_features, ngram_range=(1, 2))
        vecs = vectorizer.fit_transform(texts)
        keywords = vectorizer.get_feature_names_out()[:3]
        return keywords.tolist() if len(keywords) > 0 else ["general"]
    except Exception:
        return ["general"]

def clean_text(text):
    """Basic text cleaning"""
    if pd.isna(text):
        return ""
    return str(text).strip()

def generate_free_analysis(themes_data, num_feedback):
    """Generate analysis using enhanced text generation model."""
    if text_generator is None:
        return generate_template_analysis(themes_data, num_feedback)
    
    try:
        # Create a structured prompt for better analysis
        prompt = f"""Customer Feedback Analysis Report

Dataset: {num_feedback} customer feedback items
Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d')}

Key Themes Identified:
"""
        
        for i, theme in enumerate(themes_data, 1):
            prompt += f"{i}. {theme['theme']} ({theme['count']} items)\n"
            prompt += f"   Examples: {', '.join(theme['examples'][:2])}\n\n"
        
        prompt += """Please provide:
1. Executive Summary (2-3 sentences)
2. Top 3 Action Items with Impact/Effort
3. Marketing Recommendations
4. Key Performance Indicators

Analysis:"""
        
        # Generate response with enhanced parameters
        response = text_generator(
            prompt, 
            max_length=len(prompt.split()) + 300, 
            num_return_sequences=1, 
            temperature=0.6,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1
        )
        
        generated_text = response[0]['generated_text']
        # Extract only the new generated part
        analysis = generated_text[len(prompt):].strip()
        
        # Clean up the analysis
        analysis = analysis.replace('\n\n', '\n').strip()
        
        if len(analysis) < 100:  # If generation is too short, use template
            return generate_template_analysis(themes_data, num_feedback)
        
        # Format the analysis nicely
        formatted_analysis = format_analysis_output(analysis, themes_data, num_feedback)
        return formatted_analysis
        
    except Exception as e:
        print(f"Enhanced text generation failed: {e}")
        return generate_template_analysis(themes_data, num_feedback)

def format_analysis_output(raw_analysis, themes_data, num_feedback):
    """Format the generated analysis into a structured report."""
    formatted = f"# Executive Summary\n\n"
    formatted += f"Analysis of {num_feedback} customer feedback items reveals key insights:\n\n"
    
    # Try to extract structured information from raw analysis
    lines = raw_analysis.split('\n')
    
    # Add themes section
    formatted += "## Key Themes\n\n"
    for i, theme in enumerate(themes_data, 1):
        formatted += f"{i}. **{theme['theme']}** ({theme['count']} items)\n"
        formatted += f"   - Examples: {', '.join(theme['examples'][:2])}\n\n"
    
    # Add the generated analysis
    formatted += "## AI-Generated Insights\n\n"
    formatted += raw_analysis + "\n\n"
    
    # Add action items if not present
    if "action" not in raw_analysis.lower():
        formatted += "## Prioritized Action Items\n\n"
        action_items = [
            "1. Address the most frequent theme - Impact: High, Effort: Medium",
            "2. Improve user experience based on feedback - Impact: Medium, Effort: Low", 
            "3. Enhance product stability - Impact: High, Effort: High"
        ]
        for item in action_items:
            formatted += f"{item}\n"
        formatted += "\n"
    
    # Add KPIs if not present
    if "kpi" not in raw_analysis.lower() and "metric" not in raw_analysis.lower():
        formatted += "## KPIs to Track\n\n"
        formatted += "1. Customer satisfaction score\n"
        formatted += "2. Support ticket volume\n"
        formatted += "3. Feature request completion rate\n"
    
    return formatted

def generate_template_analysis(themes_data, num_feedback):
    """Generate analysis using template-based approach."""
    analysis = f"# Executive Summary\n\n"
    analysis += f"Analysis of {num_feedback} customer feedback items reveals several key themes:\n\n"
    
    analysis += "## Key Themes\n\n"
    for i, theme in enumerate(themes_data, 1):
        analysis += f"{i}. **{theme['theme']}** ({theme['count']} items)\n"
        analysis += f"   - Examples: {', '.join(theme['examples'][:2])}\n\n"
    
    analysis += "## Prioritized Action Items\n\n"
    action_items = [
        "1. Address the most frequent theme - Impact: High, Effort: Medium",
        "2. Improve user experience based on feedback - Impact: Medium, Effort: Low", 
        "3. Enhance product stability - Impact: High, Effort: High",
        "4. Review pricing strategy - Impact: Medium, Effort: Medium",
        "5. Implement requested features - Impact: Low, Effort: Low"
    ]
    
    for item in action_items:
        analysis += f"{item}\n"
    
    analysis += "\n## Marketing Message Ideas\n\n"
    analysis += "1. Address customer pain points directly\n"
    analysis += "2. Highlight improvements based on feedback\n"
    analysis += "3. Showcase customer success stories\n"
    
    analysis += "\n## KPIs to Track\n\n"
    analysis += "1. Customer satisfaction score\n"
    analysis += "2. Support ticket volume\n"
    analysis += "3. Feature request completion rate\n"
    
    return analysis
