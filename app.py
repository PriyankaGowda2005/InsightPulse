import streamlit as st
import pandas as pd
import os
import plotly.express as px
import plotly.graph_objects as go
from dotenv import load_dotenv
from summarizer_prompt import build_summary_prompt, build_sentiment_prompt, build_theme_analysis_prompt
from utils import read_feedback_csv, get_embeddings, cluster_embeddings, extract_theme_keywords, clean_text, generate_free_analysis
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import io
from datetime import datetime
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Load environment variables
load_dotenv()

# Initialize free sentiment analyzer
vader_analyzer = SentimentIntensityAnalyzer()

# Page configuration
st.set_page_config(
    page_title="InsightPulse - Customer Insight Summarizer", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .theme-box {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #e0e0e0;
        margin: 0.5rem 0;
    }
    .action-item {
        background-color: #f8f9fa;
        padding: 0.8rem;
        border-radius: 0.3rem;
        border-left: 3px solid #28a745;
        margin: 0.3rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">📊 InsightPulse</h1>', unsafe_allow_html=True)
st.markdown('<h2 style="text-align: center; color: #666;">AI Customer Feedback Summarizer & Action Generator</h2>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; color: #28a745; font-weight: bold;">🆓 100% FREE - Enhanced with Hugging Face API!</p>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("🚀 How to Use")
    st.write("""
    1. **Upload** a CSV with customer feedback
    2. **Select** the feedback column
    3. **Configure** analysis settings
    4. **Click** Analyze to get insights
    5. **Download** your report
    """)
    
    st.markdown("---")
    st.header("⚙️ Settings")
    
    # Analysis settings
    n_clusters = st.slider("Number of themes to detect", min_value=2, max_value=10, value=6)
    max_examples_per_theme = st.slider("Max examples per theme", min_value=2, max_value=6, value=4)
    enable_sentiment = st.checkbox("Enable detailed sentiment analysis", value=False)
    
    st.markdown("---")
    st.write("Built by **Priyanka Gowda**")
    st.write("GenAI & Business Development Demo")

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.header("📁 Upload Customer Feedback")
    uploaded_file = st.file_uploader(
        "Choose a CSV file", 
        type=['csv'],
        help="Upload a CSV file with customer feedback data"
    )

with col2:
    st.markdown("### 📋 Expected Format")
    st.code("""
id,feedback,customer_segment
1,"App crashes on upload",Free
2,"Great customer service!",Premium
3,"Need dark mode",Free
    """)

if uploaded_file is not None:
    try:
        # Read the uploaded file
        df = pd.read_csv(uploaded_file)
        st.success(f"✅ Successfully loaded {len(df)} rows")
        
        # Column selection
        st.subheader("📊 Data Preview")
        feedback_col = st.selectbox(
            "Select the feedback column:", 
            options=df.columns, 
            index=0,
            help="Choose the column containing customer feedback text"
        )
        
        # Show preview
        st.dataframe(df[[feedback_col]].head(10), use_container_width=True)
        
        # Preprocessing
        st.info("🔄 Preprocessing feedback data...")
        df_clean = df.dropna(subset=[feedback_col]).reset_index(drop=True)
        texts = [clean_text(text) for text in df_clean[feedback_col].astype(str).tolist()]
        
        # Remove empty texts
        texts = [text for text in texts if text.strip()]
        
        if len(texts) == 0:
            st.error("No valid feedback text found in the selected column.")
            st.stop()
        
        st.success(f"✅ Processed {len(texts)} valid feedback entries")
        
        # Analysis button
        if st.button("🔍 Analyze Feedback", type="primary", use_container_width=True):
            
            # Progress tracking
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                # Step 1: Generate embeddings
                status_text.text("🔄 Generating embeddings...")
                progress_bar.progress(20)
                
                embeddings = get_embeddings(texts)
                
                # Step 2: Clustering
                status_text.text("🔄 Clustering feedback into themes...")
                progress_bar.progress(40)
                
                labels = cluster_embeddings(embeddings, n_clusters=n_clusters)
                
                # Step 3: Build clusters and extract themes
                status_text.text("🔄 Analyzing themes...")
                progress_bar.progress(60)
                
                clusters = {}
                for idx, lbl in enumerate(labels):
                    clusters.setdefault(lbl, []).append(texts[idx])
                
                # Extract themes and sample examples
                sampled_themes = []
                top_themes = []
                
                for lbl, items in clusters.items():
                    # Extract theme keywords
                    keywords = extract_theme_keywords(items)
                    theme_name = ", ".join(keywords) if keywords else f"Theme {lbl}"
                    
                    # Sample examples (up to max_examples_per_theme)
                    examples = items[:max_examples_per_theme]
                    
                    sampled_themes.append({
                        'theme': theme_name, 
                        'examples': examples,
                        'count': len(items)
                    })
                    
                    top_themes.append((theme_name, "Unknown", len(items)))
                
                # Step 4: Generate AI analysis using free models
                status_text.text("🔄 Generating AI insights...")
                progress_bar.progress(80)
                
                # Use free analysis generation
                analysis = generate_free_analysis(sampled_themes, len(texts))
                
                progress_bar.progress(100)
                status_text.text("✅ Analysis complete!")
                
                # Display results
                st.markdown("---")
                st.header("📈 Executive Insight Report")
                
                # Parse and display the analysis
                st.markdown(analysis)
                
                # Additional visualizations
                st.markdown("---")
                st.header("📊 Theme Distribution")
                
                # Create theme distribution chart
                theme_data = []
                for theme in sampled_themes:
                    theme_data.append({
                        'Theme': theme['theme'],
                        'Count': theme['count'],
                        'Percentage': (theme['count'] / len(texts)) * 100
                    })
                
                theme_df = pd.DataFrame(theme_data)
                
                # Bar chart
                fig = px.bar(
                    theme_df, 
                    x='Theme', 
                    y='Count',
                    title="Feedback Distribution by Theme",
                    color='Count',
                    color_continuous_scale='Blues'
                )
                fig.update_layout(
                    xaxis_tickangle=-45,
                    height=400,
                    showlegend=False
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Pie chart
                fig_pie = px.pie(
                    theme_df, 
                    values='Count', 
                    names='Theme',
                    title="Theme Distribution (Percentage)"
                )
                st.plotly_chart(fig_pie, use_container_width=True)
                
                # Detailed theme analysis
                st.markdown("---")
                st.header("🔍 Detailed Theme Analysis")
                
                for i, theme in enumerate(sampled_themes):
                    with st.expander(f"📌 {theme['theme']} ({theme['count']} feedback items)"):
                        st.write("**Examples:**")
                        for j, example in enumerate(theme['examples'], 1):
                            st.write(f"{j}. {example}")
                        
                        if len(theme['examples']) < theme['count']:
                            st.write(f"... and {theme['count'] - len(theme['examples'])} more")
                
                # Sentiment analysis (optional) - using free models
                if enable_sentiment:
                    st.markdown("---")
                    st.header("😊 Sentiment Analysis")
                    
                    with st.spinner("Analyzing sentiment for all feedback..."):
                        sentiments = []
                        sentiment_reasons = []
                        
                        for text in texts:
                            try:
                                # Use VADER sentiment analyzer (free)
                                vader_scores = vader_analyzer.polarity_scores(text)
                                
                                # Determine sentiment based on compound score
                                compound_score = vader_scores['compound']
                                if compound_score >= 0.05:
                                    sentiment = "Positive"
                                    reason = "Positive language detected"
                                elif compound_score <= -0.05:
                                    sentiment = "Negative"
                                    reason = "Negative language detected"
                                else:
                                    sentiment = "Neutral"
                                    reason = "Neutral language detected"
                                
                                sentiments.append(sentiment)
                                sentiment_reasons.append(reason)
                                
                            except Exception as e:
                                sentiments.append("Neutral")
                                sentiment_reasons.append("Analysis failed")
                        
                        # Create sentiment dataframe
                        sentiment_df = pd.DataFrame({
                            'feedback': texts,
                            'sentiment': sentiments,
                            'reason': sentiment_reasons
                        })
                        
                        # Sentiment distribution
                        sentiment_counts = sentiment_df['sentiment'].value_counts()
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("Sentiment Distribution")
                            fig_sentiment = px.pie(
                                values=sentiment_counts.values,
                                names=sentiment_counts.index,
                                title="Overall Sentiment",
                                color_discrete_map={
                                    'Positive': '#28a745',
                                    'Neutral': '#ffc107', 
                                    'Negative': '#dc3545'
                                }
                            )
                            st.plotly_chart(fig_sentiment, use_container_width=True)
                        
                        with col2:
                            st.subheader("Sentiment Breakdown")
                            for sentiment, count in sentiment_counts.items():
                                percentage = (count / len(sentiments)) * 100
                                st.metric(
                                    label=sentiment,
                                    value=f"{count} ({percentage:.1f}%)"
                                )
                        
                        # Show sample feedback with sentiment
                        st.subheader("Sample Feedback with Sentiment")
                        st.dataframe(sentiment_df.head(20), use_container_width=True)
                
                # Export functionality
                st.markdown("---")
                st.header("📥 Export Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    # Download full report
                    st.download_button(
                        label="📄 Download Full Report (TXT)",
                        data=analysis,
                        file_name=f"insightpulse_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                        mime="text/plain"
                    )
                
                with col2:
                    # Download theme examples CSV
                    csv_export = []
                    for theme in sampled_themes:
                        for example in theme['examples']:
                            csv_export.append({
                                'theme': theme['theme'],
                                'example': example,
                                'count': theme['count']
                            })
                    
                    csv_df = pd.DataFrame(csv_export)
                    csv_data = csv_df.to_csv(index=False)
                    
                    st.download_button(
                        label="📊 Download Theme Examples (CSV)",
                        data=csv_data,
                        file_name=f"theme_examples_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
                
                with col3:
                    # Download processed data
                    processed_df = df_clean.copy()
                    processed_df['theme'] = [sampled_themes[labels[i]]['theme'] for i in range(len(texts))]
                    
                    if enable_sentiment and 'sentiment_df' in locals():
                        processed_df['sentiment'] = sentiment_df['sentiment']
                        processed_df['sentiment_reason'] = sentiment_df['reason']
                    
                    processed_csv = processed_df.to_csv(index=False)
                    
                    st.download_button(
                        label="💾 Download Processed Data (CSV)",
                        data=processed_csv,
                        file_name=f"processed_feedback_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
                
            except Exception as e:
                st.error(f"❌ Error during analysis: {str(e)}")
                st.write("Please try again or check your data format.")
        
        # Cost estimation
        st.markdown("---")
        st.info("🆓 **Cost: FREE!** Enhanced with Hugging Face API for better model access and performance!")
        
    except Exception as e:
        st.error(f"❌ Error reading file: {str(e)}")
        st.write("Please ensure your CSV file is properly formatted.")

else:
    # Show sample data format
    st.markdown("---")
    st.header("📋 Sample Data Format")
    
    sample_data = {
        'id': [1, 2, 3, 4, 5],
        'feedback': [
            "The app crashes when I try to upload a photo",
            "Customer service was very helpful and quick",
            "Would love a dark mode and better keyboard navigation",
            "The pricing is too high for what you get",
            "Great product, but the UI could be more intuitive"
        ],
        'customer_segment': ['Free', 'Premium', 'Free', 'Premium', 'Free'],
        'rating': [2, 5, 3, 2, 4]
    }
    
    sample_df = pd.DataFrame(sample_data)
    st.dataframe(sample_df, use_container_width=True)
    
    st.markdown("**Supported formats:**")
    st.write("- CSV files with any column containing feedback text")
    st.write("- Column names like 'feedback', 'review', 'comment', or 'text'")
    st.write("- Additional columns (ratings, segments, etc.) are preserved")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666;'>
        <p>InsightPulse - AI-Powered Customer Feedback Analysis</p>
        <p>Built with ❤️ using Streamlit, OpenAI GPT, and scikit-learn</p>
    </div>
    """, 
    unsafe_allow_html=True
)
