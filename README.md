# 📊 InsightPulse - AI Customer Feedback Summarizer & Action Generator

**InsightPulse** is a real-time web application that transforms raw customer feedback into actionable business insights using **100% FREE** AI and machine learning techniques.

## 🆓 100% FREE - Enhanced with Hugging Face API!

This version uses completely free, open-source models with optional Hugging Face API enhancement:

- **Embeddings**: Sentence Transformers (all-MiniLM-L6-v2) + HF API
- **Text Generation**: Microsoft DialoGPT-medium + HF API
- **Sentiment Analysis**: VADER Sentiment
- **Fallback**: TF-IDF + Template-based analysis
- **API Enhancement**: Better model access and performance

## 🚀 Features

- **Real-time Analysis**: Upload CSV files and get instant insights
- **AI-Powered Summarization**: Uses free open-source models for intelligent analysis
- **Theme Detection**: Automatically clusters feedback into meaningful themes using embeddings
- **Sentiment Analysis**: Optional detailed sentiment classification for each feedback item
- **Actionable Insights**: Generates prioritized action items with impact/effort estimates
- **Marketing Recommendations**: Provides marketing message ideas based on pain points
- **Interactive Visualizations**: Beautiful charts showing theme distribution and sentiment
- **Export Capabilities**: Download reports in TXT, CSV formats
- **Cost-Efficient**: Completely free - no API costs or usage limits
- **API Benefits**: Better performance, higher rate limits, enhanced models

## 🛠️ Tech Stack

- **Frontend**: Streamlit (real-time interactive UI)
- **Backend**: Python
- **AI Models**: Free open-source models (Sentence Transformers, DialoGPT, VADER)
- **ML Libraries**: scikit-learn (clustering), pandas (data processing)
- **Visualization**: Plotly (interactive charts)
- **Deployment**: Streamlit Cloud ready

## 📁 Project Structure

```
insightpulse/
├── app.py                 # Main Streamlit application (enhanced version)
├── app_simple.py          # Simple version (no compatibility issues)
├── summarizer_prompt.py   # AI prompts for analysis
├── utils.py              # Utility functions (embeddings, clustering)
├── requirements.txt      # Python dependencies (full version)
├── requirements_simple.txt # Simple dependencies (no PyTorch/Transformers)
├── sample_feedback.csv   # Sample data for testing
├── setup.py             # Automated setup script
├── test_free_version.py # Installation test script
└── README.md            # This file
```

## 🚀 Quick Start

### Option 1: Simple Version (Recommended - No Compatibility Issues)

```bash
# Install simple requirements
pip install -r requirements_simple.txt

# Run simple version
streamlit run app_simple.py
```

### Option 2: Enhanced Version (With Hugging Face API)

```bash
# Install full requirements
pip install -r requirements.txt

# Set up API key (optional)
# Create .env file with:
# HUGGINGFACE_API_KEY=your_huggingface_api_key_here

# Run enhanced version
streamlit run app.py
```

### Option 3: Automated Setup

```bash
# Run automated setup
python setup.py

# Then run either version
streamlit run app_simple.py  # or app.py
```

## 🔧 Installation & Setup

### 1. Installation

```bash
# Clone or download the project
cd insightpulse

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements_simple.txt  # Simple version
# OR
pip install -r requirements.txt        # Enhanced version
```

### 2. Environment Setup

**Optional**: Add your Hugging Face API key for enhanced performance:

```bash
HUGGINGFACE_API_KEY=your_huggingface_api_key_here
```

**Note**: The app works perfectly without any API keys using free models!

### 3. Run the Application

```bash
# Simple version (recommended)
streamlit run app_simple.py

# Enhanced version
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 📊 How It Works

### 1. Data Ingestion

- Upload CSV files with customer feedback
- Automatic column detection for feedback text
- Data cleaning and preprocessing

### 2. AI Analysis Pipeline

```
[Upload CSV] → [Preprocessing] → [Generate Embeddings] →
[Clustering] → [Theme Extraction] → [GPT Analysis] →
[Insights & Visualizations]
```

### 3. Output Generation

- **Executive Summary**: High-level findings and sentiment
- **Theme Analysis**: Clustered feedback with examples
- **Action Items**: Prioritized recommendations with impact/effort
- **Marketing Ideas**: Copy suggestions for addressing pain points
- **KPIs**: Key metrics to track improvement

## 📋 Data Format

### Supported CSV Format

Your CSV should contain at least one column with customer feedback text:

```csv
id,feedback,customer_segment,rating
1,"The app crashes when I try to upload a photo",Free,2
2,"Customer service was very helpful and quick",Premium,5
3,"Would love a dark mode and better keyboard navigation",Free,3
4,"The pricing is too high for what you get",Premium,2
5,"Great product, but the UI could be more intuitive",Free,4
```

### Column Detection

The app automatically detects feedback columns with names like:

- `feedback`
- `review`
- `comment`
- `text`
- `message`

## 🎯 Example Output

### Executive Summary

> "Overall customer sentiment is mixed, with 40% positive, 35% neutral, and 25% negative feedback. The main themes center around app stability issues, user interface improvements, and pricing concerns. Customers appreciate responsive support but need better product reliability."

### Top Themes

1. **App Crashes & Stability** (35% of feedback)

   - Examples: "App crashes on photo upload", "Frequent freezes"
   - Hypothesis: Insufficient error handling and memory management

2. **UI/UX Improvements** (25% of feedback)

   - Examples: "Need dark mode", "Better navigation"
   - Hypothesis: Current interface doesn't meet modern user expectations

### Prioritized Action Items

1. **Fix photo upload crashes** - Impact: High, Effort: Medium
2. **Implement dark mode** - Impact: Medium, Effort: Low
3. **Improve error handling** - Impact: High, Effort: High
4. **Review pricing strategy** - Impact: Medium, Effort: Medium
5. **Enhance keyboard navigation** - Impact: Low, Effort: Low

## 💰 Cost Considerations

- **Embeddings**: FREE (Sentence Transformers + HF API)
- **Text Generation**: FREE (DialoGPT-medium + HF API)
- **Sentiment Analysis**: FREE (VADER)
- **Total Cost**: $0.00 - Completely free!
- **API Benefits**: Better performance, higher rate limits, enhanced models

## 🚀 Deployment

### Streamlit Cloud (Recommended)

1. Push your code to GitHub
2. Connect to [Streamlit Cloud](https://streamlit.io/cloud)
3. Deploy! (No environment variables needed)

### Other Platforms

- **Render**: Use the Streamlit buildpack
- **Heroku**: Add Procfile with `web: streamlit run app.py --server.port=$PORT`
- **Docker**: Create Dockerfile with Streamlit

## 🔧 Configuration

### Analysis Settings

- **Number of themes**: 2-10 clusters (default: 6)
- **Examples per theme**: 2-6 samples (default: 4)
- **Sentiment analysis**: Optional detailed classification
- **Model selection**: Free models (DialoGPT-medium, Sentence Transformers, VADER)

### Customization

- Modify prompts in `summarizer_prompt.py`
- Adjust clustering parameters in `utils.py`
- Customize UI styling in `app.py`

## 🧪 Testing

### Test Installation

```bash
python test_free_version.py
```

### Use Sample Data

Use the included `sample_feedback.csv` to test the application:

```bash
# Run with sample data
streamlit run app_simple.py
# Upload sample_feedback.csv and analyze
```

## 🆘 Troubleshooting

### Common Issues

1. **PyTorch/Transformers Compatibility Error**

   ```
   AttributeError: module 'torch.utils._pytree' has no attribute 'register_pytree_node'
   ```

   **Solution**: Use the simple version

   ```bash
   pip install -r requirements_simple.txt
   streamlit run app_simple.py
   ```

2. **Model Loading Issues**

   - Models download automatically on first run
   - Ensure stable internet connection
   - Check available disk space (models are ~500MB)

3. **Memory Issues**

   - Reduce batch size in `utils.py`
   - Process smaller datasets
   - Use smaller embedding models

4. **Clustering Issues**

   - Adjust number of clusters
   - Check data quality
   - Ensure sufficient feedback diversity

### Support

For issues and questions:

- Check the [Issues](https://github.com/PriyankaGowda2005/InsightPulse.git) page
- Create a new issue with detailed description
- Include sample data and error messages

## 🎯 Use Cases

- **Product Teams**: Identify feature requests and bugs
- **Marketing Teams**: Understand customer pain points
- **Support Teams**: Analyze ticket themes and priorities
- **Executives**: Get high-level customer sentiment insights
- **UX Researchers**: Discover usability issues and improvement areas

## 🎬 Demo Script for Interviews

### Opening (30 seconds)

> "I built InsightPulse, a real-time AI-powered customer feedback analyzer that transforms raw feedback into actionable business insights. It uses free open-source models to automatically cluster feedback, extract themes, and generate prioritized action items for product and marketing teams."

### Live Demo (90 seconds)

#### Step 1: Upload Data (15 seconds)

- Upload `sample_feedback.csv`
- Point out: "The app automatically detects the feedback column"
- Show data preview: "We have 50 customer feedback entries with ratings and segments"

#### Step 2: Configuration (15 seconds)

- Set clusters to 6, examples to 4
- "I'll enable sentiment analysis to show the full capabilities"

#### Step 3: Analysis (30 seconds)

- Click "Analyze Feedback"
- Show progress: "The app generates embeddings, clusters similar feedback, then analyzes themes"
- Point out: "This is all happening in real-time"

#### Step 4: Results (30 seconds)

- **Executive Summary**: "Here's the high-level insight - mixed sentiment with main themes around app stability and UI improvements"
- **Theme Distribution Chart**: "Visual breakdown shows app crashes are the biggest issue"
- **Action Items**: "Prioritized recommendations with impact and effort estimates"
- **Sentiment Analysis**: "Detailed sentiment breakdown - 40% positive, 35% neutral, 25% negative"

### Technical Highlights (30 seconds)

> "The technical approach uses TF-IDF embeddings for semantic clustering to ensure theme quality, then structured analysis for consistent outputs. It's cost-optimized using free models and batch processing. The entire pipeline is deployed and ready for production use."

## 🔮 Future Enhancements

- [ ] Real-time feedback ingestion from APIs
- [ ] Multi-language support
- [ ] Custom model fine-tuning
- [ ] Slack/Teams integration
- [ ] Automated report scheduling
- [ ] Advanced analytics dashboard
- [ ] A/B test recommendations
- [ ] Trend analysis over time

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 🎉 Success Metrics

✅ **Complete project structure**  
✅ **Production-ready code**  
✅ **Comprehensive documentation**  
✅ **Sample data for testing**  
✅ **Deployment guides**  
✅ **Demo script for interviews**  
✅ **Cost optimization**  
✅ **Error handling**  
✅ **Interactive visualizations**  
✅ **Multiple export formats**

---

## 🚀 Ready to Launch!

Your InsightPulse application is complete and ready for:

- **Local testing and development**
- **Production deployment**
- **Interview demonstrations**
- **Team collaboration**
- **Business presentations**

**Built with ❤️ by Priyanka Gowda**

_GenAI & Business Development Demo_

---

**Next Steps:**

1. Run `streamlit run app_simple.py` (recommended)
2. Upload `sample_feedback.csv` to test
3. Deploy to Streamlit Cloud
4. Practice your demo using the demo script above

**Good luck with your interviews! 🎯**
