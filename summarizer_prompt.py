def build_summary_prompt(sample_texts, num_feedback, top_themes):
    """
    Build the main analysis prompt for GPT
    
    Args:
        sample_texts: list[dict] -> short representative feedback samples grouped by theme
        num_feedback: int -> total number of feedback rows processed
        top_themes: list of (theme_name, sentiment, count)
    """
    theme_lines = "\n".join([f"- {t[0]} (sentiment: {t[1]}, count: {t[2]})" for t in top_themes])

    examples_text = ""
    for t in sample_texts:
        examples_text += f"Theme: {t['theme']}\nExamples:\n"
        for ex in t['examples']:
            examples_text += f"- {ex}\n"
        examples_text += "\n"

    return f"""
You are an expert customer insights analyst and product strategist.

Context:
- We processed {num_feedback} pieces of customer feedback.
- Top detected themes (name, sentiment, count):
{theme_lines}

Below are short representative customer feedback examples grouped by theme:
{examples_text}

TASKS:
1) Produce a concise executive summary (3-6 sentences) describing the overall customer sentiment and major points.
2) For each theme, write a 1-2 sentence description and suggested root cause hypothesis.
3) Provide 5 prioritized action items (ranked) that product & marketing teams can take immediately. Include estimated impact (High/Medium/Low) and effort (High/Medium/Low).
4) Provide 3 suggested marketing messages or copy ideas (short) which address customer pain points.
5) List 3 KPIs to track to measure improvement.

Output format:
Executive Summary:
<text>

Themes:
- Theme name:
  - Description:
  - Representative examples:
    - ...
  - Hypothesis:

Prioritized Action Items:
1. [Action] - Impact: [High/Medium/Low], Effort: [High/Medium/Low]
2. [Action] - Impact: [High/Medium/Low], Effort: [High/Medium/Low]
3. [Action] - Impact: [High/Medium/Low], Effort: [High/Medium/Low]
4. [Action] - Impact: [High/Medium/Low], Effort: [High/Medium/Low]
5. [Action] - Impact: [High/Medium/Low], Effort: [High/Medium/Low]

Marketing Message Ideas:
1. [Message]
2. [Message]
3. [Message]

KPIs:
1. [KPI]
2. [KPI]
3. [KPI]
"""

def build_sentiment_prompt(feedback_text):
    """Build sentiment analysis prompt for individual feedback"""
    return f"""
You are a sentiment analysis assistant.

Please read the following single customer feedback and classify the sentiment as Positive, Neutral, or Negative. 
Also return a short reason (7-12 words).

Feedback:
\"\"\"{feedback_text}\"\"\"

Output format:
Sentiment: <Positive/Neutral/Negative>
Reason: <short reason>
"""

def build_theme_analysis_prompt(theme_name, examples):
    """Build detailed theme analysis prompt"""
    examples_text = "\n".join([f"- {ex}" for ex in examples])
    
    return f"""
You are analyzing customer feedback for the theme: "{theme_name}"

Customer feedback examples:
{examples_text}

Please provide:
1. A brief description of this theme (1-2 sentences)
2. The likely root cause or underlying issue
3. Suggested immediate action (1 sentence)
4. Potential business impact (High/Medium/Low)

Output format:
Description: <description>
Root Cause: <root cause>
Action: <suggested action>
Impact: <High/Medium/Low>
"""
