import os
import requests
import pandas as pd

from newspaper import Article

from transformers import pipeline

from textblob import TextBlob

from deep_translator import GoogleTranslator

from gtts import gTTS

from dotenv import load_dotenv


# =========================================
# LOAD ENV VARIABLES
# =========================================

load_dotenv()

NEWS_API_KEY = os.getenv("NEWS_API_KEY")

GNEWS_API_KEY = os.getenv("GNEWS_API_KEY")


# =========================================
# LOAD SUMMARIZER MODEL
# =========================================

summarizer = pipeline(
    "summarization",
    model="facebook/bart-large-cnn"
)


# =========================================
# FETCH NEWS ARTICLES
# =========================================

def fetch_news(company_name):

    articles_data = []

    # -------------------------------------
    # NEWS API
    # -------------------------------------

    newsapi_url = (
        f"https://newsapi.org/v2/everything?"
        f"q={company_name}&"
        f"language=en&"
        f"pageSize=5&"
        f"apiKey={NEWS_API_KEY}"
    )

    try:

        response = requests.get(newsapi_url)

        data = response.json()

        for article in data.get("articles", []):

            url = article.get("url")

            if not url:
                continue

            try:

                news_article = Article(url)

                news_article.download()

                news_article.parse()

                content = news_article.text

                if len(content) < 200:
                    continue

                articles_data.append({
                    "title": article.get("title"),
                    "content": content,
                    "link": url
                })

            except Exception as e:
                print("NewsAPI Article Error:", e)

    except Exception as e:
        print("NewsAPI Fetch Error:", e)

    # -------------------------------------
    # GNEWS API
    # -------------------------------------

    gnews_url = (
        f"https://gnews.io/api/v4/search?"
        f"q={company_name}&"
        f"lang=en&"
        f"max=5&"
        f"apikey={GNEWS_API_KEY}"
    )

    try:

        response = requests.get(gnews_url)

        data = response.json()

        for article in data.get("articles", []):

            url = article.get("url")

            if not url:
                continue

            try:

                news_article = Article(url)

                news_article.download()

                news_article.parse()

                content = news_article.text

                if len(content) < 200:
                    continue

                articles_data.append({
                    "title": article.get("title"),
                    "content": content,
                    "link": url
                })

            except Exception as e:
                print("GNews Article Error:", e)

    except Exception as e:
        print("GNews Fetch Error:", e)

    return articles_data[:10]


# =========================================
# SUMMARIZATION
# =========================================

def summarize_text(text):

    try:

        text = text[:2000]

        summary = summarizer(
            text,
            max_length=120,
            min_length=40,
            do_sample=False
        )

        return summary[0]["summary_text"]

    except Exception as e:

        print("Summarization Error:", e)

        return text[:300]


# =========================================
# SENTIMENT ANALYSIS
# =========================================

def analyze_sentiment(text):

    polarity = TextBlob(text).sentiment.polarity

    if polarity > 0:

        return "Positive"

    elif polarity < 0:

        return "Negative"

    else:

        return "Neutral"


# =========================================
# HINDI TRANSLATION
# =========================================

def translate_to_hindi(text):

    try:

        translated = GoogleTranslator(
            source='en',
            target='hi'
        ).translate(text)

        return translated

    except Exception as e:

        print("Translation Error:", e)

        return text


# =========================================
# GENERATE TTS
# =========================================

def generate_tts(text):

    try:

        os.makedirs("static", exist_ok=True)

        output_path = "static/output.mp3"

        tts = gTTS(text=text, lang='hi')

        tts.save(output_path)

        return output_path

    except Exception as e:

        print("TTS Error:", e)

        return None


# =========================================
# COMPARATIVE ANALYSIS
# =========================================

def comparative_analysis(df):

    positive = 0
    negative = 0
    neutral = 0

    for sentiment in df["Sentiment"]:

        if sentiment == "Positive":
            positive += 1

        elif sentiment == "Negative":
            negative += 1

        else:
            neutral += 1

    return {
        "Positive": positive,
        "Negative": negative,
        "Neutral": neutral
    }