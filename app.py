import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from utils import (
    fetch_news,
    summarize_text,
    analyze_sentiment,
    translate_to_hindi,
    generate_tts,
    comparative_analysis
)

st.set_page_config(page_title="AI News Analyzer", layout="wide")

st.title("📰 AI News Sentiment & Hindi TTS Analyzer")

company = st.text_input("Enter Company Name")

if st.button("Analyze News"):

    if not company:
        st.warning("Please enter a company name")
        st.stop()

    with st.spinner("Fetching News Articles..."):

        articles = fetch_news(company)

        if len(articles) == 0:
            st.error("No articles found")
            st.stop()

        results = []

        for article in articles:

            summary = summarize_text(article["content"])

            sentiment = analyze_sentiment(summary)

            results.append({
                "Title": article["title"],
                "Summary": summary,
                "Sentiment": sentiment,
                "Link": article["link"]
            })

        df = pd.DataFrame(results)

    st.success("Analysis Completed!")

    st.header("📄 News Articles")

    for idx, row in df.iterrows():

        st.subheader(row["Title"])

        st.write("### Summary")
        st.write(row["Summary"])

        st.write("### Sentiment")
        st.write(row["Sentiment"])

        st.write(f"[Read Full Article]({row['Link']})")

        st.divider()

    st.header("📊 Comparative Sentiment Analysis")

    sentiment_counts = comparative_analysis(df)

    fig, ax = plt.subplots()

    ax.bar(
        sentiment_counts.keys(),
        sentiment_counts.values()
    )

    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Count")
    ax.set_title("Sentiment Distribution")

    st.pyplot(fig)

    final_summary = ""

    for s in df["Summary"]:
        final_summary += s + " "

    st.header("📝 Final Combined Summary")

    st.write(final_summary)

    st.header("🇮🇳 Hindi Summary")

    hindi_text = translate_to_hindi(final_summary)

    st.write(hindi_text)

    st.header("🔊 Hindi Audio")

    audio_path = generate_tts(hindi_text)

    audio_file = open(audio_path, "rb")

    st.audio(audio_file.read(), format="audio/mp3")