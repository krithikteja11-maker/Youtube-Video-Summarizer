import streamlit as st
from langchain.prompts import PromptTemplate
from langchain.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader
from langchain_groq import ChatGroq

from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Get API key
groq_api_key = os.getenv("GROQ_API_KEY")

# Streamlit UI
st.set_page_config(page_title="YouTube Video Summarizer")

st.title("🎥 YouTube Video Summarizer")
st.write("Paste a YouTube link and get a summary!")

# Input
youtube_url = st.text_input("Enter YouTube Video URL")

# Button
if st.button("Summarize"):
    if not youtube_url:
        st.warning("Please enter a YouTube URL")
    else:
        try:
            # Load video
            loader = YoutubeLoader.from_youtube_url(youtube_url)
            docs = loader.load()

            # Initialize LLM (FIXED model name)
            llm = ChatGroq(
                model="gemma-7b-it",
                groq_api_key=groq_api_key
            )

            # Prompt template
            prompt_template = """
            Summarize the following YouTube video transcript in a clear and concise way:
            {text}
            """
            prompt = PromptTemplate(template=prompt_template, input_variables=["text"])

            # Load chain
            chain = load_summarize_chain(llm, chain_type="stuff", prompt=prompt)

            # Generate summary
            with st.spinner("Summarizing..."):
                summary = chain.run(docs)

            # Output
            st.success("Summary:")
            st.write(summary)

        except Exception as e:
            st.error("❌ Error: This video may not have captions or is invalid.")
            st.exception(e)