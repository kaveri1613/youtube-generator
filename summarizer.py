import os
import time
import zipfile
import streamlit as st
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import YoutubeLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load Environment Variables Safely
load_dotenv()
if not os.getenv('GEMINI_API_KEY'):
    st.error("⚠️ GEMINI_API_KEY not found in your .env file! Please check your configuration.")

# Initialize the Gemini Model
llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash')

# --- SECTION 1: YOUTUBE TRANSCRIPT EXTRACTION ---
def extract_transcript(link: str) -> str:
    """Extract YouTube transcript using YoutubeLoader."""
    try:
        loader = YoutubeLoader.from_youtube_url(link, add_video_info=False)
        docs = loader.load()
        if docs:
            return docs[0].page_content
        return ""
    except Exception as e:
        st.error(f"Error fetching YouTube transcript: {e}")
        return ""

# --- SECTION 2: SINGLE-CALL GEMINI PORTFOLIO AGENT ---
def generate_web_portfolio(transcript_text: str) -> str:
    """Sends the transcript to Gemini in a single call to generate code with matching string split markers."""
    
    system_prompt = """You are a Senior Frontend Web Developer and Professional Tech Article Writer.
Your task is to analyze the provided YouTube transcript and build a production-ready single-page article portfolio website for it in the style of Medium and Dev.to.

You MUST format your entire output structure EXACTLY like the template below so my Python string-splitting backend can parse it. Do not wrap the sections in markdown code blocks like ```html. Write the markers verbatim:

--html--
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Video Article Portfolio</title>
</head>
<body>
    </body>
</html>
--html--

--css--
/* Add your responsive mobile-first typography and design layout here */
--css--

--js--
console.log('Portfolio webpage successfully initialized.');
--js--
"""

    human_prompt = f"""Create a beautiful responsive article webpage featuring a light/dark toggle and clean cards based on this transcript text:\n\n{transcript_text}"""
    
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", human_prompt)
    ])
    
    chain = prompt_template | llm | StrOutputParser()
    return chain.invoke({"transcript_text": transcript_text})


# --- SECTION 3: STREAMLIT FRONTEND WEB APPLICATION ---
st.set_page_config(page_title="AI Video Portfolio Generator", page_icon="🚀", layout="wide")

st.title("Youtube Video to webpage Generator")
st.markdown("Convert any technical YouTube tutorial or video transcript into a fully functional, downloadable production-ready website code bundle.")

# User Input Layout
youtube_url = st.text_input("Enter YouTube Video URL:", placeholder="[https://www.youtube.com/watch?v=](https://www.youtube.com/watch?v=)...")

if st.button("Generate Web Portfolio", type="primary"):
    if not youtube_url:
        st.warning("Please enter a valid YouTube URL first.")
    else:
        with st.spinner("Step 1/3: Extracting transcript from YouTube..."):
            transcript = extract_transcript(youtube_url)
            
        if transcript:
            st.success("Transcript retrieved successfully!")
            
            with st.spinner("Step 2/3: Processing content and generating code with Gemini API..."):
                # Run the single-call optimization to prevent rate limits
                article_content = generate_web_portfolio(transcript)
                
            with st.spinner("Step 3/3: Parsing code segments and building download bundle..."):
                try:
                    # Initialize empty data placeholders
                    html_code, css_code, js_code = "", "", ""
                    
                    # Safely parse the delimiters without breaking if one is missing
                    if '--html--' in article_content:
                        html_code = article_content.split('--html--')[1]
                    if '--css--' in article_content:
                        css_code = article_content.split('--css--')[1]
                    if '--js--' in article_content:
                        js_code = article_content.split('--js--')[1]
                        
                    # Write files out safely using UTF-8 encoding
                    with open('index.html', 'w', encoding='utf-8') as f:
                        f.write(html_code if html_code else "<h1>Portfolio Content</h1>")
                    with open('style.css', 'w', encoding='utf-8') as f:
                        f.write(css_code if css_code else "/* Empty style file */")
                    with open('script.js', 'w', encoding='utf-8') as f:
                        f.write(js_code if js_code else "// Empty script file")
                        
                    # Bundle files into the zip package
                    with zipfile.ZipFile('website.zip', 'w') as zip_file:
                        zip_file.write('index.html')
                        zip_file.write('style.css')
                        zip_file.write('script.js')
                        
                    st.balloons()
                    st.success("🎉 Web Portfolio Generated Successfully!")
                    
                    # Display Downloader and Preview Tabs
                    tab1, tab2 = st.tabs(["📥 Download Options", "🔍 Preview Raw Content"])
                    
                    with tab1:
                        st.subheader("Download Your Production Bundle")
                        with open("website.zip", "rb") as fp:
                            st.download_button(
                                label="Download website.zip Bundle",
                                data=fp,
                                file_name="website.zip",
                                mime="application/zip"
                            )
                    with tab2:
                        st.subheader("Raw LLM Output Response")
                        st.text_area("Generated Content Data", value=article_content, height=400)
                        
                except IndexError:
                    st.error("Error: Gemini returned code that didn't strictly match the `--html--` parsing markers. Please click the generate button again to refresh.")
