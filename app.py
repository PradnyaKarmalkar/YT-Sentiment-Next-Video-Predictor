import streamlit as st
from gensim import corpora
from gensim.models import LdaModel
import google.generativeai as genai
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import seaborn as sns
from scraping_comments import scraper
from preprocessing_app import clean_with_timestamp,get_sentiment, preprocess_text, print_topics, generate_summary
import requests
import re
from collections import Counter





# --- Detect next-video suggestions ---
def extract_next_video_suggestions(comments):
    """
    Returns a list of viewer suggestions for next video content.
    """
    suggestion_keywords = [
        "next video", "please make", "do a video on", "can you make",
        "you should do", "do more on", "make a tutorial on", "part 2",
        "more about", "explain more on", "cover", "make a video on","can you please share","can you","make a video","request","could you","would you","i would like to see","i want to see","i want a video on","i would love to see","i would love a video on",
        "please explain","looking forward to","hope you cover","hope you make","looking for more","more videos on","please create","please do a video on","another video on","make on",
        "video about","video on","do a video","do more videos","do another video","make the "
    ]

    suggestions = []
    for c in comments:
        lower = c.lower()
        for kw in suggestion_keywords:
            if kw in lower:
                suggestions.append(c)
                break
    return suggestions

# --- Extract topics with Gemini ---
def extract_topics_gemini(suggestions):
    if not suggestions:
        return []

    prompt = f"""
    Analyze the following YouTube comments and extract the most requested
    topics for the creator's next video. 
    Return only a bullet list of the topics (short phrases).

    Comments:
    {suggestions}
    """

    model = genai.GenerativeModel("models/gemini-2.5-pro")
    response = model.generate_content(prompt)

    return response.text.split("\n")


if 'show_data' not in st.session_state:
    st.session_state.show_data = True

if 'show_plot' not in st.session_state:
    st.session_state.show_plot = True

if 'show_trend' not in st.session_state:
    st.session_state.show_trend = True


def get_video_info(video_url, api_key):
    """Get the channel name and video title of a YouTube video using the YouTube Data API."""
    video_id = video_url.split('v=')[1]
    if not video_id:
        return "Invalid video URL or ID could not be extracted"
    
    url = f"https://www.googleapis.com/youtube/v3/videos?id={video_id}&part=snippet&key={api_key}"
    response = requests.get(url)
    
    if response.status_code == 200:
        data = response.json()
        if 'items' in data and len(data['items']) > 0:
            channel_name = data['items'][0]['snippet']['channelTitle']
            video_title = data['items'][0]['snippet']['title']
            return {"channel_name": channel_name, "video_title": video_title}
        else:
            return "Video not found"
    else:
        return f"Error: {response.status_code}"


def create_countplot():
    fig, ax = plt.subplots()
    sns.countplot(x='sentiment', data=df, ax=ax, order = ['Positive','Neutral','Negative'],legend = False ,hue= 'sentiment',palette={'Positive': 'green', 'Neutral': 'gray', 'Negative': 'red'})
    for container in ax.containers:
        ax.bar_label(container, fmt='%d', label_type='edge')
    
    ax.set_title('Countplot of Categories')
    st.pyplot(fig)


@st.cache_data
def cached_scraper(youtube_api, video_url):
    return scraper(youtube_api, video_url)


def toggle_data():
    st.session_state.show_data = not st.session_state.show_data


def toggle_plot():
    st.session_state.show_plot = not st.session_state.show_plot


youtube_api = st.secrets['YOUTUBE_API_KEY']
gemini_api = st.secrets['GEMINI_API_KEY']


### Main Interface ###
st.header("Youtube Comments Sentiment Analyzer")

video_url = st.text_input("Enter Video URL", help="URL of the YouTube video")

df = None

if video_url:
    try:
        df = cached_scraper(youtube_api, video_url)
        df['sentiment'] = df['english_comm'].apply(get_sentiment)
        st.session_state.df = df

        genai.configure(api_key=gemini_api)
        model = genai.GenerativeModel("gemini-1.5-flash")
        st.success("Data fetched successfully!")
        video_info = get_video_info(video_url, youtube_api)
        channel = video_info['channel_name']
        title = video_info['video_title']

    except:
        st.error("Please enter a valid link")
else:
    st.error('Please fill in all the fields.')


if df is not None:
    st.subheader("Summary of the Data")
    st.markdown(generate_summary(df))

    if st.session_state.show_plot:
        create_countplot()
        if st.button('Hide Countplot', key='hide_button', on_click=toggle_plot):
            pass
    else:
        if st.button('Show Countplot', key='show_button', on_click=toggle_plot):
            pass

    # --- New Feature: Next Video Suggestions ---
    st.subheader("🔮 What Viewers Want Next")
    comments = df['english_comm'].tolist()
    suggestions = extract_next_video_suggestions(comments)

    if len(suggestions) == 0:
        st.info("No next-video suggestions were found in the comments.")
    else:
        st.success(f"Found {len(suggestions)} viewer requests!")
        st.write("### Raw Suggestion Comments")
        st.write(suggestions)

        # Extract topics using Gemini AI
        with st.spinner("Analyzing top requested topics..."):
            topics = extract_topics_gemini(suggestions)

        st.write("### 🎯 Top Requested Topics for Next Video")
        for t in topics:
            if t.strip():
                st.markdown(f"- {t}")

else:
    pass



#https://www.youtube.com/watch?v=GBN4doF79ls

#https://www.youtube.com/watch?v=X3CILcIsUg4
# https://www.youtube.com/watch?v=1v0HVcvpbv0
#https://www.youtube.com/watch?v=uBKG-WR2RTA
#https://www.youtube.com/watch?v=WymwF-ieGpk