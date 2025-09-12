import os
from dotenv import load_dotenv
import streamlit as st
from openai import OpenAI
import google.generativeai as genai
from groq import Groq
import base64
from streamlit_mic_recorder import mic_recorder

# ---------------- CONFIG ----------------
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Initialize clients
openai_client = OpenAI(api_key=OPENAI_API_KEY)
genai.configure(api_key=GEMINI_API_KEY)
groq_client = Groq(api_key=GROQ_API_KEY)

# ---------------- SESSION STATE ----------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "selected_model" not in st.session_state:
    st.session_state.selected_model = "GPT-4 (OpenAI)"

if "theme" not in st.session_state:
    st.session_state.theme = "Light"  # Default theme

def add_to_history(role, content, model_name):
    """Store message in session history"""
    st.session_state.chat_history.append({
        "role": role,
        "content": content,
        "model": model_name
    })

# Function to create a downloadable chat log string
def create_downloadable_chat_log():
    chat_log_text = ""
    for chat in st.session_state.chat_history:
        role = chat['role'].upper()
        model_info = f" ({chat['model']})" if 'model' in chat else ""
        content = chat['content']
        chat_log_text += f"[{role}{model_info}]: {content}\n\n"
    return chat_log_text

# ---------------- THEME TOGGLE ----------------
st.sidebar.subheader("🎨 Theme Settings")
theme_choice = st.sidebar.radio("Choose Theme:", ["Light", "Light Blue"], index=0)
st.session_state.theme = theme_choice

# Apply theme styles
if st.session_state.theme == "Light":
    st.markdown(
        """
        <style>
        body { background-color: #ffffff; color: #000000; }
        .stApp { background-color: #ffffff; }
        </style>
        """,
        unsafe_allow_html=True
    )
elif st.session_state.theme == "Light Blue":
    st.markdown(
        """
        <style>
        body { background-color: #e6f2ff; color: #000000; }
        .stApp { background-color: #e6f2ff; }
        </style>
        """,
        unsafe_allow_html=True
    )

# ---------------- STREAMLIT UI ----------------
st.title("🤖 Multi-Model Chatbot APP")
st.subheader("🤝 Where Humans & AI Team Up with Streamlit Magic ✨")

# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙️ Settings")

# Model selector with session state
st.session_state.selected_model = st.sidebar.selectbox(
    "Choose the model that best fits your task or curiosity:",
    ["GPT-4 (OpenAI)", "Gemini", "Groq"],
    index=["GPT-4 (OpenAI)", "Gemini", "Groq"].index(st.session_state.selected_model)
)
st.sidebar.write(f"✅ Currently Selected Model: {st.session_state.selected_model}")

current_model = st.session_state.selected_model

# ---------------- CHAT HISTORY IN SIDEBAR ----------------
st.sidebar.subheader("📜 Chat History")
if st.session_state.chat_history:
    for i, chat in enumerate(st.session_state.chat_history[::-1], 1):
        with st.sidebar.expander(f"{i}. {chat['role']} ({chat['model']})", expanded=False):
            st.write(chat["content"])
else:
    st.sidebar.info("No chat history yet.")

# ---------------- ADD DOWNLOAD CHAT LOG FEATURE ----------------
st.sidebar.markdown("---")
st.sidebar.subheader("⬇️ Download Chat Log")
if st.session_state.chat_history:
    download_text = create_downloadable_chat_log()
    st.sidebar.download_button(
        label="Download Chat History",
        data=download_text,
        file_name="chat_history.txt",
        mime="text/plain"
    )
else:
    st.sidebar.info("No chat history to download yet.")

# ---------------- TEXT & IMAGE GENERATION ----------------
st.divider()
st.subheader("💬 Chat with AI or Generate Images")

# ---------- TEXT GENERATION ----------
st.divider()
user_prompt = st.text_area("Enter your prompt for text generation here:", height=100)

if st.button("Generate Text"):
    if not user_prompt.strip():
        st.warning("⚠️ Please enter a prompt for text generation.")
    else:
        add_to_history("user", user_prompt, current_model)

        with st.spinner("🤖 AI is thinking..."):
            if current_model == "GPT-4 (OpenAI)":
                response = openai_client.chat.completions.create(
                    model="gpt-4",
                    messages=[{"role": "user", "content": user_prompt}]
                )
                ai_response = response.choices[0].message.content
                st.write("### 📝 GPT-4 Response")
                st.write(ai_response)
                add_to_history("assistant", ai_response, current_model)

            elif current_model == "Gemini":
                gemini_model = genai.GenerativeModel("gemini-1.5-flash")
                response = gemini_model.generate_content(user_prompt)
                st.write("### 📝 Gemini Response")
                st.write(response.text)
                add_to_history("assistant", response.text, current_model)

            elif current_model == "Groq":
                chat_completion = groq_client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[{"role": "user", "content": user_prompt}]
                )
                ai_response = chat_completion.choices[0].message.content
                st.write("### 📝 Groq Response")
                st.write(ai_response)
                add_to_history("assistant", ai_response, current_model)

# ---------- IMAGE GENERATION ----------
st.divider()
image_prompt = st.text_area("Enter your prompt for image generation: ", height=100)

if st.button("Generate Image"):
    if not image_prompt.strip():
        st.warning("⚠️ Please enter a prompt for image generation.")
    else:
        add_to_history("user", f"[Image Request] {image_prompt}", current_model)

        with st.spinner("🖼️ Generating image..."):
            if current_model == "GPT-4 (OpenAI)":
                try:
                    image = openai_client.images.generate(
                        model="dall-e-3",
                        prompt=image_prompt,
                        size="1024x1024"
                    )
                    image_url = image.data[0].url
                    st.image(image_url, caption="Generated by GPT-4", use_column_width=True)
                    add_to_history("assistant", f"[Generated Image] {image_url}", current_model)

                    import requests
                    img_data = requests.get(image_url).content
                    st.download_button(
                        label="⬇️ Download Image",
                        data=img_data,
                        file_name="generated_image.png",
                        mime="image/png"
                    )
                except Exception as e:
                    st.error(f"⚠️ Error generating image: {e}")

            elif current_model == "Gemini":
                try:
                    image_model = genai.GenerativeModel("gemini-1.5-flash")
                    img_response = image_model.generate_content([image_prompt])
                    if hasattr(img_response, "images") and img_response.images:
                        st.image(img_response.images[0], caption="Generated by Gemini", use_column_width=True)
                        add_to_history("assistant", "[Generated Image]", current_model)
                        st.download_button(
                            label="⬇️ Download Image",
                            data=img_response.images[0],
                            file_name="generated_image.png",
                            mime="image/png"
                        )
                    else:
                        st.error("⚠️ Gemini image generation failed.")
                except Exception as e:
                    st.error(f"⚠️ Error generating image: {e}")

            elif current_model == "Groq":
                st.warning("⚠️ Groq currently doesn’t support image generation directly. Use GPT-4 or Gemini for images.")

# ---------------- SPEAK TO CHATBOT ----------------
st.divider()
st.subheader("🗣️ Speak to the Chatbot")

audio = mic_recorder(
    start_prompt="🎙️ Start Recording",
    stop_prompt="⏹️ Stop Recording",
    just_once=True,
    use_container_width=True,
)

if audio and "bytes" in audio:
    st.success("✅ Voice recorded successfully!")

    audio_path = "voice_input.wav"
    with open(audio_path, "wb") as f:
        f.write(audio["bytes"])

    with st.spinner("🎙️ Transcribing audio..."):
        with open(audio_path, "rb") as a:
            transcription = openai_client.audio.transcriptions.create(
                model="whisper-1",
                file=a
            )
        st.write("### 🎙️ Transcription")
        st.write(transcription.text)
        add_to_history("user", f"[Voice Input] {transcription.text}", current_model)

    # Forward transcription to the selected model
    with st.spinner("🤖 AI is formulating response..."):
        if current_model == "GPT-4 (OpenAI)":
            response = openai_client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": transcription.text}]
            )
            ai_response = response.choices[0].message.content
            st.write("### 🤖 GPT-4 Response")
            st.write(ai_response)
            add_to_history("assistant", ai_response, current_model)

        elif current_model == "Gemini":
            gemini_model = genai.GenerativeModel("gemini-1.5-flash")
            response = gemini_model.generate_content(transcription.text)
            st.write("### 🤖 Gemini Response")
            st.write(response.text)
            add_to_history("assistant", response.text, current_model)

        elif current_model == "Groq":
            chat_completion = groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": transcription.text}]
            )
            ai_response = chat_completion.choices[0].message.content
            st.write("### 🤖 Groq Response")
            st.write(ai_response)
            add_to_history("assistant", ai_response, current_model)

# ---------------- AUDIO-TO-TEXT ----------------
st.divider()
st.subheader("🎧 Turn Your Audio into Words")

uploaded_file = st.file_uploader("Upload an audio file", type=["mp3", "wav", "m4a"])

if uploaded_file is not None:
    audio_path = "temp_audio.wav"
    with open(audio_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    with st.spinner("🎧 Transcribing uploaded audio..."):
        with open(audio_path, "rb") as audio:
            transcription = openai_client.audio.transcriptions.create(
                model="whisper-1",
                file=audio
            )
        st.write("### 🎙️ Transcription")
        st.write(transcription.text)
        add_to_history("user", f"[Uploaded Audio] {transcription.text}", current_model)

    # Forward transcription to selected model
    with st.spinner("🤖 AI is formulating response..."):
        if current_model == "GPT-4 (OpenAI)":
            response = openai_client.chat.completions.create(
                model="gpt-4",
                messages=[
                    {"role": "system", "content": "Summarize this transcript in 3 bullet points in English"},
                    {"role": "user", "content": transcription.text}
                ]
            )
            summary = response.choices[0].message.content
            st.write("### 📌 Summary")
            st.write(summary)
            add_to_history("assistant", f"[Summary] {summary}", current_model)

        elif current_model == "Gemini":
            gemini_model = genai.GenerativeModel("gemini-1.5-flash")
            response = gemini_model.generate_content(transcription.text)
            st.write("### 🤖 Gemini Response")
            st.write(response.text)
            add_to_history("assistant", response.text, current_model)

        elif current_model == "Groq":
            chat_completion = groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": transcription.text}]
            )
            ai_response = chat_completion.choices[0].message.content
            st.write("### 🤖 Groq Response")
            st.write(ai_response)
            add_to_history("assistant", ai_response, current_model)

    # 🌎 Translation (only for GPT-4, optional keep)
    if current_model == "GPT-4 (OpenAI)":
        with st.spinner("🌎 Translating audio..."):
            with open(audio_path, "rb") as audio:
                translation = openai_client.audio.translations.create(
                    model="whisper-1",
                    file=audio
                )
            st.write("### 🌎 Translation")
            st.write(translation.text)
            add_to_history("assistant", f"[Translation] {translation.text}", current_model)
else:
    st.info("⬆️ Please upload an audio file to get transcription and response.")
    
# ---------------- IMAGE TO VISUAL Q&A ----------------
st.divider()
st.subheader("🖼️ Ask Questions About Your Image")

uploaded_file = st.file_uploader("📂 Upload an image", type=["jpg", "jpeg", "png"])

image_bytes = None
base64_image = None

if uploaded_file:
    image_bytes = uploaded_file.read()
    base64_image = base64.b64encode(image_bytes).decode("utf-8")

user_text_prompt = st.text_area("📝 Ask a question about the uploaded image:")

if st.button("🚀 Generate Answer"):
    if not user_text_prompt:
        st.warning("⚠️ Please enter a question.")
    else:
        add_to_history("user", f"[Image Q&A] {user_text_prompt}", current_model)

        with st.spinner("🔍 AI is analyzing your image..."):
            if current_model == "GPT-4 (OpenAI)":
                if not base64_image:
                    st.error("⚠️ Please upload an image for GPT-4o.")
                else:
                    image_prompt = f"I have uploaded an image. Answer this question:\n{user_text_prompt}\nBe detailed."
                    response = openai_client.chat.completions.create(
                        model="gpt-4o",
                        messages=[{"role": "user", "content": [
                            {"type": "text", "text": image_prompt},
                            {"type": "image_url", "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }}
                        ]}],
                        temperature=0
                    )
                    ai_response = response.choices[0].message.content
                    st.subheader("🤖 GPT-4o Response")
                    st.write(ai_response)
                    add_to_history("assistant", ai_response, current_model)

            elif current_model == "Gemini":
                if not base64_image:
                    st.error("⚠️ Please upload an image for Gemini.")
                else:
                    try:
                        gemini_model = genai.GenerativeModel("gemini-1.5-flash")
                        response = gemini_model.generate_content(
                            [user_text_prompt, {"mime_type": "image/jpeg", "data": image_bytes}]
                        )
                        st.subheader("🤖 Gemini Response")
                        st.write(response.text)
                        add_to_history("assistant", response.text, current_model)
                    except Exception as e:
                        st.error(f"Gemini error: {e}")

            elif current_model == "Groq":
                st.info("ℹ️ Groq currently supports text only. The image will be ignored.")
                chat_completion = groq_client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[{"role": "user", "content": user_text_prompt}]
                )
                ai_response = chat_completion.choices[0].message.content
                st.subheader("🤖 Groq Response")
                st.write(ai_response)
                add_to_history("assistant", ai_response, current_model)
st.divider()