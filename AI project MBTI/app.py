import streamlit as st
import joblib
import re

# -----------------------------
# Load trained model + vectorizer
# -----------------------------
model = joblib.load("personality_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# -----------------------------
# FULL MBTI DATABASE (16 TYPES)
# -----------------------------
mbti_info = {
    "INTJ": {"name": "Architect", "meaning": "Strategic, logical thinkers who prefer planning and independence.", "traits": ["Independent", "Analytical", "Future-focused", "Logical"]},
    "INTP": {"name": "Thinker", "meaning": "Curious theoretical thinkers who love solving complex problems.", "traits": ["Curious", "Logical", "Abstract thinker", "Independent"]},
    "ENTJ": {"name": "Commander", "meaning": "Confident leaders focused on goals and efficiency.", "traits": ["Leader", "Confident", "Organized", "Decisive"]},
    "ENTP": {"name": "Debater", "meaning": "Innovative thinkers who enjoy discussions and ideas.", "traits": ["Creative", "Energetic", "Talkative", "Innovative"]},

    "INFJ": {"name": "Advocate", "meaning": "Insightful and empathetic individuals focused on meaning.", "traits": ["Empathetic", "Insightful", "Idealistic", "Private"]},
    "INFP": {"name": "Mediator", "meaning": "Idealistic and sensitive individuals guided by values.", "traits": ["Creative", "Sensitive", "Idealistic", "Reflective"]},
    "ENFJ": {"name": "Protagonist", "meaning": "Inspiring leaders who help and guide others.", "traits": ["Charismatic", "Helpful", "Social", "Leader"]},
    "ENFP": {"name": "Campaigner", "meaning": "Energetic, creative, and enthusiastic individuals.", "traits": ["Energetic", "Expressive", "Social", "Creative"]},

    "ISTJ": {"name": "Logistician", "meaning": "Responsible and organized individuals who value structure.", "traits": ["Organized", "Reliable", "Disciplined", "Practical"]},
    "ISFJ": {"name": "Defender", "meaning": "Caring and loyal individuals who protect others.", "traits": ["Caring", "Responsible", "Loyal", "Detail-oriented"]},
    "ESTJ": {"name": "Executive", "meaning": "Strong organizers who focus on rules and efficiency.", "traits": ["Leader", "Practical", "Structured", "Efficient"]},
    "ESFJ": {"name": "Consul", "meaning": "Friendly and social individuals who value harmony.", "traits": ["Friendly", "Caring", "Social", "Supportive"]},

    "ISTP": {"name": "Virtuoso", "meaning": "Practical problem solvers who enjoy hands-on work.", "traits": ["Practical", "Calm", "Analytical", "Independent"]},
    "ISFP": {"name": "Adventurer", "meaning": "Creative and artistic individuals who live in the moment.", "traits": ["Artistic", "Sensitive", "Quiet", "Flexible"]},
    "ESTP": {"name": "Entrepreneur", "meaning": "Bold and energetic risk-takers who love action.", "traits": ["Bold", "Energetic", "Practical", "Quick thinker"]},
    "ESFP": {"name": "Entertainer", "meaning": "Fun-loving and social individuals who enjoy life.", "traits": ["Social", "Fun-loving", "Energetic", "Spontaneous"]}
}

# -----------------------------
# Text cleaning
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z ]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text

# -----------------------------
# Prediction function
# -----------------------------
def predict_personality(text):
    text = clean_text(text)
    vec = vectorizer.transform([text])
    return model.predict(vec)[0]

# -----------------------------
# Generate response (UPGRADED)
# -----------------------------
def generate_response(personality):
    info = mbti_info.get(personality)

    if info:
        return f"""
🤖 AI: 🧠 I analyzed your message.

👉 Predicted Personality: **{personality} ({info['name']})**

💡 Meaning:
{info['meaning']}

👤 Key Traits:
• {info['traits'][0]}  
• {info['traits'][1]}  
• {info['traits'][2]}  
• {info['traits'][3]}  
"""
    else:
        return f"""
🤖 AI: 🧠 I analyzed your message.

👉 Predicted Personality: **{personality}**

💡 Meaning:
No detailed personality data found in database.
"""

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="🧠 MBTI Chatbot AI", layout="centered")

st.title("🤖 AI Personality Chatbot (MBTI)")
st.write("Chat with AI and discover your personality type from writing style.")

# -----------------------------
# Session memory
# -----------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -----------------------------
# Input box
# -----------------------------
user_input = st.text_input("You:")

if user_input:

    # Prediction
    personality = predict_personality(user_input)

    # Response
    bot_response = generate_response(personality)

    # Save chat
    st.session_state.chat_history.append(("You", user_input))
    st.session_state.chat_history.append(("AI", bot_response))

# -----------------------------
# Display chat history
# -----------------------------
for sender, message in st.session_state.chat_history:
    if sender == "You":
        st.markdown(f"👤 **You:** {message}")
    else:
        st.markdown(message)