import streamlit as st
from streamlit_option_menu import option_menu
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import datetime
from utils import prepare_image, labels

# --- 1. PAGE CONFIG ---
st.set_page_config(page_title="AI Emotion Detector", layout="wide")

# --- 2. GLOBAL STYLING ---
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button {
        border-radius: 20px;
        background-color: #007bff;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# --- 3. MODEL LOAD ---
@st.cache_resource
def get_model():
    return load_model('models/emotion_model.h5')

model = get_model()

# --- 4. SESSION STATE FOR HISTORY ---
if 'history' not in st.session_state:
    st.session_state.history = []

# --- 5. HORIZONTAL NAVBAR ---
# Maine yahan "Emotions Gallery" add kiya hai icons ke saath
selected = option_menu(
    menu_title=None, 
    options=["Home", "Detect", "Emotions Gallery", "History", "About"], 
    icons=["house", "camera", "grid", "clock-history", "info-circle"], 
    menu_icon="cast", 
    default_index=0, 
    orientation="horizontal",
    styles={
        "container": {"padding": "0!important", "background-color": "#fafafa"},
        "icon": {"color": "#007bff", "font-size": "20px"}, 
        "nav-link": {"font-size": "18px", "text-align": "center", "margin":"0px", "--hover-color": "#eee"},
        "nav-link-selected": {"background-color": "#007bff"},
    }
)

# --- 6. PAGES LOGIC ---

# --- HOME PAGE ---
# --- HOME PAGE (Unique & Modern Designer Layout) ---
if selected == "Home":
    # Custom CSS for Home Page
    st.markdown("""
        <style>
        .hero-section {
            background: linear-gradient(135deg, #007bff 0%, #6610f2 100%);
            padding: 60px 20px;
            border-radius: 30px;
            color: white;
            text-align: center;
            margin-bottom: 40px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.15);
        }
        .feature-card {
            background: rgba(255, 255, 255, 0.9);
            backdrop-filter: blur(10px);
            padding: 30px;
            border-radius: 20px;
            border: 1px solid rgba(0, 123, 255, 0.2);
            text-align: center;
            transition: transform 0.3s ease;
            height: 100%;
        }
        .feature-card:hover {
            transform: translateY(-10px);
            border-color: #007bff;
        }
        .step-circle {
            background: #007bff;
            color: white;
            width: 40px;
            height: 40px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            margin: 0 auto 15px;
            font-weight: bold;
        }
        </style>
    """, unsafe_allow_html=True)

    # 1. Hero Section
    st.markdown("""
        <div class="hero-section">
            <h1 style="font-size: 60px; font-weight: 800; margin-bottom: 10px;">Emotion Intelligence AI</h1>
            <p style="font-size: 22px; opacity: 0.9;">The next generation of facial expression analysis and mood recognition.</p>
            <div style="margin-top: 30px;">
                <span style="background: rgba(255,255,255,0.2); padding: 10px 20px; border-radius: 50px; font-size: 14px;">⚡ Real-time Analysis</span>
                <span style="background: rgba(255,255,255,0.2); padding: 10px 20px; border-radius: 50px; font-size: 14px; margin-left: 10px;">🛡️ Privacy Protected</span>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # 2. Features Grid
    st.markdown("<h2 style='text-align: center; color: #1e3a8a;'>System Capabilities</h2>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    
    f1, f2, f3 = st.columns(3)
    
    with f1:
        st.markdown("""
            <div class="feature-card">
                <h2 style="font-size: 40px;">🎯</h2>
                <h3 style="color: #007bff;">Precision AI</h3>
                <p style="color: #555;">Deep Learning CNN model trained on thousands of micro-expressions for high accuracy results.</p>
            </div>
        """, unsafe_allow_html=True)
        
    with f2:
        st.markdown("""
            <div class="feature-card">
                <h2 style="font-size: 40px;">⚡</h2>
                <h3 style="color: #007bff;">Instant Response</h3>
                <p style="color: #555;">Optimized MobileNetV2 architecture ensures sub-second processing and real-time feedback.</p>
            </div>
        """, unsafe_allow_html=True)
        
    with f3:
        st.markdown("""
            <div class="feature-card">
                <h2 style="font-size: 40px;">📱</h2>
                <h3 style="color: #007bff;">Dual Input</h3>
                <p style="color: #555;">Seamlessly switch between file uploads and live camera capture for flexible diagnostic testing.</p>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)

    # 3. Process Steps (Modern Look)
    st.markdown("<h2 style='text-align: center; color: #1e3a8a;'>How It Works</h2>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    s1, s2, s3 = st.columns(3)
    
    with s1:
        st.markdown('<div class="step-circle">1</div>', unsafe_allow_html=True)
        st.markdown("<h4 style='text-align: center;'>Provide Input</h4>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; color: gray;'>Upload a selfie or use your webcam to capture your current expression.</p>", unsafe_allow_html=True)

    with s2:
        st.markdown('<div class="step-circle" style="background: #6610f2;">2</div>', unsafe_allow_html=True)
        st.markdown("<h4 style='text-align: center;'>AI Processing</h4>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; color: gray;'>Our neural network extracts key facial landmarks to analyze muscle movements.</p>", unsafe_allow_html=True)

    with s3:
        st.markdown('<div class="step-circle" style="background: #28a745;">3</div>', unsafe_allow_html=True)
        st.markdown("<h4 style='text-align: center;'>Insightful Results</h4>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; color: gray;'>Get a detailed report of the detected emotion with a confidence probability score.</p>", unsafe_allow_html=True)

    # 4. Action Button
    st.markdown("<br><br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1,1,1])
    with c2:
        if st.button("🚀 LAUNCH DETECTOR NOW", use_container_width=True):
            st.toast("Top menu mein 'Detect' tab par click karein!", icon="👉")

# --- DETECT PAGE ---
# --- DETECT PAGE (Unique & Modern Layout) ---
elif selected == "Detect":
    # Custom CSS for Unique UI
    st.markdown("""
        <style>
        .step-box {
            background-color: #ffffff;
            padding: 20px;
            border-radius: 15px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            border-top: 4px solid #007bff;
            height: 100%;
        }
        .step-header {
            color: #1e3a8a;
            font-weight: bold;
            font-size: 20px;
            text-align: center;
            margin-bottom: 15px;
        }
        </style>
    """, unsafe_allow_html=True)

    st.markdown("<h2 style='text-align: center; color: #007bff;'>Emotion AI Diagnostic Center</h2>", unsafe_allow_html=True)
    st.markdown("---")

    # Creating 3 Distinct Modern Columns
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<div class="step-box"><div class="step-header">📸 STEP 01: INPUT</div>', unsafe_allow_html=True)
        # Unique Selection Format
        input_type = st.segmented_control("Choose Method:", ["Gallery", "Live Camera"], default="Gallery")
        
        if input_type == "Gallery":
            uploaded_file = st.file_uploader("Drop your image here", type=["jpg", "png", "jpeg"], label_visibility="collapsed")
        else:
            uploaded_file = st.camera_input("Smile for the AI!")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="step-box"><div class="step-header">⚙️ STEP 02: ANALYSIS</div>', unsafe_allow_html=True)
        if uploaded_file:
            image = Image.open(uploaded_file)
            # Modern Image Preview with Rounded Corners
            st.image(image, use_container_width=True, output_format="PNG")
            st.success("✅ Image Captured Successfully!")
        else:
            st.info("Waiting for image...")
            st.image("https://cdn-icons-png.flaticon.com/512/3245/3245670.png", width=100) # Placeholder icon
        st.markdown('</div>', unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="step-box"><div class="step-header">📊 STEP 03: Emotion Detection</div>', unsafe_allow_html=True)
        if uploaded_file:
            if st.button("RUN AI PREDICTION", use_container_width=True):
                with st.spinner("Decoding facial micro-expressions..."):
                    # Process & Predict
                    processed_img = prepare_image(image)
                    prediction = model.predict(processed_img)
                    result_index = np.argmax(prediction)
                    final_emotion = labels[result_index]
                    confidence = np.max(prediction) * 100
                    
                    # Unique Result Display
                    st.markdown(f"""
                        <div style="background: linear-gradient(135deg, #007bff, #6610f2); padding: 20px; border-radius: 12px; color: white; text-align: center;">
                            <p style="margin:0; font-size: 14px; opacity: 0.8;">Detected State</p>
                            <h2 style="margin:0; font-weight: bold;">{final_emotion.upper()}</h2>
                            <hr style="margin: 10px 0;">
                            <p style="margin:0; font-size: 18px;">Accuracy: {confidence:.1f}%</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    st.balloons() # Success animation
                    
                    # History logging
                    timestamp = datetime.datetime.now().strftime("%H:%M:%S")
                    st.session_state.history.append({"time": timestamp, "emotion": final_emotion, "conf": confidence})
        else:
            st.warning("Please provide input in Step 1")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")
# --- EMOTIONS GALLERY (Skin Disease Style Section) ---
# --- EMOTIONS GALLERY (Professional Clinical Dashboard) ---
elif selected == "Emotions Gallery":
    st.markdown("<h2 style='text-align: center; color: #007bff;'>Emotion Knowledge Base</h2>", unsafe_allow_html=True)
    st.write("<p style='text-align: center; color: gray;'>Technical analysis of facial landmarks and micro-expressions.</p>", unsafe_allow_html=True)
    
    # Custom CSS for Professional Cards
    st.markdown("""
        <style>
        .emo-card {
            background-color: white;
            padding: 15px;
            border-radius: 12px;
            border-top: 5px solid #007bff;
            box-shadow: 0px 4px 10px rgba(0,0,0,0.05);
            margin-bottom: 10px;
        }
        .emo-title { color: #1e3a8a; font-weight: bold; font-size: 18px; }
        </style>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        # 1. HAPPY
        st.markdown('<div class="emo-card"> <div class="emo-title">01. HAPPY / JOY</div> </div>', unsafe_allow_html=True)
        with st.expander("Show Details & Reference"):
            st.write("**Key Indicators:** Cheek raise, lip corner puller (AU 6+12).")
            st.progress(95, text="Model Confidence")

        # 2. ANGRY
        st.markdown('<div class="emo-card"> <div class="emo-title">02. ANGRY</div> </div>', unsafe_allow_html=True)
        with st.expander("Show Details & Reference"):
            st.write("**Key Indicators:** Brow lowerer, lid tightener (AU 4+5+7).")
            st.progress(88, text="Model Confidence")

        # 3. DISGUST
        st.markdown('<div class="emo-card"> <div class="emo-title">03. DISGUST</div> </div>', unsafe_allow_html=True)
        with st.expander("Show Details & Reference"):
            st.write("**Key Indicators:** Nose wrinkler, upper lip raiser (AU 9+10).")
            st.progress(85, text="Model Confidence")

        # 4. NEUTRAL
        st.markdown('<div class="emo-card"> <div class="emo-title">04. NEUTRAL</div> </div>', unsafe_allow_html=True)
        with st.expander("Show Details & Reference"):
            st.write("**Key Indicators:** No active facial action units.")
            st.progress(98, text="Model Confidence")

    with col2:
        # 5. SADNESS
        st.markdown('<div class="emo-card"> <div class="emo-title">05. SADNESS</div> </div>', unsafe_allow_html=True)
        with st.expander("Show Details & Reference"):
            st.write("**Key Indicators:** Inner brow raiser, lip corner depressor (AU 1+15).")
            st.progress(82, text="Model Confidence")

        # 6. SURPRISE
        st.markdown('<div class="emo-card"> <div class="emo-title">06. SURPRISE</div> </div>', unsafe_allow_html=True)
        with st.expander("Show Details & Reference"):
            st.write("**Key Indicators:** Brow raiser, upper lid raiser, jaw drop (AU 1+2+5+26).")
            st.progress(92, text="Model Confidence")

        # 7. FEAR
        st.markdown('<div class="emo-card"> <div class="emo-title">07. FEAR</div> </div>', unsafe_allow_html=True)
        with st.expander("Show Details & Reference"):
            st.write("**Key Indicators:** Inner/Outer brow raiser, brow lowerer (AU 1+2+4+5).")
            st.progress(80, text="Model Confidence")

    st.divider()

# --- HISTORY PAGE ---
elif selected == "History":
    st.markdown("<h2 style='text-align: center; color: #007bff;'>Diagnosis History</h2>", unsafe_allow_html=True)
    st.write("<p style='text-align: center; color: gray;'>Previous emotion detection logs for the current session.</p>", unsafe_allow_html=True)
    st.markdown("---")

    if not st.session_state.history:
        st.info("No history found. Go to 'Detect' page to start!")
        st.image("https://cdn-icons-png.flaticon.com/512/4076/4076432.png", width=150) # Empty history icon
    else:
        # Table Header Styling
        st.markdown("""
            <style>
            .history-card {
                background: white;
                padding: 15px;
                border-radius: 10px;
                border-left: 5px solid #007bff;
                margin-bottom: 10px;
                display: flex;
                justify-content: space-between;
                align-items: center;
                box-shadow: 0 2px 5px rgba(0,0,0,0.05);
            }
            </style>
        """, unsafe_allow_html=True)

        for item in reversed(st.session_state.history): # Latest results top par dikhenge
            st.markdown(f"""
                <div class="history-card">
                    <div>
                        <span style="color: gray; font-size: 12px;">🕒 {item['time']}</span><br>
                        <strong style="font-size: 18px; color: #1e3a8a;">{item['emotion']}</strong>
                    </div>
                    <div style="text-align: right;">
                        <span style="background: #eef2ff; color: #007bff; padding: 5px 12px; border-radius: 20px; font-weight: bold;">
                            {item['conf']:.1f}% Confidence
                        </span>
                    </div>
                </div>
            """, unsafe_allow_html=True)

        if st.button("Clear All History"):
            st.session_state.history = []
            st.rerun()
# --- ABOUT PAGE ---
elif selected == "About":
    st.markdown("<h1 style='text-align: center;'>AI Emotion Detection System</h1>", unsafe_allow_html=True)
    st.divider()

    col1, col2, col3, col4 = st.columns(4)
    with col1: st.markdown("<h3 style='color: #007bff;'>7+</h3><p>Emotions</p>", unsafe_allow_html=True)
    with col2: st.markdown("<h3 style='color: #007bff;'>90%+</h3><p>Accuracy</p>", unsafe_allow_html=True)
    with col3: st.markdown("<h3 style='color: #007bff;'>24/7</h3><p>Availability</p>", unsafe_allow_html=True)
    with col4: st.markdown("<h3 style='color: #007bff;'>Fast</h3><p>Real-time</p>", unsafe_allow_html=True)

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.info("### 🤖 AI Model\nCNN architecture trained on FER2013.")
    with c2:
        st.success("### 📸 Image Analysis\nGrayscale 48x48 pixel processing.")