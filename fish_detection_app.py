import streamlit as st
from PIL import Image
import requests
from io import BytesIO
from ultralytics import YOLO

# --- Page Configuration ---
st.set_page_config(
    page_title="Fish Detection System",
    page_icon="🐟",
    layout="wide"
)

# --- Professional Dark Theme CSS ---
st.markdown("""
    <style>
    /* Full Page Background */
    [data-testid="stAppViewContainer"] {
        background-color: #0B1015 !important;
        color: #E2E8F0 !important;
    }
    
    /* Title & Subheading */
    .main-title {
        font-size: 38px;
        font-weight: 700;
        color: #FFFFFF !important;
        margin-bottom: 5px;
        margin-top: -30px;
    }
    .sub-title {
        font-size: 16px;
        color: #8899A6 !important;
        margin-bottom: 40px;
    }

    /* Style for Radio Buttons on Dark BG */
    .stRadio label {
        color: #FFFFFF !important;
        font-weight: 500;
    }

    /* Metrics box */
    .metric-container {
        padding: 25px;
        background-color: #182028;
        border: 1px solid #2D3748;
        border-radius: 12px;
        text-align: center;
        margin-top: 10px;
    }
    .metric-label { font-size: 14px; color: #94A3B8; text-transform: uppercase; font-weight: 600; letter-spacing: 1px; }
    .metric-value { font-size: 36px; font-weight: 700; color: #FFFFFF; }

    /* Buttons */
    div.stButton > button:first-child {
        background-color: #2563EB;
        color: white;
        border-radius: 8px;
        font-weight: 600;
        border: none;
        padding: 12px 30px;
        transition: 0.3s;
    }
    div.stButton > button:first-child:hover {
        background-color: #1D4ED8;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.4);
    }
    
    
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return YOLO('best.pt')

model = load_model()

st.markdown("<h1 class='main-title'>Fish Detection</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>Advanced deep learning system for precise fish species identification and localization.</p>", unsafe_allow_html=True)


st.markdown("<p style='color: #8899A6; font-size: 14px; margin-bottom: -10px;'>SOURCE MODALITY SELECTION</p>", unsafe_allow_html=True)
option = st.radio("", ('Upload from Computer', 'Use Image URL'), horizontal=True, label_visibility="collapsed")

image = None

if option == 'Upload from Computer':
    uploaded_file = st.file_uploader("Upload an Image (JPG/PNG)", type=['jpg', 'jpeg', 'png'])
    if uploaded_file is not None:
        image = Image.open(uploaded_file)

elif option == 'Use Image URL':
    url = st.text_input("Enter Image URL", placeholder="https://example.com/fish-image.jpg")
    if url:
        try:
            response = requests.get(url, timeout=10)
            image = Image.open(BytesIO(response.content))
        except Exception as e:
            st.error(f"Error loading image: {e}")

if image is not None:
    if st.button("RUN FISH DETECTION ANALYSIS"):
        col1, col2 = st.columns([1, 1], gap="large")
        
        with col1:
            st.markdown("### Fish Visualization")
            st.image(image, use_container_width=True, caption="Provided Frame")

        with col2:
            st.markdown("### Detection Analytics")
            with st.spinner("Analyzing Neural Patterns..."):
                results = model.predict(source=image, imgsz=640, conf=0.25, save=False)[0]
                
                # Result Image
                res_plotted = results.plot(line_width=3)
                st.image(res_plotted, use_container_width=True)
                
                st.divider()
                
                num_objects = len(results.boxes)
                st.markdown(f"""
                    <div class='metric-container'>
                        <p class='metric-label'>DETECTED FISH COUNT</p>
                        <p class='metric-value'>{num_objects}</p>
                    </div>
                """, unsafe_allow_html=True)
                
                if num_objects > 0:
                    st.success(f"Detections complete. Found {num_objects} target(s).")
                else:
                    st.warning("Analysis finished. No targets identified.")
else:
    st.markdown("""
        <div style='border: 1px dashed #2D3748; border-radius: 12px; padding: 80px; text-align: center; color: #4B5563; margin-top: 20px;'>
            Awaiting input stream for analysis...
        </div>
    """, unsafe_allow_html=True)