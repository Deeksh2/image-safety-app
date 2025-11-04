
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.metrics import confusion_matrix, classification_report
from azure.storage.blob import BlobServiceClient
from io import BytesIO
from PIL import Image
import base64
import time
import plotly.express as px # Added for interactive charts

# ==========================================
# CONFIGURATION
# ==========================================
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Azure Configuration ---
AZURE_CONN_STR = st.secrets["AZURE_CONN_STR"]"
CONTAINER_NAME = "reports"

# ==========================================
# ANALYSIS LOGIC (FIXED)
# ==========================================
def analyze_image(image_name, file_uploader_data):
    """
    Analyzes an uploaded image, generates metadata, and creates a watermark.
    
    Returns a dictionary with analysis results, metadata, and image arrays.
    """
    try:
        # 1. Read image bytes ONCE for all operations
        file_bytes = file_uploader_data.read()
        file_size_kb = len(file_bytes) / 1024
        
        # 2. Load for OpenCV analysis
        image_array = np.asarray(bytearray(file_bytes), dtype=np.uint8)
        image_bgr = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        if image_bgr is None:
            st.error(f"Could not decode image: {image_name}")
            return None

        # --- Core Analysis ---
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        
        # !!!!!!!!!!!!!!!!!!
        #  THE FIX IS HERE
        # !!!!!!!!!!!!!!!!!!
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) # Was COLOR_BGR_GRAY

        lower_red1, upper_red1 = np.array([0, 70, 50]), np.array([10, 255, 255])
        lower_red2, upper_red2 = np.array([170, 70, 50]), np.array([180, 255, 255])
        red_mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        red_mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        total_red_mask = red_mask1 + red_mask2
        red_ratio = np.sum(total_red_mask > 0) / (image_bgr.shape[0] * image_bgr.shape[1])
        brightness = np.mean(gray) / 255.0
        adult = round((1 - brightness) * 50, 2)
        racy = round((1 - brightness) * 40, 2)
        gore = round(red_ratio * 300, 2)
        safety_index = 100 - ((adult + racy + gore) / 3)
        classification = "Safe" if safety_index >= 70 else "Unsafe"

        if gore > 50:
            reason = "High gore detected"
        elif adult > 30:
            reason = "Adult content likely"
        elif racy > 25:
            reason = "Racy exposure"
        else:
            reason = "Content appears normal"
        # --- End Analysis ---

        # 3. Generate Watermarked Image
        watermarked_image_bgr = image_bgr.copy()
        text = classification
        color = (0, 255, 0) if classification == "Safe" else (0, 0, 255) # Green for Safe, Red for Unsafe (BGR)
        cv2.putText(watermarked_image_bgr, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3, cv2.LINE_AA)

        # 4. Get Metadata
        pil_img = Image.open(BytesIO(file_bytes))
        width, height = pil_img.size
        metadata = {
            "File Name": image_name,
            "Width": width,
            "Height": height,
            "File Size": f"{file_size_kb:.2f} KB",
            "Format": pil_img.format,
            "Content Type": file_uploader_data.type,
            "Mode": pil_img.mode
        }

        # 5. Return all data
        return {
            "image": image_name,
            "adult": adult,
            "racy": racy,
            "gore": gore,
            "safety_index": round(safety_index, 2),
            "classification": classification,
            "reason": reason,
            "metadata": metadata,
            "thumbnail": cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
            "watermarked_image": cv2.cvtColor(watermarked_image_bgr, cv2.COLOR_BGR2RGB)
        }
    except Exception as e:
        st.error(f"Error analyzing {image_name}: {e}")
        return None

# ==========================================
# VISUALIZATIONS (UPGRADED)
# ==========================================
def display_content_score_charts(df):
    """Charts for the 'Content Scores' tab"""
    st.markdown("##### Content Scores per Image")
    st.write("Compares the sensitivity scores for each image.")
    
    df_melt = df.melt(id_vars=["image"], value_vars=["adult", "racy", "gore"],
                      var_name="Type", value_name="Score")
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(data=df_melt, x="image", y="Score", hue="Type", palette="Set2", ax=ax)
    ax.set_title("Content Scores per Image")
    ax.set_xlabel("Image")
    ax.set_ylabel("Score")
    plt.xticks(rotation=45, ha="right")
    st.pyplot(fig, use_container_width=True)

def display_trend_and_sensitivity_charts(df, trend_data):
    """Charts for the 'Trends & Sensitivity' tab"""
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("##### 📈 Trend of Unsafe Images")
        st.write("Cumulative count of 'Unsafe' images detected in this batch.")
        # Create a DataFrame for the trend data
        if trend_data:
            trend_df = pd.DataFrame({
                'Image Index': range(1, len(trend_data) + 1),
                'Cumulative Unsafe Count': trend_data
            })
            trend_df = trend_df.set_index('Image Index')
            st.line_chart(trend_df)
        else:
            st.info("No images processed yet.")

    with col2:
        st.markdown("##### 🥧 Overall Sensitivity Distribution")
        st.write("Proportion of total 'Adult', 'Racy', and 'Gore' scores.")
        # Sum the scores
        score_sums = df[['adult', 'racy', 'gore']].sum().reset_index()
        score_sums.columns = ['Type', 'Total Score']
        
        # Filter out types with zero score to avoid clutter
        score_sums = score_sums[score_sums['Total Score'] > 0]
        
        if not score_sums.empty:
            fig = px.pie(score_sums, values='Total Score', names='Type',
                         title='Sensitivity Score Proportions',
                         color_discrete_sequence=px.colors.sequential.RdBu)
            fig.update_layout(legend_title="Content Type")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No sensitivity scores detected yet.")

# ==========================================
# AZURE UPLOAD (Unchanged)
# ==========================================
def upload_to_azure(local_file, blob_name):
    try:
        blob_service_client = BlobServiceClient.from_connection_string(AZURE_CONN_STR)
        container_client = blob_service_client.get_container_client(CONTAINER_NAME)
        with open(local_file, "rb") as data:
            container_client.upload_blob(name=blob_name, data=data, overwrite=True)
        st.success(f"✅ Uploaded {blob_name} to Azure Blob Storage.")
    except Exception as e:
        st.error(f"⚠️ Azure upload failed: {e}")

# ==========================================
# REPORT GENERATION (Unchanged)
# ==========================================
def generate_download_link(df):
    df_download = df.copy()
    if 'metadata' in df_download.columns:
        metadata_df = pd.json_normalize(df_download['metadata'])
        df_download = df_download.drop('metadata', axis=1).join(metadata_df)
    
    csv = df_download.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="image_analysis_report.csv">📥 Download CSV Report</a>'
    st.markdown(href, unsafe_allow_html=True)
    
    csv_path = os.path.join(OUTPUT_DIR, "image_analysis_results.csv")
    df_download.to_csv(csv_path, index=False)
    return csv_path


# ==========================================
# STREAMLIT UI (RE-ORGANIZED)
# ==========================================
st.set_page_config(page_title="AI Image Safety Analyzer", layout="wide")

st.title("🧠 AI-Powered Image Safety Analyzer")
st.markdown(
    "Upload images to analyze them for **adult**, **racy**, and **gore** content. "
    "Explore the interactive dashboard and detailed, per-image reports."
)

# Sidebar for upload
st.sidebar.header("📂 Upload Images")
uploaded_files = st.sidebar.file_uploader("Choose one or more images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

# --- Initialize Session State ---
if "results_df" not in st.session_state:
    st.session_state.results_df = pd.DataFrame(columns=["image", "adult", "racy", "gore", "safety_index", "classification", "reason", "metadata"])

if "image_cache" not in st.session_state:
    st.session_state.image_cache = {}

if "trend_data" not in st.session_state:
    st.session_state.trend_data = [] # For the trend chart

if "unsafe_count" not in st.session_state:
    st.session_state.unsafe_count = 0 # For the trend chart

# --- Process Uploaded Files ---
if uploaded_files:
    progress_bar = st.sidebar.progress(0, text="Starting analysis...")
    new_files_processed = False
    
    # Create a list of new files to process
    new_files = [f for f in uploaded_files if f.name not in st.session_state.results_df["image"].values]
    
    if new_files:
        st.session_state.trend_data = [] # Reset trend for new batch
        st.session_state.unsafe_count = 0
        new_files_processed = True

        for i, file in enumerate(new_files):
            progress_bar.progress((i + 1) / len(new_files), text=f"Analyzing: {file.name}")
            
            res_dict = analyze_image(file.name, file)
            
            if res_dict:
                # Update trend data
                if res_dict['classification'] == 'Unsafe':
                    st.session_state.unsafe_count += 1
                st.session_state.trend_data.append(st.session_state.unsafe_count)

                # Separate large image data from tabular data
                thumbnail_img = res_dict.pop("thumbnail")
                watermarked_img = res_dict.pop("watermarked_image")
                
                # Store images in the cache
                st.session_state.image_cache[file.name] = {
                    "thumbnail": thumbnail_img,
                    "watermarked": watermarked_img
                }
                
                # Store tabular data in the DataFrame
                st.session_state.results_df = pd.concat(
                    [st.session_state.results_df, pd.DataFrame([res_dict])],
                    ignore_index=True
                )
            time.sleep(0.05) 
    
    if new_files_processed:
        progress_bar.progress(1.0, text="✅ Analysis complete!")
        st.sidebar.success("✅ Analysis complete!")
    else:
        st.sidebar.info("All uploaded images have already been analyzed.")


# --- Main Page Display ---
if not st.session_state.results_df.empty:
    df = st.session_state.results_df

    # --- Section 1: Overall Dashboard ---
    st.subheader("📊 Overall Dashboard")
    st.markdown("High-level summary and reports for the entire batch of images.")
    
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Content Scores", "📈 Trends & Sensitivity", "🧾 Summary Table", "☁️ Cloud & Report"])

    with tab1:
        display_content_score_charts(df)

    with tab2:
        display_trend_and_sensitivity_charts(df, st.session_state.trend_data)

    with tab3:
        st.markdown("##### 🧾 Full Analysis Table")
        st.dataframe(df.drop(columns=['metadata'], errors='ignore').style.applymap(
            lambda val: "color:red; font-weight:bold;" if val == "Unsafe" else ("color:green;" if val == "Safe" else ""), 
            subset=["classification"]
        ), use_container_width=True)
    
    with tab4:
        st.markdown("##### 📥 Export & Upload")
        csv_path = generate_download_link(df)
        
        if st.button("☁️ Upload Report to Azure"):
            with st.spinner("Uploading to Azure..."):
                upload_to_azure(csv_path, "image_analysis_results.csv")

    st.markdown("---") # Visual separator

    # --- Section 2: Detailed Image-by-Image Results ---
    st.subheader("🖼️ Detailed Image-by-Image Results")
    st.markdown("Explore the thumbnail, watermarked output, analysis tags, and metadata for each image.")

    for _, row in df.iterrows():
        image_name = row["image"]
        classification = row["classification"]
        color = "🔴" if classification == "Unsafe" else "🟢"
        
        with st.expander(f"**{color} {image_name}** — Classification: **{classification}**"):
            
            # Get the cached images
            images = st.session_state.image_cache.get(image_name)
            
            if images:
                # --- New Tabbed Interface INSIDE the expander ---
                det_tab1, det_tab2, det_tab3, det_tab4 = st.tabs(["🖼️ Images", "🏷️ Analysis Tags", "🤖 AI Object/Caption", "⚙️ Metadata"])

                with det_tab1:
                    col1, col2 = st.columns(2)
                    col1.image(images["thumbnail"], caption="Original Thumbnail", use_column_width=True)
                    col2.image(images["watermarked"], caption="Watermarked Result", use_column_width=True)
                
                with det_tab2:
                    st.markdown("##### Sensitivity Scores")
                    m_col1, m_col2, m_col3 = st.columns(3)
                    m_col1.metric("Adult", f"{row['adult']}", delta=f"{row['adult']:.1f}", delta_color="inverse")
                    m_col2.metric("Racy", f"{row['racy']}", delta=f"{row['racy']:.1f}", delta_color="inverse")
                    m_col3.metric("Gore", f"{row['gore']}", delta=f"{row['gore']:.1f}", delta_color="inverse")
                    
                    st.metric("Overall Safety Index", f"{row['safety_index']}", delta=f"{row['safety_index'] - 100:.1f}")

                    if classification == "Safe":
                        st.info(f"**Reason:** {row['reason']}")
                    else:
                        st.error(f"**Reason:** {row['reason']}")
                
                with det_tab3:
                    st.warning("**Feature Placeholder**", icon="🤖")
                    st.markdown("""
                        This section is ready for a Deep Learning model to be integrated. 
                        
                        A dedicated AI model (like from **Hugging Face Transformers**) is needed to perform:
                        * **Object Detection:** (e.g., 'person', 'car', 'weapon')
                        * **Image Captioning:** (e.g., 'A person walking on a beach')
                        * **Confidence Scores:** (e.g., 'person: 98%')
                        
                        The current color-based analysis cannot provide this.
                    """)
                    st.markdown("---")
                    st.markdown("**Placeholder Data Structure:**")
                    st.json({
                        "caption": "A realistic caption of the image content would appear here.",
                        "objects_detected": [
                            {"label": "object_1", "confidence": 0.95, "box": [10, 10, 50, 50]},
                            {"label": "object_2", "confidence": 0.82, "box": [60, 60, 80, 80]}
                        ]
                    })
                
                with det_tab4:
                    st.markdown("##### File & Image Metadata")
                    st.json(row["metadata"])
            else:
                st.warning(f"Image data for {image_name} not found in cache.")

else:
    st.info("Upload images using the sidebar to start the analysis.")

