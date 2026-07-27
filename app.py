import streamlit as st
import numpy as np
import cv2
import pickle
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import matplotlib.pyplot as plt
from skimage.feature import hog
from skimage import exposure
import joblib
from tensorflow.keras.preprocessing.image import img_to_array
from scipy import stats
import seaborn as sns

# Set page config
st.set_page_config(
    page_title="Dysgraphia Detection App (DysNet-H)",
    page_icon="✍️",
    layout="wide"
)

# Initialize global variables
rf_model = None
scaler = None
feature_extractor = None

# Load models
@st.cache_resource
def load_models():
    global rf_model, scaler, feature_extractor
    try:
        rf_model = joblib.load('hybrid_rf_model.pkl')
        scaler = joblib.load('scaler.pkl')
        feature_extractor = load_model('feature_extractor.h5')
        return rf_model, scaler, feature_extractor
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        st.error("Please ensure all model files (hybrid_rf_model.pkl, scaler.pkl, and feature_extractor.h5) are present in the correct directory.")
        return None, None, None

# Image preprocessing
def preprocess_image(image):
    # Ensure image is in RGB format
    if len(image.shape) == 2:  # If grayscale
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif len(image.shape) == 3 and image.shape[2] == 4:  # If RGBA
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    
    # Convert to grayscale for binary processing
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # Apply adaptive thresholding
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 11, 2)
    
    # Noise removal
    kernel = np.ones((2,2), np.uint8)
    denoised = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    
    # Convert back to RGB for CNN
    denoised_rgb = cv2.cvtColor(denoised, cv2.COLOR_GRAY2RGB)
    
    return denoised_rgb

# Extract HOG features
def extract_hog_features(image):
    # Resize image to a fixed size
    resized = cv2.resize(image, (128, 128))
    
    # Extract HOG features
    features, hog_image = hog(resized, orientations=9, pixels_per_cell=(8, 8),
                            cells_per_block=(2, 2), visualize=True)
    
    return features, hog_image

# --- CNN Feature Extraction ---
def extract_deep_features(image):
    image = cv2.resize(image, (224, 224))
    image = image / 255.0
    image = np.expand_dims(image, axis=0)
    features = feature_extractor.predict(image, verbose=0)[0]
    
    # Debug information
    st.write(f"CNN features shape: {features.shape}")
    
    # Ensure we get exactly 100352 features
    if features.shape[0] != 100352:
        st.error(f"Unexpected CNN feature dimension: {features.shape[0]}")
        return None
    
    return features

# --- Handcrafted Feature Extraction ---
def extract_handcrafted_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edged = cv2.Canny(gray, 100, 200)
    moments = cv2.moments(edged)
    hu_moments = cv2.HuMoments(moments).flatten()
    mean_intensity = np.mean(gray)
    std_intensity = np.std(gray)
    
    # Debug information
    features = np.concatenate([hu_moments, [mean_intensity, std_intensity]])
    st.write(f"Handcrafted features shape: {features.shape}")
    
    return features

def visualize_features(image, contours, gray):
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Original image with contours
    axes[0,0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0,0].set_title('Original Image with Stroke Analysis')
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        axes[0,0].rectangle((x, y), (x+w, y+h), color='red', thickness=2)
    
    # Edge detection
    axes[0,1].imshow(cv2.Canny(gray, 100, 200), cmap='gray')
    axes[0,1].set_title('Edge Detection')
    
    # Intensity distribution
    sns.histplot(gray.flatten(), ax=axes[1,0], bins=50)
    axes[1,0].set_title('Intensity Distribution')
    
    # Spatial distribution heatmap
    h, w = gray.shape
    grid_h, grid_w = h//4, w//4
    spatial_map = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            cell = gray[i*grid_h:(i+1)*grid_h, j*grid_w:(j+1)*grid_w]
            spatial_map[i,j] = np.mean(cell)
    sns.heatmap(spatial_map, ax=axes[1,1], cmap='viridis')
    axes[1,1].set_title('Spatial Distribution')
    
    plt.tight_layout()
    return fig

def extract_features(image):
    global feature_extractor
    if feature_extractor is None:
        st.error("Feature extractor model not loaded. Please ensure the model files are present.")
        return None
        
    # Preprocess image
    img = cv2.resize(image, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    
    # Debug information
    st.write(f"Input shape for CNN: {img.shape}")
    
    # Extract CNN features
    cnn_features = feature_extractor.predict(img, verbose=0)
    
    # Extract handcrafted features
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Calculate handcrafted features
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Basic features
    area = cv2.contourArea(contours[0]) if contours else 0
    perimeter = cv2.arcLength(contours[0], True) if contours else 0
    aspect_ratio = float(image.shape[1])/image.shape[0]
    
    # Stroke features
    stroke_width = np.mean(binary) / 255.0
    stroke_variance = np.var(binary) / 255.0
    
    # Pressure features (approximated from intensity)
    pressure_mean = np.mean(gray)
    pressure_std = np.std(gray)
    
    # Spacing features
    spacing = np.mean(np.diff(np.where(binary > 0)[1])) if len(np.where(binary > 0)[1]) > 1 else 0
    spacing_std = np.std(np.diff(np.where(binary > 0)[1])) if len(np.where(binary > 0)[1]) > 1 else 0
    
    # Combine all features
    handcrafted_features = np.array([
        area, perimeter, aspect_ratio, stroke_width, stroke_variance,
        pressure_mean, pressure_std, spacing, spacing_std
    ])
    
    # Combine CNN and handcrafted features
    combined_features = np.concatenate([cnn_features.flatten(), handcrafted_features])
    
    return combined_features

def analyze_handwriting(image):
    # Convert to grayscale for analysis
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Calculate metrics
    metrics = {
        "Stroke Analysis": {
            "Average Stroke Width": np.mean(binary) / 255.0,
            "Stroke Width Variation": np.std(binary) / 255.0,
            "Stroke Count": len(contours)
        },
        "Pressure Analysis": {
            "Average Pressure": np.mean(gray),
            "Pressure Variation": np.std(gray),
            "Pressure Distribution": np.percentile(gray, [25, 50, 75])
        },
        "Spatial Analysis": {
            "Aspect Ratio": float(image.shape[1])/image.shape[0],
            "Writing Area": cv2.contourArea(contours[0]) if contours else 0,
            "Perimeter": cv2.arcLength(contours[0], True) if contours else 0
        }
    }
    
    # Create visualizations
    fig = plt.figure(figsize=(15, 10))
    
    # Original image with contours
    plt.subplot(2, 2, 1)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        plt.gca().add_patch(plt.Rectangle((x, y), w, h, fill=False, color='red'))
    plt.title('Stroke Analysis')
    
    # Pressure heatmap
    plt.subplot(2, 2, 2)
    plt.imshow(gray, cmap='hot')
    plt.colorbar(label='Pressure')
    plt.title('Pressure Distribution')
    
    # Stroke width visualization
    plt.subplot(2, 2, 3)
    plt.imshow(binary, cmap='gray')
    plt.title('Stroke Width Analysis')
    
    # Spatial distribution
    plt.subplot(2, 2, 4)
    h, w = gray.shape
    grid_h, grid_w = h//4, w//4
    spatial_map = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            cell = gray[i*grid_h:(i+1)*grid_h, j*grid_w:(j+1)*grid_w]
            spatial_map[i,j] = np.mean(cell)
    sns.heatmap(spatial_map, cmap='viridis', ax=plt.gca())
    plt.title('Spatial Distribution')
    
    plt.tight_layout()
    
    return metrics, fig

# Main app
def main():
    global rf_model, scaler, feature_extractor
    st.title("✍️ Dysgraphia Detection App (DysNet-H)")
    st.write("Upload a handwriting image to analyze potential dysgraphia indicators")
    
    # Load models
    rf_model, scaler, feature_extractor = load_models()
    
    if rf_model is None or scaler is None or feature_extractor is None:
        st.error("Failed to load models. Please check if all model files are present.")
        return
    
    # File uploader
    uploaded_file = st.file_uploader("Choose a handwriting image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # Read and display original image
        image = Image.open(uploaded_file)
        image = np.array(image)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Image")
            st.image(image, use_column_width=True)
        
        # Preprocess image
        processed_image = preprocess_image(image)
        
        # Extract features
        features = extract_features(processed_image)
        
        # Prepare features for model
        features = np.expand_dims(features, axis=0)
        features = scaler.transform(features)
        
        # Make prediction
        prediction = rf_model.predict_proba(features)[0]
        confidence = max(prediction) * 100
        
        # Display results
        with col2:
            st.subheader("Analysis Results")
            
            # Create a progress bar for confidence
            st.write("Confidence Score:")
            st.progress(confidence/100)
            st.write(f"{confidence:.2f}% confidence")
            
            # Display prediction
            result = "Potential Dysgraphia" if prediction[1] > prediction[0] else "Low Potential Dysgraphia"
            st.write(f"Prediction: **{result}**")
        
        # Detailed Analysis Section
        st.subheader("Detailed Analysis")
        metrics, analysis_fig = analyze_handwriting(processed_image)
        
        # Display metrics in expandable sections
        for category, values in metrics.items():
            with st.expander(f"📊 {category}"):
                for metric, value in values.items():
                    if isinstance(value, (int, float)):
                        st.metric(metric, f"{value:.2f}")
                    elif isinstance(value, np.ndarray):
                        st.write(f"{metric}: {value.tolist()}")
        
        # Display analysis visualizations
        st.pyplot(analysis_fig)
        
        # Recommendations section
        st.subheader("Recommendations")
        if prediction[1] > prediction[0]:
            st.write("""
            Based on the analysis, here are some recommendations:
            1. Consider consulting with a handwriting specialist or occupational therapist
            2. Practice writing exercises focusing on:
               - Letter formation and spacing
               - Consistent stroke width
               - Proper pressure control
            3. Use adaptive writing tools if needed
            4. Consider digital writing aids
            """)
        else:
            st.write("""
            The handwriting analysis shows typical characteristics. However, if you have concerns:
            1. Continue monitoring handwriting development
            2. Practice regular writing exercises
            3. Maintain good writing posture and grip
            """)
        
        # Feature importance visualization
        st.subheader("Feature Importance")
        feature_importance = rf_model.feature_importances_
        top_features = np.argsort(feature_importance)[-10:][::-1]
        
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(range(10), feature_importance[top_features])
        ax.set_title('Top 10 Important Features')
        ax.set_xlabel('Feature Index')
        ax.set_ylabel('Importance Score')
        st.pyplot(fig)

if __name__ == "__main__":
    main() 