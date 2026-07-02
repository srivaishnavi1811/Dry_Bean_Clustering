import streamlit as st
import pandas as pd
import numpy as np
import pickle

# 1. Page Configuration (Must be the first Streamlit command)
st.set_page_config(
    page_title="Dry Bean Clustering App",
    page_icon="🌱",
    layout="wide"
)

# 2. Optimized Function to Load Model and Scaler (Uses Caching)
@st.cache_resource
def load_ml_components():
    try:
        with open("bean_scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        with open("bean_kmeans_model.pkl", "rb") as f:
            model = pickle.load(f)
        return scaler, model
    except FileNotFoundError:
        st.error("Error: 'bean_scaler.pkl' or 'bean_kmeans_model.pkl' not found. Please export them from your notebook first.")
        return None, None

components = load_ml_components()
scaler, kmeans_model = components if components else (None, None)

# Feature list matched directly with your notebook's dataset columns
FEATURES = [
    'Area', 'Perimeter', 'MajorAxisLength', 'MinorAxisLength',
    'AspectRation', 'Eccentricity', 'ConvexArea', 'EquivDiameter', 
    'Extent', 'Solidity', 'roundness', 'Compactness', 
    'ShapeFactor1', 'ShapeFactor2', 'ShapeFactor3', 'ShapeFactor4'
]

# 3. User Interface
st.title("🌱 Dry Bean Clustering Web Application")
st.markdown("""
This app leverages a trained **K-Means Machine Learning model** to segment dry beans 
into specific clusters based on their morphological and shape features.
""")

if scaler and kmeans_model:
    
    # Organizing UI into Tabs for seamless UX
    tab1, tab2 = st.tabs(["📝 Manual Single Prediction", "📁 Bulk Batch Prediction"])
    
    # -------------------------------------------------------------
    # TAB 1: MANUAL SINGLE PREDICTION
    # -------------------------------------------------------------
    with tab1:
        st.subheader("Input the morphological features of the bean:")
        
        # Distributing fields into 4 columns for a cleaner layout
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            area = st.number_input("Area", min_value=0.0, value=28395.0, step=1.0)
            perimeter = st.number_input("Perimeter", min_value=0.0, value=610.29, step=0.1)
            major_axis = st.number_input("MajorAxisLength", min_value=0.0, value=208.17, step=0.1)
            minor_axis = st.number_input("MinorAxisLength", min_value=0.0, value=173.88, step=0.1)
            
        with col2:
            aspect_ration = st.number_input("AspectRation", min_value=0.0, value=1.19, step=0.01)
            eccentricity = st.number_input("Eccentricity", min_value=0.0, value=0.54, step=0.01)
            convex_area = st.number_input("ConvexArea", min_value=0.0, value=28715.0, step=1.0)
            equiv_diameter = st.number_input("EquivDiameter", min_value=0.0, value=190.14, step=0.1)
            
        with col3:
            extent = st.number_input("Extent", min_value=0.0, max_value=1.0, value=0.76, step=0.01)
            solidity = st.number_input("Solidity", min_value=0.0, max_value=1.0, value=0.98, step=0.01)
            roundness = st.number_input("roundness", min_value=0.0, max_value=1.0, value=0.95, step=0.01)
            compactness = st.number_input("Compactness", min_value=0.0, value=0.91, step=0.01)
            
        with col4:
            sf1 = st.number_input("ShapeFactor1", min_value=0.0, value=0.0073, format="%.5f")
            sf2 = st.number_input("ShapeFactor2", min_value=0.0, value=0.0031, format="%.5f")
            sf3 = st.number_input("ShapeFactor3", min_value=0.0, value=0.8342, format="%.4f")
            sf4 = st.number_input("ShapeFactor4", min_value=0.0, value=0.9987, format="%.4f")

        if st.button("🚀 Assign Cluster", type="primary"):
            # Structure input variables in the strict order required by the scaler
            input_data = np.array([[
                area, perimeter, major_axis, minor_axis, aspect_ration, eccentricity,
                convex_area, equiv_diameter, extent, solidity, roundness, compactness,
                sf1, sf2, sf3, sf4
            ]])
            
            # Normalize inputs using the preset Scaler
            input_scaled = scaler.transform(input_data)
            
            # Run Clustering
            cluster_pred = kmeans_model.predict(input_scaled)[0]
            
            st.success(f"### Result: The bean belongs to **Cluster {cluster_pred}**")

    # -------------------------------------------------------------
    # TAB 2: BULK BATCH PREDICTION
    # -------------------------------------------------------------
    with tab2:
        st.subheader("Predict Clusters for an Entire File")
        uploaded_file = st.file_uploader("Upload a CSV or Excel file containing the dataset columns", type=["csv", "xlsx"])
        
        if uploaded_file is not None:
            try:
                # Handle different file extensions gracefully
                if uploaded_file.name.endswith('.csv'):
                    input_df = pd.read_csv(uploaded_file)
                else:
                    input_df = pd.read_excel(uploaded_file)
                
                # Check for missing feature columns
                missing_cols = [col for col in FEATURES if col not in input_df.columns]
                
                if missing_cols:
                    st.error(f"The uploaded file is missing mandatory columns: {missing_cols}")
                else:
                    # Explicitly target and sort columns according to pipeline demands
                    processed_df = input_df[FEATURES].copy()
                    
                    # Transform and predict
                    scaled_df = scaler.transform(processed_df)
                    input_df['Predicted_Cluster'] = kmeans_model.predict(scaled_df)
                    
                    st.success("Batch clustering execution successful!")
                    
                    # Preview the first 20 rows of output dataset
                    st.dataframe(input_df.head(20))
                    
                    # Convert to downloadable CSV
                    csv = input_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download Data with Cluster Segmentations",
                        data=csv,
                        file_name='dry_bean_clustered_results.csv',
                        mime='text/csv',
                    )
            except Exception as e:
                st.error(f"An error occurred while handling the file: {e}")