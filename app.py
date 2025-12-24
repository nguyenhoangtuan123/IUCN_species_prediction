"""
IUCN Species Population Trend Prediction
Model: LightGBM + TF-IDF | Accuracy: ~94%
"""
import streamlit as st
import joblib
import numpy as np
from pathlib import Path

st.set_page_config(
    page_title="IUCN Species Prediction",
    page_icon="🐾",
    layout="wide"
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / 'FINAL_MODEL_LightGBM_TFIDF.pkl'
VECTORIZER_PATH = BASE_DIR / 'tfidf_vectorizer.pkl'

@st.cache_resource
def load_model():
    try:
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        return model, vectorizer
    except Exception as e:
        st.error(f"❌ Error: {e}")
        return None, None

model, vectorizer = load_model()

LABELS = {
    0: {"name": "Decreasing", "icon": "📉"},
    1: {"name": "Stable", "icon": "➡️"},
    2: {"name": "Increasing", "icon": "📈"}
}

st.title("🌍 IUCN Species Population Trend Prediction")
st.markdown("**Model:** LightGBM + TF-IDF | **Accuracy:** ~94%")
st.markdown("---")

st.header("📝 Species Information")

# Numeric Features - 5 cột thẳng hàng
st.subheader("🔢 Numeric Features")
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    depth = st.number_input(
        "🌊 Depth (m)", 
        min_value=0, 
        max_value=11000, 
        value=0,
        help="Minimum depth where species is found"
    )

with col2:
    gen_length = st.number_input(
        "⏳ Generation (yrs)",
        min_value=0.0,
        max_value=200.0,
        value=5.0,
        step=0.5,
        help="Average generation time in years"
    )

with col3:
    mature = st.number_input(
        "👥 Mature Indiv.",
        min_value=0.0,
        max_value=1e9,
        value=10000.0,
        step=1000.0,
        format="%.0f",
        help="Estimated number of mature individuals"
    )

with col4:
    countries = st.number_input(
        "🌍 Countries", 
        min_value=0, 
        max_value=250, 
        value=50,
        help="Number of countries where distributed"
    )

with col5:
    threat_len = st.number_input(
        "⚠️ Threat Length",
        min_value=0,
        max_value=5000,
        value=200,
        step=10,
        help="Character count of threat description"
    )

# Ecosystem - 3 checkbox cùng hàng
st.subheader("🏞️ Ecosystem Type")
eco1, eco2, eco3 = st.columns(3)

with eco1:
    terrestrial = st.checkbox("🌳 Terrestrial", value=False)

with eco2:
    marine = st.checkbox("🌊 Marine", value=True)

with eco3:
    freshwater = st.checkbox("💧 Freshwater", value=False)

st.markdown("### 📄 Description (Threats + Habitat + Population)")

text = st.text_area(
    "Full Description",
    value="",
    height=180,
    placeholder="""Example:

Threats: Habitat loss, deforestation, hunting, climate change.
Habitat: Tropical rainforest.
Description: Population declining rapidly. Fragmented habitats.

💡 Fill all 8 numeric fields above for best accuracy."""
)

st.markdown("---")

if st.button("🔮 Predict Population Trend", type="primary", use_container_width=True):
    if not model or not vectorizer:
        st.error("❌ Model not loaded!")
    elif not text.strip():
        st.warning("⚠️ Please enter description!")
    elif not (terrestrial or marine or freshwater):
        st.warning("⚠️ Select at least one ecosystem!")
    else:
        with st.spinner("Predicting..."):
            try:
                # 8 numeric features (exact order from training)
                numeric_features = np.array([[
                    float(depth),              # 1. depth_lower_clean
                    float(gen_length),         # 2. generation_length_years_num
                    float(mature),             # 3. number_of_mature_individuals_num
                    float(countries),          # 4. num_countries
                    float(threat_len),         # 5. threat_length
                    1 if terrestrial else 0,   # 6. is_terrestrial
                    1 if marine else 0,        # 7. is_marine
                    1 if freshwater else 0     # 8. is_freshwater
                ]])
                
                # 3000 TF-IDF features
                text_features = vectorizer.transform([text.strip()])
                
                # Combine (8 + 3000 = 3008 features)
                full_features = np.hstack((numeric_features, text_features.toarray()))
                
                # Predict
                prediction = model.predict(full_features)[0]
                probabilities = model.predict_proba(full_features)[0]
                
                # Display results
                st.markdown("---")
                st.header("🎯 Prediction Result")
                
                label = LABELS[prediction]
                confidence = probabilities[prediction] * 100
                
                col_r1, col_r2, col_r3 = st.columns([1, 2, 1])
                with col_r2:
                    st.markdown(f"""
                    <div style="text-align: center; padding: 2rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 15px; color: white;">
                        <h1 style="font-size: 4rem; margin: 0;">{label['icon']}</h1>
                        <h2 style="margin: 1rem 0;">{label['name']}</h2>
                        <p style="font-size: 1.5rem; margin: 0;">Confidence: {confidence:.1f}%</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("### 📊 Probability Distribution")
                prob_cols = st.columns(3)
                
                for idx, (prob_col, (class_id, class_info)) in enumerate(zip(prob_cols, LABELS.items())):
                    with prob_col:
                        prob = probabilities[class_id] * 100
                        st.metric(
                            label=class_info['name'],
                            value=f"{prob:.1f}%",
                            delta=f"{class_info['icon']}"
                        )
                
                with st.expander("📌 Input Summary", expanded=True):
                    eco_list = []
                    if terrestrial: eco_list.append("Terrestrial")
                    if marine: eco_list.append("Marine")
                    if freshwater: eco_list.append("Freshwater")
                    
                    st.markdown(f"""
                    **Inputs:**
                    - Depth: {depth} m
                    - Countries: {countries}
                    - Ecosystems: {', '.join(eco_list)}
                    
                    **Result:**
                    - Prediction: **{label['name']}**
                    - Confidence: **{confidence:.2f}%**
                    """)
                
            except Exception as e:
                st.error(f"❌ Error: {e}")
                import traceback
                st.code(traceback.format_exc())

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666;">
    <p>🤖 Trained on IUCN Red List data | 📈 Accuracy: ~94%</p>
</div>
""", unsafe_allow_html=True)
