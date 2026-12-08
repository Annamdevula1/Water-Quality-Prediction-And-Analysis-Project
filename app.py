import streamlit as st
import pandas as pd
import joblib
import os

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AquaSense | Water Quality Prediction",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. LOAD CUSTOM CSS
# ==========================================

def load_css():
    if os.path.exists("style.css"):
        with open("style.css", "r", encoding="utf-8") as file:
            st.markdown(
                f"<style>{file.read()}</style>",
                unsafe_allow_html=True
            )

load_css()

# ==========================================
# 3. LOAD THREE ML MODELS
# ==========================================


@st.cache_resource
def load_models():
    return {
        "Decision Tree": joblib.load("best_water_quality_model.pkl"),
        "Random Forest": joblib.load("random_forest_model.pkl"),
        "Logistic Regression": joblib.load("logistic_regression_model.pkl")
    }

try:
    models = load_models()
    model_loaded = True

except Exception as e:
    models = {}
    model_loaded = False
    model_error = str(e)

# ==========================================
# 4. REUSABLE ML MODEL CARDS
# ==========================================

def show_model_cards():

    col1, col2, col3 = st.columns(3)

    model_cards = [
        (col1, "🌳", "Decision Tree"),
        (col2, "🌲", "Random Forest"),
        (col3, "📈", "Logistic Regression")
    ]

    for col, emoji, name in model_cards:
        with col:
            st.markdown(
                f"""
                <div style="
                    background: linear-gradient(135deg, #102d46, #16466b);
                    padding: 25px 12px;
                    border: 1px solid #38bdf8;
                    border-radius: 15px;
                    text-align: center;
                    min-height: 95px;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                ">
                    <h3 style="
                        color: #7dd3fc;
                        font-size: 21px;
                        font-weight: 800;
                        margin: 0;
                    ">
                        {emoji} {name}
                    </h3>
                </div>
                """,
                unsafe_allow_html=True
            )

# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown(
        """
        <div class="sidebar-title">
            💧 AquaSense
        </div>
        <div class="sidebar-subtitle">
            SMART WATER ANALYTICS
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Water Prediction",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("### Project Information")
    st.write("**Domain:** Machine Learning")
    st.write("**Project:** Water Quality Prediction")
    st.write("**Algorithms:** 3")

    st.divider()
    st.caption("Intelligent Water Analysis")

# ==========================================
# 6. MAIN HEADER
# ==========================================

st.markdown(
    """
    <div class="main-header">
        <h1>💧 AquaSense</h1>
        <h2>Water Quality Prediction System</h2>
        <p>
            Intelligent Machine Learning Based<br>
            Water Potability Analysis
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# ==========================================
# 7. DASHBOARD
# ==========================================

if page == "Dashboard":

    st.markdown("## Welcome to AquaSense")

    st.write(
        "Analyze water quality parameters and predict "
        "whether water is potable or non-potable."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            """
            <div class="info-card">
                <h2>09</h2>
                <p>Water Quality Parameters</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div class="info-card">
                <h2>03</h2>
                <p>Machine Learning Algorithms</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            """
            <div class="info-card">
                <h2>02</h2>
                <p>Prediction Classes</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("### Machine Learning Models")
    show_model_cards()

    st.markdown("### How It Works")

    st.markdown(
        """
        <div class="content-card">

        **01 — Enter Parameters**

        Provide the nine water quality measurements.

        **02 — Select Algorithm**

        Choose one of the three trained ML models.

        **03 — Generate Prediction**

        The selected model analyzes the input values.

        **04 — View Result**

        Check the predicted Potable or Non-Potable status.

        </div>
        """,
        unsafe_allow_html=True
    )

# ==========================================
# 8. WATER PREDICTION
# ==========================================

elif page == "Water Prediction":

    st.markdown("## 🔬 Water Quality Analysis")

    st.write(
        "Enter the water quality measurements "
        "and select a Machine Learning algorithm."
    )

    selected_model = st.selectbox(
        "Select Machine Learning Algorithm",
        [
            "Decision Tree",
            "Random Forest",
            "Logistic Regression"
        ]
    )

    st.markdown("### Water Quality Parameters")

    with st.form("water_prediction_form"):

        col1, col2, col3 = st.columns(3)

        with col1:
            ph = st.number_input(
                "pH",
                min_value=0.0,
                max_value=14.0,
                value=7.0,
                step=0.1
            )

            hardness = st.number_input(
                "Hardness",
                min_value=0.0,
                value=150.0
            )

            solids = st.number_input(
                "Solids",
                min_value=0.0,
                value=20000.0
            )

        with col2:
            chloramines = st.number_input(
                "Chloramines",
                min_value=0.0,
                value=7.0
            )

            sulfate = st.number_input(
                "Sulfate",
                min_value=0.0,
                value=300.0
            )

            conductivity = st.number_input(
                "Conductivity",
                min_value=0.0,
                value=400.0
            )

        with col3:
            organic_carbon = st.number_input(
                "Organic Carbon",
                min_value=0.0,
                value=10.0
            )

            trihalomethanes = st.number_input(
                "Trihalomethanes",
                min_value=0.0,
                value=60.0
            )

            turbidity = st.number_input(
                "Turbidity",
                min_value=0.0,
                value=4.0
            )

        submitted = st.form_submit_button(
            "🔍 Predict Water Quality",
            use_container_width=True
        )

    # ======================================
    # PREDICTION RESULT
    # ======================================

    if submitted:

        if not model_loaded:
            st.error("Unable to load the model files.")
            st.code(model_error)

        else:

            input_data = pd.DataFrame(
                [[
                    ph,
                    hardness,
                    solids,
                    chloramines,
                    sulfate,
                    conductivity,
                    organic_carbon,
                    trihalomethanes,
                    turbidity
                ]],
                columns=[
                    "ph",
                    "Hardness",
                    "Solids",
                    "Chloramines",
                    "Sulfate",
                    "Conductivity",
                    "Organic_carbon",
                    "Trihalomethanes",
                    "Turbidity"
                ]
            )

            try:
                model = models[selected_model]
                prediction = model.predict(input_data)[0]

                st.divider()
                st.markdown("## Prediction Result")

                st.markdown(
                    f"**Selected Algorithm:** {selected_model}"
                )

                if prediction == 1:
                    st.markdown(
                        """
                        <div class="result-success">
                            <h2>💧 POTABLE</h2>
                            <p>The model predicts that the water is potable.</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                elif prediction == 0:
                    st.markdown(
                        """
                        <div class="result-danger">
                            <h2>⚠️ NON-POTABLE</h2>
                            <p>The model predicts that the water is non-potable.</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                else:
                    st.warning(
                        f"Unexpected prediction output: {prediction}"
                    )

                st.caption(
                    "This is a machine learning prediction, "
                    "not a laboratory certification of drinking water safety."
                )

            except Exception as e:
                st.error(f"Prediction Error: {e}")

# ==========================================
# 9. ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.markdown("## 📘 About the Project")

    st.markdown(
        """
        <div class="content-card">
            Water Quality Prediction is a Machine Learning
            project designed to analyze water quality
            parameters and predict whether water is
            potable or non-potable.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### Technologies Used")

    tech1, tech2, tech3 = st.columns(3)

    with tech1:
        st.info("🐍 Python")
        st.info("🐼 Pandas")
        st.info("🔢 NumPy")

    with tech2:
        st.info("🤖 Scikit-learn")
        st.info("🌐 Streamlit")
        st.info("📦 Joblib")

    with tech3:
        st.info("📊 Matplotlib")
        st.info("📈 Seaborn")

    st.markdown("### Machine Learning Algorithms")
    show_model_cards()

    st.markdown("### Water Quality Parameters")

    parameters = [
        "pH",
        "Hardness",
        "Solids",
        "Chloramines",
        "Sulfate",
        "Conductivity",
        "Organic Carbon",
        "Trihalomethanes",
        "Turbidity"
    ]

    for i, parameter in enumerate(parameters, start=1):
        st.write(f"{i}. {parameter}")

    st.markdown("### Prediction Classes")

    st.success("1 — Potable")
    st.error("0 — Non-Potable")

    st.warning(
        "Actual drinking water safety requires "
        "appropriate laboratory testing."
    )

# ==========================================
# 10. FOOTER
# ==========================================

st.markdown(
    """
    <div class="footer">
        <h4>💧 AquaSense</h4>
        <p>Water Quality Prediction System</p>
        <p>Powered by Machine Learning</p>
        <p>
            Developed by
            <b>Durga Prasad Annamdevula</b>
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
