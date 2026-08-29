import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import warnings

# Page configuration
st.set_page_config(
    page_title="Predictive Churn Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling
st.markdown("""
<style>
    .main {
        background-color: #0f111a;
        color: #e6e6fa;
    }
    .stButton>button {
        background: linear-gradient(135deg, #6a1b9a 0%, #ab47bc 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(171, 71, 188, 0.4);
    }
    .card {
        background-color: #1a1c29;
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 20px;
        border: 1px solid #2e3148;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .metric-value {
        font-size: 36px;
        font-weight: bold;
        color: #ab47bc;
    }
    .metric-label {
        font-size: 14px;
        color: #8c8fae;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- CACHED DATA & MODEL LOADING -----------------

@st.cache_data
def load_processed_data():
    """Loads the preprocessed features dataset."""
    df_path = "churn_prediction/data/processed_features.csv"
    if os.path.exists(df_path):
        return pd.read_csv(df_path)
    # Fallback to loading and processing if not present
    return None

@st.cache_data
def load_raw_data():
    """Loads the raw customer bank dataset."""
    raw_path = "European_Bank.csv"
    if os.path.exists(raw_path):
        return pd.read_csv(raw_path)
    return None

@st.cache_resource
def load_model(model_name):
    """Loads a trained model by name."""
    model_path = f"churn_prediction/outputs/models/{model_name.lower()}.joblib"
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

@st.cache_resource
def load_scaler():
    """Loads the fitted StandardScaler."""
    scaler_path = "churn_prediction/outputs/models/scaler.joblib"
    if os.path.exists(scaler_path):
        return joblib.load(scaler_path)
    return None

# Load resources
df_processed = load_processed_data()
df_raw = load_raw_data()
scaler = load_scaler()

# Ensure resources are available
if df_processed is None or scaler is None:
    st.error("Error: Cleaned dataset or model scaler is missing. Please run preprocessing and evaluation scripts first.")
    st.stop()

# Get model names
available_models = []
for name in ['random_forest', 'gradient_boosting', 'xgboost', 'decision_tree', 'logistic_regression']:
    if os.path.exists(f"churn_prediction/outputs/models/{name}.joblib"):
        available_models.append(name.replace('_', ' ').title())

if not available_models:
    st.error("Error: No trained models found under 'churn_prediction/outputs/models/'. Please run evaluate.py first.")
    st.stop()

# Helper function to preprocess single user input row
def preprocess_input(user_input_dict, scaler, columns_order):
    # Create DataFrame
    input_df = pd.DataFrame([user_input_dict])
    
    # Engineer features
    input_df['Balance_to_Salary_Ratio'] = input_df['Balance'] / (input_df['EstimatedSalary'] + 1)
    input_df['Product_Density'] = input_df['NumOfProducts'] / (input_df['Tenure'] + 1)
    input_df['Engagement_Product_Interaction'] = input_df['IsActiveMember'] * input_df['NumOfProducts']
    input_df['Age_Tenure_Interaction'] = input_df['Age'] * input_df['Tenure']
    
    # Categorical encoding (Geography, Gender)
    geo = user_input_dict['Geography']
    input_df['Geography_Germany'] = 1 if geo == 'Germany' else 0
    input_df['Geography_Spain'] = 1 if geo == 'Spain' else 0
    
    gender = user_input_dict['Gender']
    input_df['Gender_Male'] = 1 if gender == 'Male' else 0
    
    # Keep only target model columns in correct order
    input_df = input_df[columns_order]
    
    # Scale numerical columns
    num_cols = [
        'CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary',
        'Balance_to_Salary_Ratio', 'Product_Density', 'Engagement_Product_Interaction', 
        'Age_Tenure_Interaction'
    ]
    input_df[num_cols] = scaler.transform(input_df[num_cols])
    
    return input_df

# Column order expected by models (excluding Exited target)
features_columns = [
    'CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard', 
    'IsActiveMember', 'EstimatedSalary', 'Balance_to_Salary_Ratio', 'Product_Density', 
    'Engagement_Product_Interaction', 'Age_Tenure_Interaction', 'Geography_Germany', 
    'Geography_Spain', 'Gender_Male'
]

# ----------------- SIDEBAR NAVIGATION -----------------

st.sidebar.image("https://img.icons8.com/color/96/000000/bank.png", width=80)
st.sidebar.title("European Bank")
st.sidebar.subheader("Predictive Churn Intelligence")
st.sidebar.markdown("---")

app_mode = st.sidebar.radio(
    "Navigation",
    ["Executive Overview", "Churn Risk Calculator", "What-If Simulator", "Explainability Hub"]
)

# Model selector & threshold slider in sidebar
st.sidebar.markdown("---")
st.sidebar.subheader("Model Configuration")
selected_model_name = st.sidebar.selectbox("Active Prediction Model", available_models)
active_model_key = selected_model_name.replace(' ', '_').lower()
model = load_model(active_model_key)

threshold = st.sidebar.slider(
    "Risk Threshold", 
    min_value=0.0, 
    max_value=1.0, 
    value=0.35, 
    step=0.05,
    help="Adjust threshold to balance precision and recall. Lower threshold flags more customers (higher recall)."
)

# ----------------- EXECUTIVE OVERVIEW -----------------

if app_mode == "Executive Overview":
    st.title("🏛️ Churn Intelligence - Executive Overview")
    
    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    total_cust = len(df_raw) if df_raw is not None else 10000
    base_churn = (df_processed['Exited'].mean() * 100)
    
    with col1:
        st.markdown(f"""
        <div class="card">
            <div class="metric-label">Total Customers</div>
            <div class="metric-value">{total_cust:,}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="card">
            <div class="metric-label">Overall Churn Rate</div>
            <div class="metric-value">{base_churn:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="card">
            <div class="metric-label">Active Model</div>
            <div class="metric-value" style="font-size: 24px; color: #4fc3f7;">{selected_model_name}</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="card">
            <div class="metric-label">Decision Threshold</div>
            <div class="metric-value" style="color: #ffb74d;">{threshold:.2f}</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("---")
    
    # Main content split
    left_col, right_col = st.columns([3, 2])
    
    with left_col:
        st.subheader("📊 Probability Distribution of Churn Risk")
        st.markdown("This chart displays the predicted risk probabilities across the customer base. Use the threshold slider to adjust what probability levels flag a customer as high-risk.")
        
        # Calculate probabilities for the entire dataset
        # We drop Exited
        X_all = df_processed.drop(columns=['Exited'])
        # Scale X_all features using loaded scaler
        num_cols = [
            'CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary',
            'Balance_to_Salary_Ratio', 'Product_Density', 'Engagement_Product_Interaction', 
            'Age_Tenure_Interaction'
        ]
        X_all_scaled = X_all.copy()
        X_all_scaled[num_cols] = scaler.transform(X_all_scaled[num_cols])
        
        # Predict probabilities
        all_probs = model.predict_proba(X_all_scaled)[:, 1]
        
        # Plot distribution using Plotly
        fig_dist = px.histogram(
            x=all_probs, 
            nbins=50, 
            labels={'x': 'Predicted Churn Probability'},
            color_discrete_sequence=['#8e24aa'],
            title="Distribution of Churn Probabilities"
        )
        # Add threshold line
        fig_dist.add_vline(
            x=threshold, 
            line_dash="dash", 
            line_color="#ff9100", 
            line_width=3,
            annotation_text=f"Threshold ({threshold:.2f})", 
            annotation_position="top right"
        )
        fig_dist.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#e6e6fa",
            xaxis=dict(gridcolor="#2e3148"),
            yaxis=dict(gridcolor="#2e3148")
        )
        st.plotly_chart(fig_dist, use_container_width=True)
        
    with right_col:
        st.subheader("🏆 Global Feature Importance")
        st.markdown("Which customer indicators are driving churn predictions globally?")
        
        # Check if saved importance plot exists or compute dynamically
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feat_imp = pd.DataFrame({
                'Feature': features_columns,
                'Importance': importances
            }).sort_values(by='Importance', ascending=True)
            
            fig_imp = px.bar(
                feat_imp, 
                x='Importance', 
                y='Feature', 
                orientation='h',
                color='Importance',
                color_continuous_scale='Purples',
                title=f"Feature Importance ({selected_model_name})"
            )
            fig_imp.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#e6e6fa",
                coloraxis_showscale=False,
                xaxis=dict(gridcolor="#2e3148"),
                yaxis=dict(gridcolor="#2e3148")
            )
            st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.info("Feature importance not directly available for this model type (e.g., Logistic Regression). Go to Explainability Hub for coefficient metrics.")

# ----------------- CHURN RISK CALCULATOR -----------------

elif app_mode == "Churn Risk Calculator":
    st.title("🧮 Customer Churn Risk Calculator")
    st.markdown("Input client profile details below to predict their churn probability in real time.")
    
    with st.form("calculator_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            age = st.slider("Age", 18, 100, 38)
            geography = st.selectbox("Geography / Region", ["France", "Germany", "Spain"])
            credit_score = st.slider("Credit Score", 350, 850, 650)
            
        with col2:
            tenure = st.slider("Tenure (Years with Bank)", 0, 10, 5)
            balance = st.number_input("Account Balance (€)", min_value=0.0, max_value=500000.0, value=85000.0, step=1000.0)
            num_products = st.selectbox("Number of Products used", [1, 2, 3, 4], index=0)
            estimated_salary = st.number_input("Estimated Salary (€)", min_value=0.0, max_value=300000.0, value=110000.0, step=1000.0)
            
        with col3:
            has_cr_card_raw = st.selectbox("Has Credit Card?", ["Yes", "No"])
            is_active_raw = st.selectbox("Is Active Member?", ["Yes", "No"])
            
            has_cr_card = 1 if has_cr_card_raw == "Yes" else 0
            is_active_member = 1 if is_active_raw == "Yes" else 0
            
        submit_button = st.form_submit_button("Calculate Risk Score")
        
    if submit_button:
        # Construct input dict
        user_input = {
            'CreditScore': credit_score,
            'Age': age,
            'Tenure': tenure,
            'Balance': balance,
            'NumOfProducts': num_products,
            'HasCrCard': has_cr_card,
            'IsActiveMember': is_active_member,
            'EstimatedSalary': estimated_salary,
            'Geography': geography,
            'Gender': gender
        }
        
        # Preprocess input
        processed_input = preprocess_input(user_input, scaler, features_columns)
        
        # Prediction
        prob = model.predict_proba(processed_input)[0, 1]
        is_churn = prob >= threshold
        
        st.markdown("---")
        
        res_col1, res_col2 = st.columns([1, 1])
        
        with res_col1:
            st.subheader("Prediction Result")
            if is_churn:
                st.error(f"🚨 **HIGH RISK** (Churn probability: {prob*100:.1f}%)")
                st.markdown(f"The customer's risk score of **{prob*100:.1f}%** meets or exceeds the active retention trigger threshold of **{threshold*100:.0f}%**.")
            else:
                st.success(f"✅ **LOW RISK / RETAINED** (Churn probability: {prob*100:.1f}%)")
                st.markdown(f"The customer's risk score of **{prob*100:.1f}%** is safely below the retention trigger threshold of **{threshold*100:.0f}%**.")
                
            # Gauge chart for probability
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = prob * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Churn Probability (%)", 'font': {'size': 20, 'color': "#e6e6fa"}},
                gauge = {
                    'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#e6e6fa"},
                    'bar': {'color': "#ef5350" if is_churn else "#66bb6a"},
                    'bgcolor': "#1a1c29",
                    'borderwidth': 2,
                    'bordercolor': "#2e3148",
                    'steps': [
                        {'range': [0, threshold*100], 'color': 'rgba(102, 187, 106, 0.15)'},
                        {'range': [threshold*100, 100], 'color': 'rgba(239, 83, 80, 0.15)'}
                    ],
                    'threshold': {
                        'line': {'color': "#ff9100", 'width': 4},
                        'thickness': 0.75,
                        'value': threshold * 100
                    }
                }
            ))
            fig_gauge.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#e6e6fa",
                height=250,
                margin=dict(l=10, r=10, t=40, b=10)
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

        with res_col2:
            st.subheader("Client Factors vs Bank Averages")
            st.markdown("Comparing this customer's continuous inputs to average values in our customer database.")
            
            # Simple bar comparison
            avg_df = pd.DataFrame({
                'Indicator': ['Age', 'Credit Score', 'Tenure', 'Account Balance (€)', 'Estimated Salary (€)'],
                'This Customer': [age, credit_score, tenure, balance, estimated_salary],
                'Average Customer': [40.0, 650.5, 5.0, 76485.88, 100090.23] # baseline values
            })
            
            fig_comp = go.Figure()
            fig_comp.add_trace(go.Bar(
                y=avg_df['Indicator'],
                x=avg_df['This Customer'],
                name='This Customer',
                orientation='h',
                marker_color='#ab47bc'
            ))
            fig_comp.add_trace(go.Bar(
                y=avg_df['Indicator'],
                x=avg_df['Average Customer'],
                name='Average Bank Average',
                orientation='h',
                marker_color='#4fc3f7'
            ))
            fig_comp.update_layout(
                barmode='group',
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#e6e6fa",
                margin=dict(l=10, r=10, t=10, b=10),
                height=280
            )
            st.plotly_chart(fig_comp, use_container_width=True)

# ----------------- WHAT-IF SIMULATOR -----------------

elif app_mode == "What-If Simulator":
    st.title("🔄 What-If Scenario Simulator")
    st.markdown("Select a real customer profile from the dataset and explore how changes in their engagement or product choices affect their churn risk instantly.")
    
    # Select customer
    if df_raw is not None:
        # Select customer by surname/idx
        st.subheader("1. Select Customer Profile")
        
        # Display top 100 for choice
        options_list = []
        for idx in range(min(200, len(df_raw))):
            surname = df_raw.loc[idx, 'Surname']
            cid = df_raw.loc[idx, 'CustomerId']
            options_list.append(f"Row {idx+1}: {surname} (ID: {cid})")
            
        selected_option = st.selectbox("Choose client profile to load:", options_list)
        selected_idx = int(selected_option.split(":")[0].split(" ")[1]) - 1
        
        # Load customer profile
        cust_row = df_raw.iloc[selected_idx].to_dict()
        
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.info(f"""
            **Current Profile Details:**
            *   **Name/ID**: {cust_row['Surname']} ({cust_row['CustomerId']})
            *   **Geography / Gender**: {cust_row['Geography']} / {cust_row['Gender']}
            *   **Age / Credit Score**: {cust_row['Age']} yrs / {cust_row['CreditScore']} points
            *   **Account Balance**: €{cust_row['Balance']:,.2f}
            *   **Estimated Salary**: €{cust_row['EstimatedSalary']:,.2f}
            """)
        with col_c2:
            st.info(f"""
            **Product & Engagement Details:**
            *   **Tenure**: {cust_row['Tenure']} years
            *   **Products**: {cust_row['NumOfProducts']}
            *   **Has Credit Card?**: {'Yes' if cust_row['HasCrCard'] == 1 else 'No'}
            *   **Active Member?**: {'Yes' if cust_row['IsActiveMember'] == 1 else 'No'}
            *   **Actual Exit Status**: {'EXITED / CHURNED' if cust_row['Exited'] == 1 else 'RETAINED / ACTIVE'}
            """)
            
        st.markdown("---")
        st.subheader("2. Simulate What-If Scenarios")
        st.markdown("Modify the retention and product settings below to simulate the outcome of targeting this customer with campaigns:")
        
        sim_col1, sim_col2 = st.columns(2)
        
        with sim_col1:
            sim_active_raw = st.selectbox(
                "Simulated Engagement (IsActiveMember)", 
                ["No", "Yes"], 
                index=int(cust_row['IsActiveMember'])
            )
            sim_active = 1 if sim_active_raw == "Yes" else 0
            
        with sim_col2:
            sim_products = st.selectbox(
                "Simulated Product Count (NumOfProducts)",
                [1, 2, 3, 4],
                index=int(cust_row['NumOfProducts'] - 1)
            )
            
        # Get baseline prediction
        base_input_dict = {
            'CreditScore': cust_row['CreditScore'],
            'Age': cust_row['Age'],
            'Tenure': cust_row['Tenure'],
            'Balance': cust_row['Balance'],
            'NumOfProducts': cust_row['NumOfProducts'],
            'HasCrCard': cust_row['HasCrCard'],
            'IsActiveMember': cust_row['IsActiveMember'],
            'EstimatedSalary': cust_row['EstimatedSalary'],
            'Geography': cust_row['Geography'],
            'Gender': cust_row['Gender']
        }
        base_processed = preprocess_input(base_input_dict, scaler, features_columns)
        base_prob = model.predict_proba(base_processed)[0, 1]
        
        # Get simulated prediction
        sim_input_dict = base_input_dict.copy()
        sim_input_dict['IsActiveMember'] = sim_active
        sim_input_dict['NumOfProducts'] = sim_products
        sim_processed = preprocess_input(sim_input_dict, scaler, features_columns)
        sim_prob = model.predict_proba(sim_processed)[0, 1]
        
        # Display comparison
        st.markdown("### Simulation Comparison")
        comp_col1, comp_col2, comp_col3 = st.columns(3)
        
        with comp_col1:
            st.metric(
                label="Baseline Churn Probability",
                value=f"{base_prob * 100:.1f}%",
                delta=f"Above threshold" if base_prob >= threshold else "Safe",
                delta_color="inverse"
            )
        with comp_col2:
            st.metric(
                label="Simulated Churn Probability",
                value=f"{sim_prob * 100:.1f}%",
                delta=f"{sim_prob - base_prob:+.1%}",
                delta_color="normal"
            )
        with comp_col3:
            st.metric(
                label="Retention Risk Status Change",
                value="FLAGGED / RISK" if sim_prob >= threshold else "RETAINED / SAFE",
                delta="Improved" if (sim_prob < threshold and base_prob >= threshold) else ("No Change" if (sim_prob >= threshold) == (base_prob >= threshold) else "Worsened"),
                delta_color="normal"
            )
            
        # Visual explanation bar
        fig_sim = go.Figure()
        fig_sim.add_trace(go.Bar(
            name='Churn Probability',
            x=['Original Base Case', 'Simulated Scenario'],
            y=[base_prob*100, sim_prob*100],
            marker_color=['#b39ddb', '#7b1fa2'],
            text=[f"{base_prob*100:.1f}%", f"{sim_prob*100:.1f}%"],
            textposition='auto',
            width=[0.4, 0.4]
        ))
        # Threshold horizontal line
        fig_sim.add_shape(
            type="line",
            x0=-0.5, y0=threshold*100, x1=1.5, y1=threshold*100,
            line=dict(color="#ff9100", width=3, dash="dash")
        )
        fig_sim.add_annotation(
            x=0.5, y=threshold*100,
            text=f"Action Threshold ({threshold*100:.0f}%)",
            showarrow=False,
            yshift=10,
            font=dict(color="#ff9100", size=12)
        )
        fig_sim.update_layout(
            title="Comparison of Customer Churn Probabilities",
            yaxis_title="Risk Probability (%)",
            yaxis_range=[0, 100],
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#e6e6fa"
        )
        st.plotly_chart(fig_sim, use_container_width=True)

# ----------------- EXPLAINABILITY HUB -----------------

elif app_mode == "Explainability Hub":
    st.title("🧠 Churn Explainability Hub")
    st.markdown("Analyze how features affect model outputs globally and locally using pre-generated explainability reports.")
    
    tab1, tab2, tab3 = st.tabs(["Global Feature Impacts", "Individual SHAP Stories", "Partial Dependence Trends"])
    
    with tab1:
        st.subheader("Global Feature Importance Mapping")
        st.markdown("The SHAP global summary plot shows the magnitude and direction of feature effects on predictions. Features at the top have the largest impact. Red dots indicate high feature values, while blue dots indicate low values.")
        
        summary_plot_path = "churn_prediction/outputs/plots/shap_summary_plot.png"
        if os.path.exists(summary_plot_path):
            st.image(summary_plot_path, caption="SHAP Global Feature Impact Plot (Class 1 - Churn)", use_container_width=True)
        else:
            st.info("SHAP summary plot image not found. Please run the explainability.py script to generate it.")
            
    with tab2:
        st.subheader("Waterfall Explanation Examples")
        st.markdown("Waterfall plots show how individual client inputs push predictions relative to the base value (average model prediction). Red arrows push predictions higher (increasing risk), while blue arrows pull them lower.")
        
        col_w1, col_w2 = st.columns(2)
        
        with col_w1:
            st.markdown("### High-Risk Customer Example")
            wf_high_path = "churn_prediction/outputs/plots/shap_waterfall_high_risk.png"
            if os.path.exists(wf_high_path):
                st.image(wf_high_path, caption="Waterfall Plot: High-Risk Profile", use_container_width=True)
            else:
                st.info("High-risk waterfall plot image not found.")
                
        with col_w2:
            st.markdown("### Low-Risk Customer Example")
            wf_low_path = "churn_prediction/outputs/plots/shap_waterfall_low_risk.png"
            if os.path.exists(wf_low_path):
                st.image(wf_low_path, caption="Waterfall Plot: Low-Risk Profile", use_container_width=True)
            else:
                st.info("Low-risk waterfall plot image not found.")
                
    with tab3:
        st.subheader("Partial Dependence Plots (PDP)")
        st.markdown("PDPs show the marginal effect of one or two features on the predicted outcome of a machine learning model, holding other features constant. This indicates the functional shape (e.g., linear, non-linear) of relationships.")
        
        pdp_path = "churn_prediction/outputs/plots/pdp_plots.png"
        if os.path.exists(pdp_path):
            st.image(pdp_path, caption="Partial Dependence Plots (Age, Balance, NumOfProducts)", use_container_width=True)
        else:
            st.info("PDP plot image not found. Run explainability.py to generate it.")
