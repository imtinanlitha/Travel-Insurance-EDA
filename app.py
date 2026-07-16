import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, roc_curve, auc
import pickle
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="Travel Insurance EDA",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS
def load_css():
    try:
        with open('style.css') as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
    except FileNotFoundError:
        # Fallback CSS if file not found
        st.markdown("""
        <style>
        .main-header { font-size: 2.5rem; color: #1f77b4; text-align: center; margin-bottom: 2rem; font-weight: bold; }
        .section-header { font-size: 1.8rem; color: #2e86ab; margin-top: 2rem; margin-bottom: 1rem; font-weight: 600; }
        </style>
        """, unsafe_allow_html=True)

load_css()

@st.cache_data
def load_data():
    """Load and preprocess data"""
    try:
        df = pd.read_csv("data_travel_insurance.csv")
        
        # Data cleaning
        df = df.drop(columns=["Gender"], errors='ignore')
        df = df[df["Duration"] > 0]
        df = df[df["Age"] > 0]
        df["Claim"] = df["Claim"].map({"No": 0, "Yes": 1})
        
        return df
    except FileNotFoundError:
        st.error("File data_travel_insurance.csv tidak ditemukan!")
        return None

@st.cache_resource
def load_model():
    """Load trained model"""
    try:
        with open("travel_insurance_model.pkl", "rb") as f:
            model = pickle.load(f)
        return model
    except FileNotFoundError:
        st.warning("Model file tidak ditemukan. Beberapa fitur mungkin tidak tersedia.")
        return None

def main():
    # Header
    st.markdown("""
    <div class="main-header">
        Travel Insurance Claim Prediction
    </div>
    """, unsafe_allow_html=True)
    
    # Load data
    df = load_data()
    if df is None:
        return
    
    # Sidebar
    with st.sidebar:
        st.markdown('<div class="sidebar-title">Travel Insurance Dashboard</div>', unsafe_allow_html=True)
        sections = [
            "Data Overview",
            "Claim Distribution", 
            "Numerical Features",
            "Categorical Features",
            "Correlation Analysis",
            "Model Performance",
            "Prediction Demo"
        ]
        selected_section = st.radio(
            "Menu",
            sections,
            index=0,
            label_visibility="collapsed",
        )

    # Main content
    section_map = {
        "Data Overview": show_data_overview,
        "Claim Distribution": show_claim_distribution,
        "Numerical Features": show_numerical_analysis,
        "Categorical Features": show_categorical_analysis,
        "Correlation Analysis": show_correlation_analysis,
        "Model Performance": show_model_performance,
        "Prediction Demo": show_prediction_demo
    }
    
    section_map[selected_section](df)

def show_data_overview(df):
    st.markdown('<div class="section-header">Data Overview</div>', unsafe_allow_html=True)
    
    # Metrics cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(df):,}</div>
            <div class="metric-label">Total Records</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(df.columns)}</div>
            <div class="metric-label">Features</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        claim_count = df["Claim"].sum()
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{claim_count:,}</div>
            <div class="metric-label">Total Claims</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        claim_rate = df["Claim"].mean() * 100
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{claim_rate:.2f}%</div>
            <div class="metric-label">Claim Rate</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Data preview
    st.markdown('<div class="subsection-header">Data Preview</div>', unsafe_allow_html=True)
    with st.container():
        st.dataframe(df.head(10), use_container_width=True, height=350)
    
    # Data info dalam columns
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="subsection-header">Data Types</div>', unsafe_allow_html=True)
        dtype_df = pd.DataFrame({
            'Column': df.columns,
            'Data Type': df.dtypes
        })
        st.dataframe(dtype_df, use_container_width=True, height=400)
    
    with col2:
        st.markdown('<div class="subsection-header">Missing Values</div>', unsafe_allow_html=True)
        missing_df = pd.DataFrame({
            'Column': df.columns,
            'Missing Values': df.isnull().sum(),
            'Missing %': (df.isnull().sum() / len(df) * 100).round(2)
        })
        st.dataframe(missing_df, use_container_width=True, height=400)
    
    # Basic statistics
    st.markdown('<div class="subsection-header">Descriptive Statistics</div>', unsafe_allow_html=True)
    st.dataframe(df.describe(), use_container_width=True)

def show_claim_distribution(df):
    st.markdown('<div class="section-header">Claim Distribution Analysis</div>', unsafe_allow_html=True)
    
    # Pie chart
    st.markdown('<div class="chart-title">Claim Distribution</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    
    with col1:
        fig, ax = plt.subplots(figsize=(8, 6))
        claim_counts = df["Claim"].value_counts()
        colors = ['#66b3ff', '#ff9999']
        
        wedges, texts, autotexts = ax.pie(claim_counts.values, 
                                         labels=['No Claim', 'Claim'], 
                                         autopct='%1.1f%%',
                                         colors=colors, 
                                         startangle=90)
        
        # Style the text
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(12)
        
        ax.set_title('Claim Distribution (%)', fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        # Claim count plot
        fig, ax = plt.subplots(figsize=(10, 6))
        claim_counts = df["Claim"].value_counts()
        colors = ['#66b3ff', '#ff9999']
        
        bars = ax.bar(['No Claim (0)', 'Claim (1)'], claim_counts.values, 
                     color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        ax.set_title('Claim Distribution Count', fontsize=14, fontweight='bold', pad=20)
        ax.set_ylabel('Count', fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 100,
                   f'{int(height):,}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        st.pyplot(fig)
    
    # Claim statistics
    st.markdown('<div class="subsection-header">Claim Statistics</div>', unsafe_allow_html=True)
    claim_stats = pd.DataFrame({
        'Metric': ['Total Policies', 'Claims', 'Non-Claims', 'Claim Rate'],
        'Value': [len(df), df['Claim'].sum(), len(df) - df['Claim'].sum(), f"{df['Claim'].mean()*100:.2f}%"]
    })
    st.dataframe(claim_stats, use_container_width=True, hide_index=True)

def show_numerical_analysis(df):
    st.markdown('<div class="section-header">Numerical Features Analysis</div>', unsafe_allow_html=True)
    
    numerical_cols = ["Duration", "Net Sales", "Commision (in value)", "Age"]
    
    selected_feature = st.selectbox("Pilih Fitur Numerik", numerical_cols)
    
    # Distribution plot
    fig, ax = plt.subplots(figsize=(12, 6))
    df[selected_feature].hist(bins=30, ax=ax, alpha=0.7, color='skyblue', edgecolor='black')
    ax.set_xlabel(selected_feature, fontweight='bold')
    ax.set_ylabel('Frequency', fontweight='bold')
    ax.grid(alpha=0.3)
    ax.set_title(f'Distribution of {selected_feature}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig)
    
    # Box plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Boxplot berdasarkan Claim
    claim_data = [df[df['Claim'] == 0][selected_feature], df[df['Claim'] == 1][selected_feature]]
    box_plot = ax.boxplot(claim_data, labels=['No Claim (0)', 'Claim (1)'], patch_artist=True)
    
    # Style the boxes
    colors = ['#66b3ff', '#ff9999']
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_ylabel(selected_feature, fontweight='bold')
    ax.set_xlabel('Claim Status', fontweight='bold')
    ax.grid(alpha=0.3)
    ax.set_title(f'{selected_feature} by Claim Status', fontsize=14, fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig)
    
    # Visualisasi tambahan untuk Duration
    if selected_feature == "Duration":
        st.markdown('<div class="subsection-header">Detailed Duration Analysis</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Filter outliers 
        duration_filtered = df[df['Duration'] <= 200]
        
        sns.boxplot(x='Claim', y='Duration', data=duration_filtered, ax=ax, 
                   palette=['#66b3ff', '#ff9999'])
        ax.set_title('Duration vs Claim Status (Typical Durations)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Claim Status (0=No, 1=Yes)', fontweight='bold')
        ax.set_ylabel('Duration (days)', fontweight='bold')
        ax.grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
    
    # Statistics
    st.markdown(f'<div class="subsection-header">Statistics for {selected_feature}</div>', unsafe_allow_html=True)
    stats_df = df[selected_feature].describe().reset_index()
    stats_df.columns = ['Metric', 'Value']
    st.dataframe(stats_df, use_container_width=True)

def show_categorical_analysis(df):
    st.markdown('<div class="section-header">Categorical Features Analysis</div>', unsafe_allow_html=True)
    
    categorical_cols = ["Agency", "Agency Type", "Distribution Channel", "Product Name", "Destination"]
    
    selected_cat = st.selectbox("Pilih Fitur Kategorikal", categorical_cols)
    
    # Top categories
    st.markdown(f'<div class="chart-title">Top 10 {selected_cat}</div>', unsafe_allow_html=True)
    top_categories = df[selected_cat].value_counts().head(10)
    
    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(range(len(top_categories)), top_categories.values, 
                 color='lightcoral', alpha=0.8, edgecolor='black')
    ax.set_xlabel(selected_cat, fontweight='bold')
    ax.set_ylabel('Count', fontweight='bold')
    ax.set_xticks(range(len(top_categories)))
    ax.set_xticklabels(top_categories.index, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 10,
               f'{int(height):,}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Claim rate by category
    st.markdown(f'<div class="chart-title">Claim Rate by {selected_cat} (Top 10)</div>', unsafe_allow_html=True)
    claim_rate_by_cat = df.groupby(selected_cat)['Claim'].mean().sort_values(ascending=False).head(10)
    
    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(range(len(claim_rate_by_cat)), claim_rate_by_cat.values, 
                 color='lightgreen', alpha=0.8, edgecolor='black')
    ax.set_xlabel(selected_cat, fontweight='bold')
    ax.set_ylabel('Claim Rate', fontweight='bold')
    ax.set_xticks(range(len(claim_rate_by_cat)))
    ax.set_xticklabels(claim_rate_by_cat.index, rotation=45, ha='right')
    ax.set_ylim(0, max(claim_rate_by_cat) * 1.15)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.001,
               f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Category statistics
    st.markdown(f'<div class="subsection-header">{selected_cat} Statistics</div>', unsafe_allow_html=True)
    cat_stats = pd.DataFrame({
        'Total Categories': [df[selected_cat].nunique()],
        'Most Frequent': [df[selected_cat].mode().iloc[0]],
        'Frequency of Most Common': [df[selected_cat].value_counts().iloc[0]]
    })
    st.dataframe(cat_stats, use_container_width=True, hide_index=True)

def show_correlation_analysis(df):
    st.markdown('<div class="section-header">Correlation Analysis</div>', unsafe_allow_html=True)
    
    numerical_cols = ["Duration", "Net Sales", "Commision (in value)", "Age", "Claim"]
    corr_df = df[numerical_cols].corr()
    
    # Heatmap 
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_df, annot=True, cmap='RdYlBu', center=0, ax=ax, 
                fmt='.3f', square=True, cbar_kws={"shrink": .8},
                annot_kws={"size": 10, "weight": "bold"})
    ax.set_title('Correlation Matrix (Numerical Features)', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    st.pyplot(fig)
    
    # Scatter plots
    st.markdown('<div class="subsection-header">Scatter Plots - Relationship Analysis</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        x_axis = st.selectbox("X Axis", numerical_cols[:-1], key='x_axis')
    with col2:
        y_axis = st.selectbox("Y Axis", numerical_cols[:-1], key='y_axis')
    
    if x_axis != y_axis:
        fig = px.scatter(df, x=x_axis, y=y_axis, color='Claim',
                        color_discrete_map={0: 'blue', 1: 'red'},
                        title=f'{x_axis} vs {y_axis} by Claim Status',
                        opacity=0.6,
                        hover_data=['Age', 'Duration'])
        fig.update_layout(
            title_font_size=16,
            title_font_color="#2e86ab",
            title_x=0.5
        )
        st.plotly_chart(fig, use_container_width=True)

def show_model_performance(df):
    st.markdown('<div class="section-header">Model Performance</div>', unsafe_allow_html=True)
    
    # Load model
    model = load_model()
    
    # Model Comparison Metrics
    st.markdown('<div class="subsection-header">Model Comparison Metrics</div>', unsafe_allow_html=True)
    
    metrics_data = {
        'Model': ['Logistic Regression', 'Random Forest'],
        'Accuracy': [0.81, 0.98],
        'Recall_Claim': [0.73, 0.02],
        'Precision_Claim': [0.06, 0.10],
        'F1_Score_Claim': [0.10, 0.04],
        'ROC_AUC': [0.82, 0.72]
    }
    
    metrics_df = pd.DataFrame(metrics_data)
    st.dataframe(metrics_df, use_container_width=True)
    
    # Visual comparison
    st.markdown('<div class="chart-title">Model Performance Comparison</div>', unsafe_allow_html=True)
    
    # Recall comparison
    fig = px.bar(metrics_df, x='Model', y='Recall_Claim', 
                 title='Recall Comparison - Claim Class',
                 color='Model',
                 text='Recall_Claim',
                 color_discrete_sequence=['#1f77b4', '#ff7f0e'])
    fig.update_traces(texttemplate='%{text:.2f}', textposition='outside')
    fig.update_layout(
        title_font_size=16,
        title_x=0.5,
        showlegend=False,
        height=500
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # ROC AUC comparison
    fig = px.bar(metrics_df, x='Model', y='ROC_AUC',
                 title='ROC AUC Comparison',
                 color='Model',
                 text='ROC_AUC',
                 color_discrete_sequence=['#1f77b4', '#ff7f0e'])
    fig.update_traces(texttemplate='%{text:.2f}', textposition='outside')
    fig.update_layout(
        title_font_size=16,
        title_x=0.5,
        showlegend=False,
        height=500
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Confusion Matrices
    st.markdown('<div class="subsection-header">Confusion Matrices</div>', unsafe_allow_html=True)
    
    # Logistic Regression Confusion Matrix
    cm_lr = np.array([[7065, 1656], [37, 98]])
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', ax=ax,
               xticklabels=['Predicted 0', 'Predicted 1'],
               yticklabels=['Actual 0', 'Actual 1'],
               annot_kws={"size": 14, "weight": "bold"})
    ax.set_title('Confusion Matrix - Logistic Regression', fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Predicted Label', fontweight='bold')
    ax.set_ylabel('True Label', fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig)
    
    # Random Forest Confusion Matrix
    cm_rf = np.array([[8694, 27], [132, 3]])
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', ax=ax,
               xticklabels=['Predicted 0', 'Predicted 1'],
               yticklabels=['Actual 0', 'Actual 1'],
               annot_kws={"size": 14, "weight": "bold"})
    ax.set_title('Confusion Matrix - Random Forest', fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Predicted Label', fontweight='bold')
    ax.set_ylabel('True Label', fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig)
    
    # Final Model Explanation
    st.markdown('<div class="subsection-header">Final Model Selection</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    <h4>Model Terpilih: Logistic Regression</h4>
    
    **Alasan pemilihan:**
    - ✅ **Recall kelas klaim lebih tinggi** (0.73 vs 0.02)
    - ✅ **ROC AUC lebih baik** (0.82 vs 0.72)  
    - ✅ **Lebih stabil** untuk data tidak seimbang
    - ✅ **Mudah diinterpretasi** dan dijelaskan
    
    **Keterbatasan:**
    - Precision kelas klaim rendah (0.06) karena ketidakseimbangan data
    - Tidak dapat menangkap pola non-linear sepenuhnya
    </div>
    """, unsafe_allow_html=True)
    
    if model is not None:
        st.markdown("""
        <div class="success-box">
        ✅ Model Logistic Regression berhasil dimuat dan siap digunakan untuk prediksi
        </div>
        """, unsafe_allow_html=True)

def show_prediction_demo(df):
    st.markdown('<div class="section-header">Prediction Demo</div>', unsafe_allow_html=True)
    
    model = load_model()
    if model is None:
        st.markdown("""
        <div class="warning-box">
        Model tidak tersedia untuk demo prediction. Pastikan file 'travel_insurance_model.pkl' ada di folder.
        </div>
        """, unsafe_allow_html=True)
        return
    
    st.markdown("""
    <div class="info-box">
    Masukkan data nasabah untuk memprediksi kemungkinan klaim asuransi perjalanan:
    </div>
    """, unsafe_allow_html=True)
    
    # Input form
    with st.container():
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**Agency Information**")
            agency = st.selectbox("Agency", sorted(df["Agency"].unique()))
            agency_type = st.selectbox("Agency Type", sorted(df["Agency Type"].unique()))
            distribution_channel = st.selectbox("Distribution Channel", sorted(df["Distribution Channel"].unique()))
        
        with col2:
            st.markdown("**Product Information**")
            product_name = st.selectbox("Product Name", sorted(df["Product Name"].unique()))
            destination = st.selectbox("Destination", sorted(df["Destination"].unique()))
            duration = st.number_input("Duration (days)", min_value=1, max_value=10000, value=7, 
                                     help="Durasi perjalanan dalam hari")
        
        with col3:
            st.markdown("**Financial Information**")
            net_sales = st.number_input("Net Sales", min_value=0.0, value=50.0, step=10.0,
                                      help="Nilai penjualan bersih polis")
            commission = st.number_input("Commision (in value)", min_value=0.0, value=10.0, step=5.0,
                                       help="Komisi yang diterima agen")
            age = st.number_input("Age", min_value=18, max_value=100, value=35,
                                help="Usia pemegang polis")
    
    # Prediction button
    if st.button("Predict Claim Probability", type="primary", use_container_width=True):
        try:
            # Create input data
            input_data = pd.DataFrame({
                'Agency': [agency],
                'Agency Type': [agency_type],
                'Distribution Channel': [distribution_channel],
                'Product Name': [product_name],
                'Destination': [destination],
                'Duration': [duration],
                'Net Sales': [net_sales],
                'Commision (in value)': [commission],
                'Age': [age]
            })
            
            # Make prediction
            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0][1]
            
            st.markdown("---")
            
            # Results dengan styling
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{"✅ CLAIM" if prediction == 1 else "❌ NO CLAIM"}</div>
                    <div class="metric-label">Prediction</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{probability:.2%}</div>
                    <div class="metric-label">Claim Probability</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                risk_level = "HIGH" if probability > 0.7 else "MEDIUM" if probability > 0.3 else "LOW"
                risk_color = "red" if risk_level == "HIGH" else "orange" if risk_level == "MEDIUM" else "green"
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value" style="color: {risk_color};">{risk_level}</div>
                    <div class="metric-label">Risk Level</div>
                </div>
                """, unsafe_allow_html=True)
       
            # Probability Gauge
            st.markdown(
                '<div class="subsection-header">Claim Probability Gauge</div>',
                unsafe_allow_html=True
            )

            # Warna seragam (aman untuk light dan dark)
            ACCENT_COLOR = "#007ACC"   # biru profesional
            TEXT_COLOR   = "#007ACC"
            BAR_COLOR    = "#003366"   # biru gelap elegan

            # Nilai probability hasil prediksi
            value_percent = probability * 100   # contoh: 22.5

            # ----- RESPONSIVE SIZE SEDERHANA -----
            width_px = 800  # fallback aman

            if width_px < 500:        # mobile
                height = 260
                number_font = 48
                axis_font = 12
                title_font = 20
                margin_t = 25
                margin_b = 45

            elif width_px < 800:      # tablet / laptop kecil
                height = 300
                number_font = 56
                axis_font = 13
                title_font = 24
                margin_t = 30
                margin_b = 50

            else:                     # laptop besar / desktop
                height = 340
                number_font = 70
                axis_font = 14
                title_font = 28
                margin_t = 40
                margin_b = 60

            # ----- FIGURE GAUGE -----
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=value_percent,
                    number={
                        "suffix": "%",
                        "font": {"size": number_font - 12, "color": ACCENT_COLOR}
                    },
                    # Domain dinaikkan biar JUDUL TIDAK KEPOTONG
                    domain={'x': [0, 1], 'y': [0.22, 1]},
                    title={
                        "text": "Claim Probability",
                        "font": {"size": title_font, "color": ACCENT_COLOR}
                    },
                    gauge={
                        "axis": {
                            "range": [0, 100],
                            "tickmode": "array",
                            "tickvals": [0, 20, 40, 60, 80, 100],
                            "tickfont": {"size": axis_font, "color": TEXT_COLOR},
                            "tickcolor": TEXT_COLOR,
                            "tickwidth": 2,
                        },
                        "bar": {"color": BAR_COLOR, "thickness": 0.8},
                        "bgcolor": "rgba(0,0,0,0)",
                        "borderwidth": 2,
                        "bordercolor": "#999999",
                        "steps": [
                            {"range": [0, 30],   "color": "#b3ffb3"},
                            {"range": [30, 70],  "color": "#ffff66"},
                            {"range": [70, 100], "color": "#ff6666"},
                        ],
                        "threshold": {
                            "line": {"color": ACCENT_COLOR, "width": 6},
                            "thickness": 0.8,
                            "value": value_percent
                        }
                    }
                )
            )

            # Layout bersih
            fig.update_layout(
                height=height,
                margin=dict(l=20, r=20, t=80, b=margin_b),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"family": "Inter", "color": TEXT_COLOR}
            )

            # Tampilkan gauge
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


            # Interpretation
            st.markdown('<div class="subsection-header">Interpretasi Hasil</div>', unsafe_allow_html=True)
            if prediction == 1:
                st.markdown(f"""
                <div class="danger-box">
                <h4>⚠️ High Risk Customer</h4>
                Model Memprediksi: Nasabah berpotesi <strong>MENGAJUKAN</strong> klaim. Nasabah ini memiliki probabilitas klaim <strong>{probability:.2%}</strong>. 
                
                **Rekomendasi untuk Perusahaan:**
                - Mempertimbangkan premi yang lebih tinggi
                - Melakukan review tambahan pada polis
                - Memberikan perhatian khusus pada nasabah ini
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="success-box">
                <h4>✅ Low Risk Customer</h4>
                Model Memprediksi: Nasabah <strong>TIDAK</strong> mengajukan klaim. Nasabah ini memiliki probabilitas klaim rendah (<strong>{probability:.2%}</strong>). 
                
                **Status:**
                Termasuk dalam kategori risiko normal dan aman.
                </div>
                """, unsafe_allow_html=True)
            
        except Exception as e:
            st.markdown(f"""
            <div class="warning-box">
            ❌ <strong>Error dalam prediksi:</strong> {str(e)}
            </div>
            """, unsafe_allow_html=True)
            st.info("Pastikan model telah dilatih dengan format data yang sesuai.")

if __name__ == "__main__":
    main()