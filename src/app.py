import streamlit as st
import pandas as pd
from predict import run_prediction

# Page configuration
st.set_page_config(
    page_title="User Interaction Authenticity Analyzer",
    page_icon="🛡️",
    layout="wide"
)

# Hide Streamlit menu for a cleaner, app-like look
hide_menu = """
<style>
#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
header {visibility:hidden;}
</style>
"""
st.markdown(hide_menu, unsafe_allow_html=True)


st.title("🛡️ TrueProfile: AI Interaction Authenticity Analyzer")
st.markdown("""
Welcome to the next generation of social media security. TrueProfile uses **Machine Learning** (Random Forest) 
and **Explainable AI (XAI)** to detect bot networks, fake interactions, and viral anomalies with mathematical precision.
""")

st.markdown("---")

# Use tabs for a cleaner, more modular UI
tab1, tab2 = st.tabs(["📊 Manual ML What-If Test", "📁 Batch Dataset Analyzer"])

# ---------------------------------------------------------
# Tab 1: Manual What-If ML Tester
# ---------------------------------------------------------
with tab1:
    st.header("What-If AI Simulator")
    st.markdown("Manually inject telemetry metrics to test how the Random Forest algorithm reacts in real-time. This is highly effective for examining the model's boundary conditions.")
    
    with st.form("manual_entry_form"):
        mc1, mc2, mc3 = st.columns(3)
        
        with mc1:
            m_followers = st.number_input("Followers", min_value=0, value=1500)
            m_following = st.number_input("Following", min_value=0, value=300)
            m_posts = st.number_input("Posts Count", min_value=0, value=120)
            m_age = st.number_input("Account Age (Days)", min_value=1, value=365)
            
        with mc2:
            m_views = st.number_input("Total Views (Est)", min_value=0, value=8000)
            m_likes = st.number_input("Total Likes", min_value=0, value=500)
            m_comments = st.number_input("Total Comments", min_value=0, value=45)
            
        with mc3:
            m_shares = st.number_input("Total Shares", min_value=0, value=15)
            m_saves = st.number_input("Total Saves", min_value=0, value=30)
            m_stories = st.number_input("Total Story Views", min_value=0, value=400)
            
        submit_manual = st.form_submit_button("Run ML Inference", type="primary")
        
    if submit_manual:
        # Create a single row DataFrame
        manual_data = {
            'followers': [int(m_followers)],
            'following': [int(m_following)],
            'posts_count': [int(m_posts)],
            'account_age_days': [int(m_age)],
            'views': [int(m_views)],
            'likes': [int(m_likes)],
            'comments': [int(m_comments)],
            'shares': [int(m_shares)],
            'saves': [int(m_saves)],
            'story_views': [int(m_stories)]
        }
        manual_df = pd.DataFrame(manual_data)
        
        with st.spinner("Processing Telemetry Matrix..."):
            man_result = run_prediction(manual_df)
            
        row = man_result.iloc[0]
        st.markdown("---")
        
        rc1, rc2 = st.columns([1, 2])
        
        with rc1:
            st.subheader("Authenticity Index")
            score = row['trust_score']
            risk = row['risk_level']
            prediction = row['predicted_profile_type'].upper()
            
            st.progress(max(int(score), 1))
            
            color = "green" if risk == "Low Risk" else "orange" if risk == "Medium Risk" else "red"
            st.markdown(f"### <span style='color:{color}'>{score:.1f}/100</span>", unsafe_allow_html=True)
            st.markdown(f"**Assessed Risk Layer:** {risk}")
            st.markdown(f"**AI Classification Engine:** `{prediction}`")
            
        with rc2:
            st.subheader("Explainable AI (XAI) Engine Insights")
            if risk == "Low Risk":
                st.success("The ML Engine detected organic and normal behavioral patterns.")
            elif risk == "Medium Risk":
                st.warning("The ML Engine flagged borderline anomalous behavior.")
            else:
                st.error("The ML Engine detected severe anomalies matching known bot networks.")
            
            st.markdown("#### Mathematical Drivers:")
            for reason in row['decision_explanation'].split(" | "):
                st.markdown(f"- 🔍 *{reason}*")

# ---------------------------------------------------------
# Tab 2: Batch CSV Analysis
# ---------------------------------------------------------
with tab2:
    st.header("Batch AI Analysis Engine")
    st.markdown("Upload a CSV dataset containing profile metrics to run a batch anomaly detection scan.")
    
    uploaded = st.file_uploader(
        "Upload Interaction Dataset (CSV)",
        type=["csv"],
        key="batch"
    )

    if uploaded:
        df = pd.read_csv(uploaded)
        
        with st.expander("📊 Expand to view full Raw Data Telemetry"):
            st.dataframe(df)

        if st.button("Initiate Bulk Inference", type="primary"):
            with st.spinner("Processing thousands of rows via Random Forest Classifier..."):
                result = run_prediction(df)

            st.success(f"Batch Analysis Complete! Evaluated {len(result)} profiles.")
            
            col_chart, col_metrics = st.columns([2, 1])
            
            with col_chart:
                st.subheader("Network Risk Distribution Map")
                # Clean up chart data
                risk_counts = result["risk_level"].value_counts().reset_index()
                st.bar_chart(risk_counts, x="risk_level", y="count")
                
            with col_metrics:
                st.subheader("Data Integrity Statistics")
                st.metric("Total Profiles Analyzed", len(result))
                
                avg_trust = result["trust_score"].mean()
                st.metric("Avg. Network Trust Score", f"{avg_trust:.1f}/100")
                
                high_risk = len(result[result["risk_level"] == "High Risk"])
                st.metric("Total High Risk Profiles", high_risk)
            
            st.markdown("---")
            st.subheader("Inference Report Export")
            st.dataframe(
                result[
                    [
                        "trust_score",
                        "risk_level",
                        "predicted_profile_type",
                        "decision_explanation"
                    ]
                ]
            )

            # Allows the user to download the completed predictions alongside features
            csv = result.to_csv(index=False)
            st.download_button(
                label="📥 Download Detailed Inference Logs (CSV)",
                data=csv,
                file_name="ai_batch_analysis_report.csv",
                mime="text/csv",
                type="primary"
            )