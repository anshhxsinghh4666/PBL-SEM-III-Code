# AI BASED CAREER GUIDANCE SYSTEM : 


import streamlit as st
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from datetime import date
import numpy as np 

# --- CONFIGURATION ---
DATA_DIR = 'data/'
CAREER_DATA = DATA_DIR + 'career_dataset.csv'
COLLEGE_DATA = DATA_DIR + 'college_data.csv'
ROADMAP_DATA = DATA_DIR + 'roadmap_data.csv'

# --- 1. DATA LOADING & ML MODEL TRAINING (Cached for Speed) ---

@st.cache_resource 
def load_and_train_model():
    """Loads, cleans, scales data, and trains the KNN classifier."""
    
    # 1. Load Data
    try:
        df_career = pd.read_csv(CAREER_DATA)
        df_college = pd.read_csv(COLLEGE_DATA)
        df_roadmap = pd.read_csv(ROADMAP_DATA)
    except FileNotFoundError as e:
        st.error(f"Error: Required data file not found: {e}. Ensure the 'data/' folder and all three CSV files are present.")
        st.stop()
    except Exception as e:
        st.error(f"File Loading Error: Check CSV file integrity (commas, quotes, blank lines). Details: {e}")
        st.stop()
    

    # --- CRITICAL FIXES AND DATA CLEANING ---

    # FIX 1: Ensure Score column is numerical and clean NaN rows.
    try:
        # Converts 'Score' to numeric; 'coerce' turns any non-numeric text into NaN.
        df_career['Score'] = pd.to_numeric(df_career['Score'], errors='coerce')
        # Drop rows where Score is not a valid number.
        df_career = df_career.dropna(subset=['Score'])
    except Exception as e:
        st.error(f"Fatal Data Error: Score column cleaning failed. Check headers in 'career_dataset.csv'. Details: {e}")
        st.stop()
        
    # FIX 2: Force the Cutoff Rank column to be an integer.
    try:
        df_college['Min_Cutoff_Rank'] = pd.to_numeric(
            df_college['Min_Cutoff_Rank'], errors='coerce'
        ).fillna(999999).astype(int)
        
        # --- DEBUG CHECK --- 
        # Verify the data type after conversion. This should print 'int64' or similar integer type.
        # If it prints 'object', the conversion failed unexpectedly.
        print(f"DEBUG: Data type of Min_Cutoff_Rank after conversion: {df_college['Min_Cutoff_Rank'].dtype}") 
        # --- END DEBUG CHECK ---

    except Exception as e:
         st.error(f"Fatal Data Error: Cutoff Rank conversion failed. Check 'college_data.csv'. Details: {e}")
         st.stop()

    
    # --- ML PREPROCESSING ---
    
    # 1. Feature Scaling (CRITICAL for KNN)
    scaler = MinMaxScaler()
    df_career['Score_Scaled'] = scaler.fit_transform(df_career[['Score']])


    # 2. Label Encoding (Converts categorical text to numerical labels)
    le_interest = LabelEncoder()
    le_skill = LabelEncoder()
    le_career = LabelEncoder()
    
    df_career['Interest_E'] = le_interest.fit_transform(df_career['Interest'])
    df_career['Skill_E'] = le_skill.fit_transform(df_career['Skill'])
    df_career['Career_E'] = le_career.fit_transform(df_career['Career'])
    
    # 3. Training KNN Model (Using scaled score!)
    X = df_career[['Interest_E', 'Skill_E', 'Score_Scaled']]
    y = df_career['Career_E']
    
    model = KNeighborsClassifier(n_neighbors=5) 
    model.fit(X, y)
    
    # 4. Prepare UI Options
    interest_options = df_career['Interest'].unique()
    skill_options = df_career['Skill'].unique()
    df_college['Combined_Option'] = df_college['College_Name'] + ' (' + df_college['Course'] + ')'
    college_options = df_college['Combined_Option'].unique()
    
    return model, le_interest, le_skill, le_career, df_career, df_college, df_roadmap, interest_options, skill_options, college_options, scaler


# --- Load all components and display setup error if files are missing ---
try:
    model, le_interest, le_skill, le_career, df_career, df_college, df_roadmap, interest_options, skill_options, college_options, scaler = load_and_train_model()
except Exception as e:
    st.error(f"Initialization Error: Failed to load core components. Details: {e}")
    st.stop()


# --- IMPRACTICAL COMBO LOGIC ---
def check_impractical_combo(interest, skill):
    """
    Checks for highly non-traditional or specialized combinations that need explicit advice.
    Returns: (Title, Advice Message, Boolean: Hard Block Prediction)
    """
    hard_block_combos = {
        ('Bio', 'Design'): ("Highly Non-Traditional Path Detected", "While fields like scientific illustration and medical design exist, this combination has very limited general career paths. Please consider pivoting to **Bio-Informatics (Bio + Coding)** or mastering **Graphic Design (Art + Design)**."),
        ('Art', 'Analysis'): ("Extremely Rare Combination: Art + Analysis", "This highly niche path is unreliable for prediction. Focus on combining your Analysis skill with **Tech (for Data Visualization)** or your Art skill with **Design (for Graphic Designer)**."),
    }
    
    soft_advice_combos = {
        ('Commerce', 'Coding'): ("Specialized Niche Detected", "This combination suggests high-demand specialized areas like **FinTech Analysis, Quantitative Trading, or Legal Tech**."),
        ('Tech', 'Communication'): ("Power Combo Detected: Tech + Communication", "This skill set is perfect for **Technical Writing, Sales Engineering, or Project Management**. The system will predict, but keep these high-value roles in mind."),
    }

    if (interest, skill) in hard_block_combos:
        return hard_block_combos[(interest, skill)], True
    
    if (interest, skill) in soft_advice_combos:
        return soft_advice_combos[(interest, skill)], False # Allow prediction, but give advice
        
    return None, None, False # Combo is normal, proceed to ML


# --- STREAMLIT PAGE FUNCTIONS ---

def module_career_prediction():
    """Module I: Handles Career Prediction and Roadmap (ML and Roadmap Data)."""
    st.header("1️⃣ AI Career Match & Roadmap")
    st.markdown(f"Model trained on **{len(df_career)}** data points (KNN with Feature Scaling).")

    # --- INPUT FORM ---
    with st.form("career_form"):
        col1, col2 = st.columns(2)
        with col1:
            selected_interest = st.selectbox("Area of Interest", interest_options)
        with col2:
            selected_skill = st.selectbox("Primary Skill Set", skill_options)
        
        selected_score = st.slider("Academic Score (Out of 100)", min_value=50, max_value=100, value=75)
        
        predict_button = st.form_submit_button("Suggest My Career Path 🚀")

    if predict_button:
        # --- 0. CHECK FOR IMPRACTICAL COMBINATIONS ---
        advice_title, advice_message, block_prediction = check_impractical_combo(selected_interest, selected_skill)

        if block_prediction:
            st.subheader(f"❌ {advice_title}")
            st.error(advice_message)
            st.info("The prediction engine has been blocked for this highly non-traditional input for reliability.")
            return # Stop the function here.

        # --- 1. Encode user inputs (Proceed to prediction if not blocked) ---
        try:
            # Display soft advice first if present
            if advice_title:
                st.info(f"**{advice_title}:** {advice_message}")
                st.markdown("---")

            # Encode categorical inputs
            interest_num = le_interest.transform([selected_interest])[0]
            skill_num = le_skill.transform([selected_skill])[0]
            
            # Scale the score input using the fitted scaler (CRITICAL STEP)
            score_scaled = scaler.transform([[selected_score]])[0][0]
            
            user_input = pd.DataFrame({
                'Interest_E': [interest_num],
                'Skill_E': [skill_num],
                'Score_Scaled': [score_scaled]
            })
            
            # 2. Predict and Decode
            predicted_encoded_career = model.predict(user_input)
            predicted_career = le_career.inverse_transform(predicted_encoded_career)[0]
            
            st.subheader(f"✅ Predicted Career: {predicted_career}")
            st.success(f"Based on your profile, the system suggests you pursue a career as a **{predicted_career}**!")
            
            # 3. Roadmap Lookup (Rules-based feature)
            roadmap_row = df_roadmap[df_roadmap['Career'] == predicted_career]
            
            if not roadmap_row.empty:
                roadmap_data = roadmap_row.iloc[0]
                st.markdown("---")
                st.subheader("🗺️ Detailed Career Roadmap & Education Plan")
                
                st.info(f"**Required Degree/Specialization:** {roadmap_data['Required_Degree']}")
                st.markdown(f"**Next Professional Steps:** {roadmap_data['Path_Steps']}")
                st.markdown(f"**Focus on These Skills/Courses:** {roadmap_data['Relevant_Courses']}")
            else:
                st.warning("Roadmap data missing for this career. Please update 'roadmap_data.csv'.")

        except Exception as e:
            st.error(f"Prediction Error: Could not process inputs or predict career. Details: {e}")


def module_college_guidance():
    """Module II: Handles College Eligibility and Admissions (Rules-Based Data)."""
    st.header("2️⃣ College Eligibility Checker")
    st.markdown("Check your rank/score against official cutoffs (JoSAA 2023 R6) and get application timelines.")

    # --- INPUT FORM ---
    selected_college_option = st.selectbox("Select Dream College/Course", college_options)
    user_rank = st.number_input("Your Entrance Exam (JEE) Rank", min_value=1, value=5000)
    
    if st.button("Check Eligibility & Timeline"):
        # Split the combined option back into College Name and Course
        college_name, course_with_paren = selected_college_option.split(' (', 1)
        course = course_with_paren[:-1] 
        
        # 1. Lookup Cutoff Data
        college_row = df_college[(df_college['College_Name'] == college_name) & (df_college['Course'] == course)]
        
        st.markdown("---")
        st.subheader("Admission Status")

        if not college_row.empty:
            # The cutoff rank should be an integer due to the fix in load_and_train_model
            cutoff = college_row.iloc[0]['Min_Cutoff_Rank']
            
            # --- DEBUG CHECK ---
            # Explicitly check the type right before comparison
            # print(f"DEBUG: Type of user_rank: {type(user_rank)}, Type of cutoff: {type(cutoff)}")
            # --- END DEBUG CHECK ---

            # 2. Eligibility Check (Rules-Based Comparison)
            try:
                if user_rank <= cutoff:
                    st.balloons()
                    st.success(f"🎉 **Eligible!** Your rank ({user_rank:,}) is well within the required cutoff ({cutoff:,}).")
                else:
                    st.error(f"❌ **Not Eligible.** Your rank ({user_rank:,}) is outside the required cutoff ({cutoff:,}).")
                    
                    # 3. Eligibility Action Plan
                    required_rank_diff = abs(user_rank - cutoff)
                    st.warning(f"""
                    **Eligibility Action Plan:** To be eligible, your rank needs to be **{cutoff:,} or better** (a difference of {required_rank_diff:,} places). Focus your efforts on bridging this gap.
                    """)
            except TypeError:
                 st.error("Internal Error: Failed comparison due to unexpected data type. Please check 'college_data.csv' for non-numeric rank values.")
                 # Print types again if error occurs
                 print(f"ERROR DEBUG: Type of user_rank: {type(user_rank)}, Type of cutoff: {type(cutoff)}")
                 st.stop()


            # 4. Application Timeline & Links
            app_start = college_row.iloc[0]['App_Start_Date']
            app_end = college_row.iloc[0]['App_End_Date']
            app_link = college_row.iloc[0]['App_Link']
            
            st.markdown("### 📅 Key Application Details")
            st.info(f"**Application Window:** {app_start} to {app_end}")
            st.markdown(f"**Official Application Link:** [Click Here to Apply]({app_link})")
        else:
            st.error("Error: College/Course combination data not found. Please check your selection.")


def module_gpa_calculator():
    """Module III: Handles Target CGPA Calculation (Calculation Engine)."""
    st.header("3️⃣ Target CGPA Calculator")
    st.markdown("Calculate the average SGPA you need to score in future semesters to reach your final CGPA goal.")

    # --- INPUT FORM ---
    with st.form("gpa_form"):
        col1, col2 = st.columns(2)
        
        # Set a default value for current CGPA. Streamlit caches this value.
        initial_current_cgpa = 7.5  
        
        with col1:
            # Current CGPA Input
            current_cgpa = st.number_input("Your Current CGPA (e.g., 8.2)", min_value=0.0, max_value=10.0, value=initial_current_cgpa, step=0.01, format="%.2f")
            total_semesters = st.number_input("Total Semesters in Degree (e.g., 8)", min_value=1, value=8, step=1)
        with col2:
            semesters_completed = st.number_input("Semesters Completed (So Far)", min_value=0, max_value=total_semesters, value=4, step=1)
            
            # FIX: Ensure default target 'value' is >= 'min_value' (which is current_cgpa).
            default_target_value = min(current_cgpa + 0.5, 10.0)
            
            target_cgpa = st.number_input("Your Target Final CGPA (e.g., 9.0)", 
                                          min_value=current_cgpa, 
                                          max_value=10.0, 
                                          value=default_target_value, 
                                          step=0.01, 
                                          format="%.2f")
        
        calculate_button = st.form_submit_button("Calculate Required SGPA")

    if calculate_button:
        semesters_remaining = total_semesters - semesters_completed
        
        st.markdown("---")
        st.subheader("🎯 Academic Goal Strategy")

        if semesters_remaining <= 0:
            st.error("Calculation Error: You have no remaining semesters to calculate a target SGPA.")
        else:
            # Calculation Logic: (Target_Points - Current_Points) / Semesters_Remaining
            points_target = target_cgpa * total_semesters
            points_current = current_cgpa * semesters_completed
            points_remaining = points_target - points_current
            
            required_sgpa = points_remaining / semesters_remaining
            
            if required_sgpa > 10.0:
                st.error("❌ **IMPOSSIBLE GOAL!**")
                st.markdown(f"""
                To achieve a **{target_cgpa:.2f} CGPA**, you would need an average SGPA of **{required_sgpa:.2f}** in your remaining **{semesters_remaining} semesters**. This is mathematically impossible 
                as the maximum possible SGPA is 10.0.
                """)
                st.info("💡 **Recommendation:** Adjust your target CGPA down to a more realistic goal.")
            else:
                st.success("✅ **Goal is Achievable!**")
                st.markdown(f"""
                To reach your target of **{target_cgpa:.2f} CGPA**, you must achieve an average SGPA of **{required_sgpa:.2f}** in your remaining **{semesters_remaining} semesters**.
                """)
                st.info("Maintain focus and track your SGPA each semester to stay on target!")


# --- MAIN APP STRUCTURE ---
# Set Streamlit Page Configuration
st.set_page_config(
    page_title="AI Career & Education Guidance System",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🎓 AI-Based Career & Education Guidance System")
st.markdown("A definitive platform for prediction, eligibility checks, and academic planning.")
st.markdown("---")

# Sidebar Navigation
st.sidebar.title("System Modules")
module_choice = st.sidebar.selectbox(
    "Select Module to Use",
    ("AI Career Match & Roadmap", "College Eligibility Checker", "Target CGPA Calculator")
)

# Display selected module content
if module_choice == "AI Career Match & Roadmap":
    module_career_prediction()
elif module_choice == "College Eligibility Checker":
    module_college_guidance()
elif module_choice == "Target CGPA Calculator":
    module_gpa_calculator()



# # # Steps to Rum : 
# # # cd "/Users/anshkumarsingh/Desktop/PBL - 2428010128"
# # # source venv/bin/activate

# python -m streamlit run app.py --logger.level=debug
# OR
# # # streamlit run app.py

# NAME : ANSH KUMAR SINGH
# REG NO. : 2428010128
# BTECH 2ND YEAR CCE SEM III
# MENTOR : DR SOMYA GOYAL