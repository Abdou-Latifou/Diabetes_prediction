import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

# Function to load data (same as before)
def load_data():
    df = pd.read_csv("diabetes_prediction_dataset.csv")
    df = df.drop_duplicates()
    df = df[df['gender'] != 'Other']
    
    def recategorize_smoking(smoking_status):
        if smoking_status in ['never', 'No Info']:
            return 'non-smoker'
        elif smoking_status == 'current':
            return 'current'
        elif smoking_status in ['ever', 'former', 'not current']:
            return 'past_smoker'
    
    df['smoking_history'] = df['smoking_history'].apply(recategorize_smoking)
    return df

# Load custom CSS
with open("style.css") as f:
    st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

# App Title
st.title("Professional Diabetes Prediction Application")

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Data Overview", "Exploratory Data Analysis", "Model Evaluation", "Prediction"])

# Load data
df = load_data()

if page == "Data Overview":
    st.header("Data Overview")
    st.subheader("Raw Data")
    st.dataframe(df.head())
    
    st.subheader("Data Description")
    st.dataframe(df.describe())
    
    st.subheader("Distinct Values per Column")
    for column in df.columns:
        num_distinct_values = len(df[column].unique())
        st.write(f"{column}: {num_distinct_values} distinct values")
    
    st.subheader("Null Values")
    st.write(df.isnull().sum())
    
    st.subheader("Diabetes Distribution")
    fig, ax = plt.subplots()
    sns.countplot(x='diabetes', data=df, ax=ax)
    st.pyplot(fig)

elif page == "Exploratory Data Analysis":
    st.header("Exploratory Data Analysis")
    
    st.subheader("Age Distribution")
    fig, ax = plt.subplots()
    ax.hist(df['age'], bins=30, edgecolor='black')
    ax.set_title('Age Distribution')
    ax.set_xlabel('Age')
    ax.set_ylabel('Count')
    st.pyplot(fig)
    
    st.subheader("Gender Distribution")
    fig, ax = plt.subplots()
    sns.countplot(x='gender', data=df, ax=ax)
    st.pyplot(fig)
    
    st.subheader("BMI Distribution")
    fig, ax = plt.subplots()
    sns.histplot(df['bmi'], bins=30, ax=ax)
    st.pyplot(fig)
    
    for col in ['hypertension', 'heart_disease', 'diabetes']:
        st.subheader(f"{col} Distribution")
        fig, ax = plt.subplots()
        sns.countplot(x=col, data=df, ax=ax)
        st.pyplot(fig)
    
    st.subheader("Smoking History Distribution")
    fig, ax = plt.subplots()
    sns.countplot(x='smoking_history', data=df, ax=ax)
    st.pyplot(fig)
    
    st.subheader("BMI vs Diabetes")
    fig, ax = plt.subplots()
    sns.boxplot(x='diabetes', y='bmi', data=df, ax=ax)
    st.pyplot(fig)
    
    st.subheader("Age vs Diabetes")
    fig, ax = plt.subplots()
    sns.boxplot(x='diabetes', y='age', data=df, ax=ax)
    st.pyplot(fig)
    
    st.subheader("Gender vs Diabetes")
    fig, ax = plt.subplots()
    sns.countplot(x='gender', hue='diabetes', data=df, ax=ax)
    st.pyplot(fig)
    
    st.subheader("HbA1c Level vs Diabetes")
    fig, ax = plt.subplots()
    sns.boxplot(x='diabetes', y='HbA1c_level', data=df, ax=ax)
    st.pyplot(fig)
    
    st.subheader("Blood Glucose Level vs Diabetes")
    fig, ax = plt.subplots()
    sns.boxplot(x='diabetes', y='blood_glucose_level', data=df, ax=ax)
    st.pyplot(fig)
    
    st.subheader("Pair Plot")
    fig = sns.pairplot(df, hue='diabetes')
    st.pyplot(fig)
    
    st.subheader("Age vs BMI")
    fig, ax = plt.subplots()
    sns.scatterplot(x='age', y='bmi', hue='diabetes', data=df, ax=ax)
    st.pyplot(fig)
    
    st.subheader("BMI vs Diabetes split by Gender")
    fig, ax = plt.subplots()
    sns.violinplot(x='diabetes', y='bmi', hue='gender', split=True, data=df, ax=ax)
    st.pyplot(fig)
    
    st.subheader("BMI Distribution by Diabetes and Gender")
    fig, ax = plt.subplots()
    sns.boxplot(x='diabetes', y='bmi', hue='gender', data=df, ax=ax)
    st.pyplot(fig)
    
    st.subheader("Age Distribution by Diabetes and Gender")
    fig, ax = plt.subplots()
    sns.boxplot(x='diabetes', y='age', hue='gender', data=df, ax=ax)
    st.pyplot(fig)
    
    st.subheader("Correlation Matrix Heatmap")
    data = df.copy()
    data = pd.get_dummies(data, columns=['gender', 'smoking_history'])
    corr = data.corr()
    fig, ax = plt.subplots(figsize=(15, 10))
    sns.heatmap(corr, annot=True, cmap='coolwarm', linewidths=0.5, fmt='.2f', ax=ax)
    st.pyplot(fig)
    
    st.subheader("Correlation with Diabetes")
    target_corr = corr['diabetes'].drop('diabetes').sort_values(ascending=False)
    fig, ax = plt.subplots()
    sns.heatmap(target_corr.to_frame(), cmap="coolwarm", annot=True, fmt='.2f', ax=ax)
    st.pyplot(fig)

elif page == "Model Evaluation":
    st.header("Model Evaluation")
    
    model_path = 'diabetes_model.pkl'
    if not os.path.exists(model_path):
        st.error("Model not found! Please train the model using train_model_offline.py first.")
    else:
        st.info("Loading pre-trained model...")
        grid_search = joblib.load(model_path)
        
        st.subheader("Best Parameters")
        st.write(grid_search.best_params_)
        
        # Evaluate
        X = df.drop('diabetes', axis=1)
        y = df['diabetes']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        y_pred = grid_search.predict(X_test)
        
        st.subheader("Model Accuracy")
        st.write(accuracy_score(y_test, y_pred))
        
        st.subheader("Classification Report")
        st.text(classification_report(y_test, y_pred))
        
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        st.pyplot(fig)
        
        st.subheader("Feature Importances")
        onehot_columns = list(grid_search.best_estimator_.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(['gender', 'smoking_history']))
        feature_names = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level', 'hypertension', 'heart_disease'] + onehot_columns
        importances = grid_search.best_estimator_.named_steps['classifier'].feature_importances_
        importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances}).sort_values('Importance', ascending=False)
        st.dataframe(importance_df)
        
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.barplot(x='Importance', y='Feature', data=importance_df, ax=ax)
        st.pyplot(fig)

elif page == "Prediction":
    st.header("Make a Prediction")
    
    model_path = 'diabetes_model.pkl'
    if not os.path.exists(model_path):
        st.error("Model not found! Please train the model using train_model_offline.py first.")
    else:
        grid_search = joblib.load(model_path)
        
        # User inputs
        gender = st.selectbox("Gender", ['Male', 'Female'])
        age = st.number_input("Age", min_value=0.0, max_value=100.0, value=30.0)
        hypertension = st.selectbox("Hypertension", [0, 1])
        heart_disease = st.selectbox("Heart Disease", [0, 1])
        smoking_history = st.selectbox("Smoking History", ['non-smoker', 'current', 'past_smoker'])
        bmi = st.number_input("BMI", min_value=0.0, max_value=100.0, value=25.0)
        HbA1c_level = st.number_input("HbA1c Level", min_value=0.0, max_value=20.0, value=5.0)
        blood_glucose_level = st.number_input("Blood Glucose Level", min_value=0, max_value=500, value=100)
        
        if st.button("Predict"):
            input_data = pd.DataFrame({
                'gender': [gender],
                'age': [age],
                'hypertension': [hypertension],
                'heart_disease': [heart_disease],
                'smoking_history': [smoking_history],
                'bmi': [bmi],
                'HbA1c_level': [HbA1c_level],
                'blood_glucose_level': [blood_glucose_level]
            })
            prediction = grid_search.predict(input_data)[0]
            prob = grid_search.predict_proba(input_data)[0][1]
            
            if prediction == 1:
                st.error(f"Diabetes Risk: Positive (Probability: {prob:.2f})")
            else:
                st.success(f"Diabetes Risk: Negative (Probability: {prob:.2f})")