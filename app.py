import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# Load dataset
@st.cache_data
def load_data():
    data = pd.read_csv("adult.csv")  # Make sure the file is in the same directory
    data = data.replace(' ?', pd.NA)
    data = data.dropna()

    # Clean unwanted categories  
    data = data[data['workclass'] != 'Without-pay']  
    data = data[data['workclass'] != 'Never-worked']  
    data = data[data['education'] != '1st-4th']  
    data = data[data['education'] != '5th-6th']  
    data = data[data['education'] != 'Preschool']  

    # Drop 'education' column since 'education-num' exists  
    data.drop(columns=['education'], inplace=True)  

    # Label Encoding  
    encoder = LabelEncoder()  
    for col in ['workclass', 'marital-status', 'occupation', 'relationship', 'race', 'gender', 'native-country']:  
        data[col] = encoder.fit_transform(data[col])  

    return data

# Train model
@st.cache_resource
def train_model(data):
    X = data.drop(columns=['income'])
    y = data['income']

    scaler = MinMaxScaler()  
    X_scaled = scaler.fit_transform(X)  

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, stratify=y, random_state=23)  

    model = KNeighborsClassifier()  
    model.fit(X_train, y_train)  

    return model, scaler

# Streamlit UI
st.title("💼 Employee Salary Prediction (<=50K or >50K)")

df = load_data()
model, scaler = train_model(df)

st.sidebar.header("Enter Employee Info")

# User Inputs
age = st.sidebar.slider("Age", 17, 75, 30)
workclass = st.sidebar.selectbox("Workclass", list(range(df['workclass'].nunique())))
education_num = st.sidebar.slider("Education Number", 1, 16, 9)
marital_status = st.sidebar.selectbox("Marital Status", list(range(df['marital-status'].nunique())))
occupation = st.sidebar.selectbox("Occupation", list(range(df['occupation'].nunique())))
relationship = st.sidebar.selectbox("Relationship", list(range(df['relationship'].nunique())))
race = st.sidebar.selectbox("Race", list(range(df['race'].nunique())))
gender = st.sidebar.selectbox("Gender", list(range(df['gender'].nunique())))
capital_gain = st.sidebar.number_input("Capital Gain", 0, 100000, 0)
capital_loss = st.sidebar.number_input("Capital Loss", 0, 100000, 0)
hours_per_week = st.sidebar.slider("Hours per Week", 1, 100, 40)
native_country = st.sidebar.selectbox("Native Country", list(range(df['native-country'].nunique())))

input_data = np.array([[age, workclass, education_num, marital_status, occupation,
                        relationship, race, gender, capital_gain, capital_loss,
                        hours_per_week, native_country]])

input_scaled = scaler.transform(input_data)

# Predict button
if st.button("Predict Salary Range"):
    prediction = model.predict(input_scaled)
    result = ">50K" if prediction[0] == 1 else "<=50K"
    st.success(f"Predicted Salary Range: {result}")
