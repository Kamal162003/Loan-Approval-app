import streamlit as st
import pandas as pd
import pickle as pk

st.write("App Started Successfully")

# Load model
with open('model.pkl', 'rb') as f:
    model = pk.load(f)

# Load scaler
with open('scaler.pkl', 'rb') as f:
    scaler = pk.load(f)

# Check what features the model expects
st.write("Scaler expects these features:", scaler.feature_names_in_)

st.header('Loan Prediction App')

# All input features
dep = st.slider('no_of_dependents', 0, 5)
ed = st.selectbox('Choose Education', ['Graduate', 'Not Graduate'])
se = st.selectbox('Choose Self Employed', ['Yes', 'No'])
inc = st.slider('income_annum', 0, 1000000)
loan = st.slider('loan_amount', 0, 1000000)
term = st.slider('loan_term', 0, 30)
cibil = st.slider('cibil_score', 0, 1000)

# Assets - likely residential and commercial
assets = st.number_input('Residential Assets Value', min_value=0, value=0)


# Total assets
total_assets = assets
# Convert categorical variables to numeric
if ed == 'Graduate':
    grad_s = 1
else:    
    grad_s = 0

if se == 'Yes':
    se_num = 1
else:
    se_num = 0

if st.button('Predict'):
    # Use EXACT column names from training
    stpred_data = pd.DataFrame(
    [[dep, grad_s, se_num, inc, loan, term, cibil, total_assets]],
    columns=[
        'no_of_dependents',
        'education',
        'self_employed',
        'income_annum',
        'loan_amount',
        'loan_term',
        'cibil_score',
        'Assets'
    ]
    )
    
    # stpred_data1 = pd.DataFrame(
    # [[2, 1, 0, 9600000, 29900000, 12, 778, 50700000]],
    # columns=[
    #     'no_of_dependents',
    #     'education',
    #     'self_employed',
    #     'income_annum',
    #     'loan_amount',
    #     'loan_term',
    #     'cibil_score',
    #     'Assets'
    # ]
# )
    # stpred_data.write("Input Data:")
    st.write(stpred_data) 
    
    # Scale the data
    stpred_data.columns = scaler.feature_names_in_
    pred_scaled = scaler.transform(stpred_data)
   
    # Make prediction
    prediction = model.predict(pred_scaled)
    print("Prediction:", prediction)
    
    if prediction[0] == 1:
        st.markdown('### ✅ Loan is Approved')
    else:
        st.markdown('### ❌ Loan is Rejected')