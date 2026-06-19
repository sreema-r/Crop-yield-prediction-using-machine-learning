import streamlit as st
import joblib
import pandas as pd

st.title('CROP YIELD PREDICTION')

def load_assets():
    
    model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
    encoder = joblib.load('encoder.pkl')

    return model,scaler,encoder

model,scaler,encoder = load_assets()


col1, col2 = st.columns(2)


# ---------------- INPUTS ----------------

with col1:
    state = st.selectbox("State", [ "Karnataka",
    "Andhra Pradesh",
    "West Bengal",
    "Chhattisgarh",
    "Bihar",
    "Madhya Pradesh",
    "Uttar Pradesh",
    "Tamil Nadu",
    "Gujarat",
    "Maharashtra",
    "Uttarakhand",
    "Odisha",
    "Assam",
    "Nagaland",
    "Puducherry",
    "Meghalaya",
    "Jammu and Kashmir",
    "Haryana",
    "Himachal Pradesh",
    "Kerala",
    "Manipur",
    "Tripura",
    "Mizoram",
    "Punjab",
    "Telangana",
    "Arunachal Pradesh",
    "Jharkhand",
    "Goa",
    "Sikkim",
    "Delhi"])
    crop = st.selectbox("Crop", [ "Rice",
    "Maize",
    "Moong(Green Gram)",
    "Urad",
    "Groundnut",
    "Sesamum",
    "Potato",
    "Sugarcane",
    "Wheat",
    "Rapeseed &Mustard",
    "Bajra",
    "Jowar",
    "Arhar/Tur",
    "Ragi",
    "Gram",
    "Small millets",
    "Cotton(lint)",
    "Onion",
    "Sunflower",
    "Dry chillies",
    "Other Kharif pulses",
    "Horse-gram",
    "Peas & beans (Pulses)",
    "Tobacco",
    "Other  Rabi pulses",
    "Soyabean",
    "Turmeric",
    "Masoor",
    "Ginger",
    "Linseed",
    "Castor seed",
    "Barley",
    "Sweet potato",
    "Garlic",
    "Banana",
    "Mesta",
    "Tapioca",
    "Coriander",
    "Niger seed",
    "Jute",
    "Coconut",
    "Safflower",
    "Arecanut",
    "Sannhamp",
    "Other Cereals",
    "Cashewnut",
    "Cowpea(Lobia)",
    "other oilseeds",
    "Black pepper",
    "Moth",
    "Khesari",
    "Cardamom",
    "Guar seed",
    "Oilseeds total",
    "Other Summer Pulses"
])
    season = st.selectbox("Season", [  "Kharif",
    "Rabi",
    "Whole Year",
    "Summer",
    "Autumn",
    "Winter"])

    area = st.number_input("Area (hectares)")


with col2:
   
    rainfall = st.number_input("Annual Rainfall (mm)")
    fertilizer = st.number_input("Fertilizer (kg)")
    pesticide = st.number_input("Pesticide (kg)")

# # ---------------- PREDICTION ----------------

if st.button("Predict Yield",type="primary"):

    # Create dataframe in SAME format as training
    input_data = pd.DataFrame([{
        "State": state,
        "Crop": crop,
        "Season": season,
        "Area": area,
        "Annual_Rainfall": rainfall,
        "Fertilizer": fertilizer,
        "Pesticide": pesticide
    }])

  

    # Transform using saved ColumnTransformer
    encoded = encoder.transform(input_data)

    #scailing
    scaled = scaler.transform(encoded)

    # Predict
    prediction = model.predict(scaled)

    st.success(f"Predicted Crop Yield: {prediction[0]:.2f} Tons/Hectare")
        
    
