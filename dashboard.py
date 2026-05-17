import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

model = joblib.load("model.pkl")

st.title("Wastewater Treatment Optimization System")

st.markdown("""
This system predicts methylene blue dye removal efficiency
using ML models based on adsorption parameters.
""")

st.sidebar.header("Input Parameters")

pH = st.sidebar.slider("pH", 3.0, 11.0, 7.0)
temp = st.sidebar.slider("Temperature (°C)", 35.0, 65.0, 55.0)
conc = st.sidebar.slider("Concentration (ppm)", 1.0, 5.0, 3.0)
time = st.sidebar.slider("Contact Time (hrs)", 0.5, 6.0, 3.0)

input_data = np.array([[pH, temp, conc, time]])

prediction = model.predict(input_data)[0]

st.subheader("Predicted Dye Removal (%)")
st.write(f"{prediction:.2f}%")

# Fault Detection
if prediction < 60:
    st.error("⚠ Critical Fault")
elif prediction < 70:
    st.warning("⚠ Moderate Efficiency")
else:
    st.success("✅ Optimal Operation")

# Optimization Suggestions
st.subheader("Optimization Suggestions")

if pH != 7:
    st.write("➡ Adjust pH towards 7")

if temp < 55:
    st.write("➡ Increase temperature towards 55°C")

if conc > 4:
    st.write("➡ Reduce dye concentration")

if time < 4:
    st.write("➡ Increase contact time")

st.sidebar.write("Model Accuracy: ~95%")


df = pd.read_csv("adsorption_data.csv")

st.subheader("Removal Efficiency vs Time")

fig1, ax1 = plt.subplots()

time_data = df.groupby("Time")["Removal"].mean()

ax1.plot(time_data.index, time_data.values)

ax1.set_xlabel("Time (hrs)")
ax1.set_ylabel("Removal Efficiency (%)")

st.pyplot(fig1)

st.subheader("Temperature vs Removal")

fig2, ax2 = plt.subplots()

temp_data = df.groupby(
    df["Temperature"].round()
)["Removal"].mean()

ax2.plot(temp_data.index, temp_data.values)

ax2.set_xlabel("Temperature (°C)")
ax2.set_ylabel("Removal Efficiency (%)")

st.pyplot(fig2)

st.subheader("pH vs Removal")

fig3, ax3 = plt.subplots()

ph_data = df.groupby(
    df["pH"].round()
)["Removal"].mean()

ax3.plot(ph_data.index, ph_data.values)

ax3.set_xlabel("pH")
ax3.set_ylabel("Removal Efficiency (%)")

st.pyplot(fig3)

st.markdown("---")
st.write("Developed by Muzakkir Ansari")