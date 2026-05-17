import pandas as pd
import numpy as np

np.random.seed(42)

rows = 100000

pH = np.random.uniform(3, 11, rows)
temperature = np.random.uniform(35, 65, rows)
concentration = np.random.uniform(1, 5, rows)
time = np.round(np.random.uniform(0.5, 6, rows), 1)

# Simulated removal efficiency
removal = (
    70
    + 8*np.exp(-(pH-7)**2/4)
    + 6*np.exp(-(temperature-55)**2/20)
    + 2*time
    - 2*concentration
    + np.random.normal(0, 2, rows)
)

removal = np.clip(removal, 20, 100)

df = pd.DataFrame({
    "pH": pH,
    "Temperature": temperature,
    "Concentration": concentration,
    "Time": time,
    "Removal": removal
})

df.to_csv("adsorption_data.csv", index=False)

print("Dataset generated successfully!")