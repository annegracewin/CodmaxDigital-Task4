"""Generate a reproducible synthetic housing dataset for this learning project."""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 600
area = rng.integers(450, 4200, n)
bedrooms = np.clip(np.round(area / 550 + rng.normal(0, 0.7, n)), 1, 7).astype(int)
bathrooms = np.clip(bedrooms - rng.integers(0, 2, n) + rng.integers(0, 2, n), 1, 6)
age = rng.integers(0, 45, n)
location = rng.choice(["Urban", "Suburban", "Rural"], n, p=[0.35, 0.45, 0.20])
parking = rng.choice(["Yes", "No"], n, p=[0.78, 0.22])

location_effect = pd.Series(location).map({"Urban": 1800, "Suburban": 1000, "Rural": 350}).to_numpy()
parking_effect = np.where(parking == "Yes", 350000, 0)
noise = rng.normal(0, 250000, n)
price = (area * 4200 + bedrooms * 350000 + bathrooms * 220000
         - age * 26000 + location_effect * area / 100
         + parking_effect + noise)
price = np.maximum(price, 900000).round(0).astype(int)

df = pd.DataFrame({
    "area_sqft": area,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "age_years": age,
    "location": location,
    "parking": parking,
    "price": price
})
out = Path(__file__).parent / "data" / "housing.csv"
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
print(f"Created {len(df)} records at {out}")
