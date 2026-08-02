import pandas as pd
import numpy as np
import io
from sklearn.ensemble import RandomForestClassifier

class MetforminSafetyPipeline:
    def __init__(self, adi_limit=0.096):
        self.adi_limit = adi_limit
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)

    def engineer_features(self, df):
        """Logic used by the Streamlit App to process user input."""
        df['excipient_risk'] = df['formulation'].apply(lambda x: 4 if x == 'ER' else 2)
        X = pd.DataFrame({
            "formulation_ER": (df["formulation"] == "ER").astype(int),
            "dose_g": df["dose_mg"] / 1000.0,
            "excipient_risk": df["excipient_risk"]
        })
        return df, X

    def flag_other_contaminants(self, df):
        df['other_contaminant_flag'] = (df['formulation'] == 'ER') | (df['dose_mg'] >= 1000)
        return df