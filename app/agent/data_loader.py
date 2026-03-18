import pandas as pd
import os
from typing import Union, List, Dict

class DataLoader:
    def __init__(self, upload_dir: str = None):
        if upload_dir is None:
            upload_dir = os.path.join(os.path.dirname(__file__), "..", "uploads")
        self.upload_dir = upload_dir
        os.makedirs(self.upload_dir, exist_ok=True)
    
    def load_csv(self, file_path: str) -> pd.DataFrame:
        return pd.read_csv(file_path)
    
    def load_excel(self, file_path: str) -> pd.DataFrame:
        return pd.read_excel(file_path)
    
    def get_data_summary(self, df: pd.DataFrame) -> dict:
        return {
            "shape": df.shape,
            "columns": list(df.columns),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "missing_values": df.isnull().sum().to_dict(),
            "sample": df.head(3).to_dict('records')
        }