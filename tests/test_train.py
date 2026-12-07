
import os
import sys
import pandas as pd

project_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_path)

from src.train import train_model


def test_data_loading():

    df = pd.read_csv("data/set3_traffic_congestion.csv")

    assert df.shape[0] > 0
    assert "congestion_level" in df.columns

    print("Data loading test passed!")


def test_model_training():

    accuracy, f1 = train_model(
        "data/set3_traffic_congestion.csv"
    )

    assert accuracy >= 0.4
    assert f1 >= 0.4

    print("Model training test passed!")


def test_model_file():

    train_model("data/set3_traffic_congestion.csv")

    assert os.path.exists("models/ci_model.joblib")

    print("Model file test passed!")
