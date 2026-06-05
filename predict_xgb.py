import pandas as pd
import numpy as np
import pickle
import argparse
from preprocess import preprocess_dataset

x_cols = [
    "geohash", "day", "timestamp", "hour", "minute",
    "is_peak_hour", "part_of_day", "geohash_prefix",
    "RoadType", "NumberofLanes", "LargeVehicles",
    "Landmarks", "Temperature", "Weather",
    "lanes_x_peak", "lanes_x_part",
]


def generate_predictions(test_path, model_path, encoders_path, out_path):
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(encoders_path, "rb") as f:
        pickle_data = pickle.load(f)

    encoder_dict = pickle_data["label_encoders"]
    temp_median  = pickle_data["impute_cache"]

    test_df, _, _ = preprocess_dataset(test_path, encoder_dict=encoder_dict,
                                       fit=False, temp_median=temp_median)

    predictions = model.predict(test_df[x_cols])
    predictions = np.clip(predictions, 0, 1)

    submission = test_df[["Index"]].copy()
    submission["demand"] = predictions
    submission = submission.sort_values("Index")
    submission.to_csv(out_path, index=False)
    print(f"Saved {len(submission)} predictions to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate submission for Gridlock Hackathon")
    parser.add_argument("--test",     default="dataset/test.csv")
    parser.add_argument("--model",    default="model.pkl")
    parser.add_argument("--encoders", default="encoders.pkl")
    parser.add_argument("--out",      default="submission.csv")
    args = parser.parse_args()

    generate_predictions(args.test, args.model, args.encoders, args.out)
