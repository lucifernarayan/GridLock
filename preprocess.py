import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import pickle
import os

cols_train = ["geohash", "day", "timestamp", "demand",
              "RoadType", "NumberofLanes", "LargeVehicles",
              "Landmarks", "Temperature", "Weather"]

cols_test  = ["geohash", "day", "timestamp",
              "RoadType", "NumberofLanes", "LargeVehicles",
              "Landmarks", "Temperature", "Weather"]

cat_features = ["geohash", "geohash_prefix", "RoadType",
                "LargeVehicles", "Landmarks", "Weather"]

m_start, m_end = 7 * 60, 9 * 60
e_start, e_end = 17 * 60, 19 * 60


def check_columns(df, required_cols, label="dataframe"):
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"[{label}] Missing columns: {missing}")
    print(f"[{label}] Column check passed. Shape: {df.shape}")


def time_to_minutes(ts):
    h, m = ts.split(":")
    return int(h) * 60 + int(m)


def add_time_features(df):
    df["hour"]         = df["timestamp"] // 60
    df["minute"]       = df["timestamp"] % 60
    df["is_peak_hour"] = (
        ((df["timestamp"] >= m_start) & (df["timestamp"] <= m_end)) |
        ((df["timestamp"] >= e_start) & (df["timestamp"] <= e_end))
    ).astype(int)
    df["part_of_day"]  = pd.cut(
        df["hour"],
        bins=[-1, 5, 11, 16, 20, 24],
        labels=[0, 1, 2, 3, 4]
    ).astype(int)
    return df


def add_geo_features(df):
    df["geohash_prefix"] = df["geohash"].str[:4]
    return df


def fill_missing_temp(df, col, strategy="median", fill_val=None, fit=True, cache=None):
    if cache is None:
        cache = {}
    if fit:
        if strategy == "median":
            cache[col] = df[col].median()
        elif strategy == "mean":
            cache[col] = df[col].mean()
        else:
            cache[col] = fill_val
    df[col] = df[col].fillna(cache[col])
    return df, cache


def label_encode_cols(df, encoder_dict=None, fit=True):
    if encoder_dict is None:
        encoder_dict = {}
    for col in cat_features:
        if col not in df.columns:
            continue
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoder_dict[col] = le
        else:
            le = encoder_dict[col]
            df[col] = df[col].astype(str).map(
                lambda x, le=le: le.transform([x])[0] if x in le.classes_ else -1
            )
    return df, encoder_dict


def add_lane_interactions(df):
    df["lanes_x_peak"] = df["NumberofLanes"] * df["is_peak_hour"]
    df["lanes_x_part"]  = df["NumberofLanes"] * df["part_of_day"]
    return df


def preprocess_dataset(path, encoder_dict=None, fit=True, temp_median=None):
    df = pd.read_csv(path)

    required = cols_train if fit else cols_test
    check_columns(df, required, label=os.path.basename(path))

    df["timestamp"] = df["timestamp"].apply(time_to_minutes)
    df = add_time_features(df)
    df = add_geo_features(df)

    if temp_median is None:
        temp_median = {}
    df, temp_median = fill_missing_temp(df, "Temperature", strategy="median",
                                      fit=fit, cache=temp_median)

    df, encoder_dict = label_encode_cols(df, encoder_dict=encoder_dict, fit=fit)
    df = add_lane_interactions(df)

    print(f"  Final shape after feature engineering: {df.shape}")
    return df, encoder_dict, temp_median


if __name__ == "__main__":
    print("=" * 55)
    print("Gridlock Hackathon 2.0 — Preprocessing Pipeline")
    print("Team: brahmos | Members: Ujjwal Narayan, Anshu tiwari, Thota Ashwith")
    print("=" * 55)

    print("\n[1/3] Loading and preparing training data...")
    train_df, encoder_dict, temp_median = preprocess_dataset("dataset/train.csv", fit=True)

    print(f"\n[2/3] Saving encoders and imputation cache...")
    with open("encoders.pkl", "wb") as f:
        pickle.dump({"label_encoders": encoder_dict, "impute_cache": temp_median}, f)
    print("  encoders.pkl saved.")

    print(f"\n[3/3] Serialising prepared training frame...")
    train_df.to_parquet("train_prepared.parquet", index=False)
    print(f"  train_prepared.parquet saved.  Rows: {len(train_df):,}")

    print("\nPreprocessing complete.")
    print(f"Feature columns: {[c for c in train_df.columns if c != 'demand']}")
