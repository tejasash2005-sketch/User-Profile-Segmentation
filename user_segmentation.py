# ================== IMPORT LIBRARIES ==================
import pandas as pd
import numpy as np
import os

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans

# ================== LOAD DATA ==================
def load_data():
    try:
        file_path = "user_profiles_for_ads.csv"   # CSV file name
        
        if not os.path.exists(file_path):
            print("❌ CSV file not found!")
            print("📁 Files in current folder:", os.listdir())
            exit()

        df = pd.read_csv(file_path)
        print("✅ Dataset Loaded Successfully:", df.shape)
        return df

    except Exception as e:
        print("❌ Error loading dataset:", str(e))
        exit()


# ================== PREPROCESSING ==================
def preprocess_and_cluster(df):
    try:
        # Selecting important features
        features = [
            'Age', 'Gender', 'Income Level',
            'Time Spent Online (hrs/weekday)',
            'Time Spent Online (hrs/weekend)',
            'Likes and Reactions',
            'Click-Through Rates (CTR)'
        ]

        X = df[features]

        # Numerical features
        numeric_features = [
            'Time Spent Online (hrs/weekday)',
            'Time Spent Online (hrs/weekend)',
            'Likes and Reactions',
            'Click-Through Rates (CTR)'
        ]

        # Categorical features
        categorical_features = ['Age', 'Gender', 'Income Level']

        # Preprocessing
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numeric_features),
                ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
            ]
        )

        # Pipeline (Preprocessing + KMeans)
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('cluster', KMeans(n_clusters=5, random_state=42))
        ])

        # Fit model
        pipeline.fit(X)

        # Add cluster labels
        df['Cluster'] = pipeline.named_steps['cluster'].labels_

        print("✅ Clustering Completed Successfully")

        return df, pipeline

    except Exception as e:
        print("❌ Error in clustering:", str(e))
        exit()


# ================== SAVE OUTPUT ==================
def save_output(df):
    try:
        df.to_csv("segmented_users.csv", index=False)
        print("💾 Output saved as segmented_users.csv")
    except Exception as e:
        print("❌ Error saving file:", str(e))


# ================== MAIN FUNCTION ==================
if __name__ == "__main__":
    print("🚀 Running User Segmentation Project...\n")

    # Load dataset
    user_data = load_data()

    # Run clustering
    user_data, model = preprocess_and_cluster(user_data)

    # Show sample output
    print("\n🔍 Sample Output:")
    print(user_data[['Age', 'Gender', 'Income Level', 'Cluster']].head())

    # Save results
    save_output(user_data)

    print("\n✅ Project Completed Successfully!")