# Data cleaning, train/test split and upload of the processed data to the Hugging Face dataset hub
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from huggingface_hub import HfApi

HF_USER = "ninadgl45"                      # <-- replace with your Hugging Face username
DATASET_REPO = f"{HF_USER}/tourism-dataset"
api = HfApi(token=os.getenv("HF_TOKEN"))

# 1. Load the raw dataset directly from the Hub
df = pd.read_csv(f"hf://datasets/{DATASET_REPO}/tourism.csv")
print("Raw shape:", df.shape)

# 2. Data cleaning
#    - drop the index column and the unique identifier (no predictive value)
df.drop(columns=[c for c in ["Unnamed: 0", "CustomerID"] if c in df.columns], inplace=True)
#    - fix inconsistent labels / stray spaces in categorical columns
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()
print("\nMissing values per column:\n", df.isnull().sum()[df.isnull().sum() > 0])

# 3. Define target and features
#    (missing values are imputed and categorical columns encoded inside the model pipeline
#     at training time, so exactly the same transformations are applied in production)
target = "ProdTaken"
X = df.drop(columns=[target])
y = df[target]

# 4. Train / test split (stratified because the target is imbalanced)
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Save locally
Xtrain.to_csv("tourism_project/data/Xtrain.csv", index=False)
Xtest.to_csv("tourism_project/data/Xtest.csv", index=False)
ytrain.to_csv("tourism_project/data/ytrain.csv", index=False)
ytest.to_csv("tourism_project/data/ytest.csv", index=False)

# 6. Upload the prepared splits back to the dataset repo
for f in ["Xtrain.csv", "Xtest.csv", "ytrain.csv", "ytest.csv"]:
    api.upload_file(
        path_or_fileobj=f"tourism_project/data/{f}",
        path_in_repo=f,
        repo_id=DATASET_REPO,
        repo_type="dataset",
    )
print("Train/test splits uploaded to Hugging Face dataset hub.")
