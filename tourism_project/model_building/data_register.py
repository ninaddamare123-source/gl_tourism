from huggingface_hub import HfApi, create_repo
from huggingface_hub.utils import RepositoryNotFoundError
import os

HF_USER = "ninadgl45"                      # <-- replace with your Hugging Face username
repo_id = f"{HF_USER}/tourism-dataset"
repo_type = "dataset"

api = HfApi(token=os.getenv("HF_TOKEN"))

# Create the dataset repo on the Hub if it does not exist
try:
    api.repo_info(repo_id=repo_id, repo_type=repo_type)
    print(f"Dataset repo '{repo_id}' already exists. Using it.")
except RepositoryNotFoundError:
    print(f"Dataset repo '{repo_id}' not found. Creating a new one...")
    create_repo(repo_id=repo_id, repo_type=repo_type, private=False, token=os.getenv("HF_TOKEN"))
    print(f"Dataset repo '{repo_id}' created.")

# Upload the raw data folder (tourism.csv) to the Hub
api.upload_folder(folder_path="tourism_project/data", repo_id=repo_id, repo_type=repo_type)
print("Raw dataset registered on Hugging Face Hub.")
