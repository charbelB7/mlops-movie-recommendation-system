
import gzip
import pickle
import torch
import numpy as np
from ml_model import DualModel

def test_inference():
    artifact_path = "test_artifacts.pkl.gz"
    print(f"Loading artifacts from {artifact_path}...")
    try:
        with gzip.open(artifact_path, "rb") as f:
            artifacts = pickle.load(f)
    except FileNotFoundError:
        print("Artifact file not found. Training might have failed or is still running.")
        return

    config = artifacts["model_config"]
    state_dict = artifacts["model_state_dict"]
    
    print("Initializing DualModel...")
    model = DualModel(**config)
    model.load_state_dict(state_dict)
    model.eval()
    
    # Test Cold User
    print("Testing Cold User Inference...")
    num_items = config["num_items"]
    # Create dummy inputs
    item_idx = torch.arange(10, dtype=torch.long) # Test with 10 items
    age_idx = torch.zeros(10, dtype=torch.long)
    gender_idx = torch.zeros(10, dtype=torch.long)
    occ_idx = torch.zeros(10, dtype=torch.long)
    
    # Item features if available
    item_features = artifacts.get("item_features")
    if item_features is not None:
        feats = torch.from_numpy(item_features[:10]).float()
    else:
        feats = None
        
    with torch.no_grad():
        scores = model.recommend(
            user_idx=0, # Cold/Unknown user
            item_idx=item_idx,
            age_idx=age_idx,
            gender_idx=gender_idx,
            occupation_idx=occ_idx,
            item_features=feats,
            is_cold=True
        )
    print(f"Cold User Scores (first 10 items): {scores}")
    assert scores.shape == (10,)
    assert not torch.isnan(scores).any()
    
    # Test Warm User
    print("Testing Warm User Inference...")
    user_idx = 1 # Assume user 1 exists
    with torch.no_grad():
        scores_warm = model.recommend(
            user_idx=user_idx,
            item_idx=item_idx,
            age_idx=age_idx,
            gender_idx=gender_idx,
            occupation_idx=occ_idx,
            item_features=feats,
            is_cold=False
        )
    print(f"Warm User Scores (first 10 items): {scores_warm}")
    assert scores_warm.shape == (10,)
    assert not torch.isnan(scores_warm).any()
    
    print("Verification Successful!")

if __name__ == "__main__":
    test_inference()
