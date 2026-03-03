
import torch
from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image
import numpy as np
import os

# Set up environment variables to use the big disk
os.environ["HF_HOME"] = "/mnt/bigdisk/hf_cache"
os.environ["LD_LIBRARY_PATH"] = f"/mnt/bigdisk/conda_envs/openvla/lib/python3.10/site-packages/nvidia/nvjitlink/lib:{os.environ.get('LD_LIBRARY_PATH', '')}"

def run_demo():
    model_id = "openvla/openvla-7b"
    
    print(f"Loading processor for {model_id}...")
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    
    print(f"Loading model {model_id} (this may take a minute and requires ~15GB VRAM)...")
    vla = AutoModelForVision2Seq.from_pretrained(
        model_id, 
        attn_implementation="flash_attention_2", 
        torch_dtype=torch.bfloat16, 
        low_cpu_mem_usage=True, 
        trust_remote_code=True
    ).to("cuda:0")
    
    # Create a dummy image (224x224 RGB)
    print("Creating dummy image...")
    image_data = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
    image = Image.fromarray(image_data)
    
    # Sample instruction
    instruction = "pick up the red cup"
    prompt = f"In: What action should the robot take to {instruction}?\nOut:"
    
    print(f"Predicting action for: '{instruction}'")
    # Process inputs
    inputs = processor(prompt, image).to("cuda:0", dtype=torch.bfloat16)
    
    # Predict Action (7-DoF)
    # Note: openvla-7b predicts actions normalized to [-1, 1] by default
    with torch.no_grad():
        action = vla.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)
    
    print("\n--- Predicted Action (7-DoF) ---")
    print(f"Action: {action}")
    print("--------------------------------\n")
    print("Demo completed successfully!")

if __name__ == "__main__":
    run_demo()
