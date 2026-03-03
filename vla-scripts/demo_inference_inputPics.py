
import torch
from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image
import numpy as np
import os
import argparse

# Set up environment variables to use the big disk
os.environ["HF_HOME"] = "/mnt/bigdisk/hf_cache"
os.environ["LD_LIBRARY_PATH"] = f"/mnt/bigdisk/conda_envs/openvla/lib/python3.10/site-packages/nvidia/nvjitlink/lib:{os.environ.get('LD_LIBRARY_PATH', '')}"

def run_demo():
    parser = argparse.ArgumentParser(description="Run OpenVLA inference on a specific image and instruction.")
    parser.add_argument("--image", type=str, required=True, help="Path to the input image file.")
    parser.add_argument("--instruction", type=str, default="pick up the red cup", help="Instruction for the robot.")
    parser.add_argument("--model", type=str, default="openvla/openvla-7b", help="HuggingFace model ID.")
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"Error: Image file not found at {args.image}")
        return

    print(f"Loading processor for {args.model}...")
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    
    print(f"Loading model {args.model} (requires ~15GB VRAM)...")
    vla = AutoModelForVision2Seq.from_pretrained(
        args.model, 
        attn_implementation="flash_attention_2", 
        torch_dtype=torch.bfloat16, 
        low_cpu_mem_usage=True, 
        trust_remote_code=True
    ).to("cuda:0")
    
    # Load the real image
    print(f"Loading image from {args.image}...")
    image = Image.open(args.image).convert("RGB")
    
    # Format prompt
    prompt = f"In: What action should the robot take to {args.instruction}?\nOut:"
    
    print(f"Predicting action for: '{args.instruction}'")
    # Process inputs
    inputs = processor(prompt, image).to("cuda:0", dtype=torch.bfloat16)
    
    # Predict Action (7-DoF)
    with torch.no_grad():
        action = vla.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)
    
    print("\n--- Predicted Action (7-DoF) ---")
    print(f"Action: {action}")
    print("--------------------------------\n")
    print("Inference completed successfully!")

if __name__ == "__main__":
    run_demo()
