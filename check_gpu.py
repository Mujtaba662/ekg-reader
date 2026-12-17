import torch

print("PyTorch", torch.__version__)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU ready: {p.name}, {p.total_memory / 1e9:.1f} GB")
else:
    print("No CUDA GPU found. Reinstall PyTorch with the CUDA command in README_TRAIN.md.")
