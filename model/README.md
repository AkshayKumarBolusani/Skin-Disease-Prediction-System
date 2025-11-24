# Model Files

The trained model weights are too large for GitHub (>100MB limit).

## Download Models

Download the pre-trained models from:
- [Google Drive](https://drive.google.com/drive/folders/YOUR_FOLDER_ID)
- [Hugging Face Hub](https://huggingface.co/YOUR_USERNAME/skin-disease-models)

## Model Files Required

Place these files in the `model/` directory:

1. **dinov2_finetuned.pth** (330 MB)
   - DINOv2 Vision Transformer
   - 92.6% test accuracy
   
2. **model_weights_RESNET50.pth** (90 MB)
   - ResNet50 CNN
   - 91.8% test accuracy

## Alternative: Use Git LFS

If you want to track large files with Git:

```bash
# Install Git LFS
brew install git-lfs  # macOS
git lfs install

# Track model files
git lfs track "model/*.pth"
git add .gitattributes
git add model/*.pth
git commit -m "Add model files via LFS"
git push
```

## Or Upload to Cloud Storage

### Hugging Face Hub (Recommended for ML models)
```bash
pip install huggingface_hub
huggingface-cli login

# Upload models
huggingface-cli upload YOUR_USERNAME/skin-disease-models model/dinov2_finetuned.pth
huggingface-cli upload YOUR_USERNAME/skin-disease-models model/model_weights_RESNET50.pth
```

### Google Drive
1. Upload files to Google Drive
2. Share with "Anyone with the link"
3. Update this README with the link

## Auto-download Script

Add this to your `main.py` startup:

```python
import os
import gdown

def download_models():
    if not os.path.exists("model/dinov2_finetuned.pth"):
        print("Downloading DINOv2 model...")
        gdown.download(
            "https://drive.google.com/uc?id=YOUR_FILE_ID",
            "model/dinov2_finetuned.pth"
        )
    
    if not os.path.exists("model/model_weights_RESNET50.pth"):
        print("Downloading ResNet50 model...")
        gdown.download(
            "https://drive.google.com/uc?id=YOUR_FILE_ID",
            "model/model_weights_RESNET50.pth"
        )
```
