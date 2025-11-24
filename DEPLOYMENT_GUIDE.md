# Deployment Guide - Skin Disease Prediction System

## Overview
This guide covers multiple hosting options for your FastAPI + PyTorch AI application, from free tiers to production-grade solutions.

---

## Table of Contents
1. [Quick Comparison](#quick-comparison)
2. [Option 1: Hugging Face Spaces (Recommended for ML)](#option-1-hugging-face-spaces)
3. [Option 2: Railway](#option-2-railway)
4. [Option 3: Render](#option-3-render)
5. [Option 4: Google Cloud Run](#option-4-google-cloud-run)
6. [Option 5: AWS EC2](#option-5-aws-ec2)
7. [Option 6: DigitalOcean](#option-6-digitalocean)
8. [Option 7: Heroku](#option-7-heroku)
9. [Local Network Deployment](#local-network-deployment)
10. [Docker Deployment](#docker-deployment)

---

## Quick Comparison

| Platform | Free Tier | GPU Support | Ease | Best For |
|----------|-----------|-------------|------|----------|
| **Hugging Face Spaces** | ✅ Yes (limited) | ✅ Yes ($) | ⭐⭐⭐⭐⭐ | ML/AI demos |
| **Railway** | ✅ $5 credit | ❌ No | ⭐⭐⭐⭐⭐ | Quick deploys |
| **Render** | ✅ Yes | ❌ No | ⭐⭐⭐⭐ | Static + API |
| **Google Cloud Run** | ✅ Yes (generous) | ❌ No | ⭐⭐⭐ | Serverless |
| **AWS EC2** | ✅ 12 months | ✅ Yes ($$$) | ⭐⭐ | Full control |
| **DigitalOcean** | ❌ $200 credit | ❌ No | ⭐⭐⭐ | Simple VPS |
| **Heroku** | ❌ Paid only | ❌ No | ⭐⭐⭐⭐ | Traditional |

---

## Option 1: Hugging Face Spaces (Recommended for ML)

### ✅ Why Choose This?
- **Free tier** with generous CPU/storage
- **GPU support** available ($0.60/hour)
- **Built for ML models** - optimized for PyTorch
- **Automatic versioning** and Git integration
- **Public/private** spaces
- **Great for demos** and portfolios

### 📋 Requirements
- Hugging Face account (free)
- Model files < 10GB for free tier

### 🚀 Deployment Steps

#### Step 1: Create Space
```bash
# Install Hugging Face CLI
pip install huggingface_hub

# Login
huggingface-cli login
```

#### Step 2: Prepare Files
Create these files in your project:

**`app.py`** (rename from main.py):
```python
# Your existing main.py code
# Change if __name__ == "__main__" to:
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
```

**`requirements.txt`** (already exists):
```txt
fastapi==0.115.5
uvicorn[standard]==0.32.1
python-multipart==0.0.20
torch==2.4.1
torchvision==0.19.1
transformers==4.46.3
timm==1.0.11
Pillow==11.0.0
numpy<2
langchain==0.3.7
langchain-groq==0.2.1
langgraph==0.2.45
```

**`README.md`** for the Space:
```markdown
---
title: Skin Disease Prediction
emoji: 🔬
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# Skin Disease Classification AI

AI-powered skin lesion classification using Vision Transformers and CNNs.

## Models
- DINOv2 Vision Transformer (92.6% accuracy)
- ResNet50 CNN (91.8% accuracy)
```

**`Dockerfile`**:
```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Create necessary directories
RUN mkdir -p Feedback Static model

# Expose port
EXPOSE 7860

# Run the app
CMD ["python", "app.py"]
```

#### Step 3: Deploy
```bash
# Create a new space on huggingface.co/spaces
# Then push your code:

git init
git add .
git commit -m "Initial deployment"
git remote add space https://huggingface.co/spaces/YOUR_USERNAME/skin-disease-prediction
git push space main
```

#### Step 4: Add Secrets
In Space Settings → Variables and secrets:
- Add `GROQ_API_KEY` as a secret

### 💰 Pricing
- **Free**: CPU, 16GB RAM, 50GB storage
- **GPU**: $0.60/hour (A10G), $1.50/hour (A100)

### 🔗 Access
Your app will be at: `https://YOUR_USERNAME-skin-disease-prediction.hf.space`

---

## Option 2: Railway

### ✅ Why Choose This?
- **$5 free credit** monthly
- **Extremely easy** deployment
- **Automatic HTTPS**
- **GitHub integration**
- **Great developer experience**

### 🚀 Deployment Steps

#### Step 1: Prepare Project

**Create `railway.json`**:
```json
{
  "$schema": "https://railway.app/railway.schema.json",
  "build": {
    "builder": "NIXPACKS"
  },
  "deploy": {
    "startCommand": "python main.py",
    "restartPolicyType": "ON_FAILURE",
    "restartPolicyMaxRetries": 10
  }
}
```

**Create `Procfile`**:
```
web: uvicorn main:app --host 0.0.0.0 --port $PORT
```

**Update `main.py`**:
```python
import os

# At the bottom, change:
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
```

#### Step 2: Deploy

1. Go to [railway.app](https://railway.app)
2. Sign up with GitHub
3. Click "New Project" → "Deploy from GitHub repo"
4. Select your repository
5. Add environment variables:
   - `GROQ_API_KEY`: your_api_key

#### Step 3: Configure
- Railway auto-detects Python and installs dependencies
- Assigns a public URL automatically

### 💰 Pricing
- **Free**: $5 credit/month (~100 hours runtime)
- **Pro**: $20/month

### 🔗 Access
`https://your-app.up.railway.app`

---

## Option 3: Render

### ✅ Why Choose This?
- **Free tier** (with limitations)
- **Static site** + **API** hosting
- **Auto-deploy** from Git
- **SSL included**

### 🚀 Deployment Steps

#### Step 1: Create `render.yaml`
```yaml
services:
  - type: web
    name: skin-disease-api
    env: python
    buildCommand: pip install -r requirements.txt
    startCommand: uvicorn main:app --host 0.0.0.0 --port $PORT
    envVars:
      - key: PYTHON_VERSION
        value: 3.11.0
      - key: GROQ_API_KEY
        sync: false
    disk:
      name: model-storage
      mountPath: /app/model
      sizeGB: 10
```

#### Step 2: Deploy

1. Go to [render.com](https://render.com)
2. Sign up with GitHub
3. Click "New +" → "Web Service"
4. Connect repository
5. Render auto-detects settings
6. Add environment variables
7. Deploy

### ⚠️ Free Tier Limitations
- Spins down after 15 min inactivity
- 750 hours/month
- Shared CPU
- Slower cold starts

### 💰 Pricing
- **Free**: Basic (cold starts)
- **Starter**: $7/month (no cold starts)

---

## Option 4: Google Cloud Run

### ✅ Why Choose This?
- **Generous free tier** (2M requests/month)
- **Serverless** (pay per use)
- **Auto-scaling**
- **Container-based**

### 🚀 Deployment Steps

#### Step 1: Install Google Cloud SDK
```bash
# macOS
brew install google-cloud-sdk

# Initialize
gcloud init
gcloud auth login
```

#### Step 2: Create `Dockerfile`
```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p Feedback model

CMD exec uvicorn main:app --host 0.0.0.0 --port $PORT
```

#### Step 3: Deploy
```bash
# Set project
gcloud config set project YOUR_PROJECT_ID

# Build and deploy
gcloud run deploy skin-disease-api \
  --source . \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars GROQ_API_KEY=your_key \
  --memory 2Gi \
  --timeout 300
```

### 💰 Pricing
- **Free**: 2M requests, 360K GB-seconds, 180K vCPU-seconds/month
- **After free tier**: $0.00002400/request

### 🔗 Access
`https://skin-disease-api-XXXXX-uc.a.run.app`

---

## Option 5: AWS EC2

### ✅ Why Choose This?
- **Full control** over server
- **GPU instances** available
- **Scalable** infrastructure
- **12-month free tier**

### 🚀 Deployment Steps

#### Step 1: Launch EC2 Instance

1. Go to AWS Console → EC2
2. Launch Instance:
   - **AMI**: Ubuntu 22.04 LTS
   - **Instance Type**: t2.micro (free tier) or t2.medium
   - **Storage**: 20GB gp3
   - **Security Group**: 
     - SSH (22) - Your IP
     - HTTP (80) - 0.0.0.0/0
     - Custom TCP (8000) - 0.0.0.0/0

#### Step 2: Connect and Setup
```bash
# SSH into instance
ssh -i your-key.pem ubuntu@your-ec2-ip

# Update system
sudo apt update && sudo apt upgrade -y

# Install Python
sudo apt install python3.11 python3.11-venv python3-pip -y

# Clone your repository
git clone https://github.com/yourusername/your-repo.git
cd your-repo

# Create virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

#### Step 3: Setup Systemd Service

**Create `/etc/systemd/system/skinai.service`**:
```ini
[Unit]
Description=Skin Disease AI API
After=network.target

[Service]
User=ubuntu
WorkingDirectory=/home/ubuntu/your-repo
Environment="PATH=/home/ubuntu/your-repo/.venv/bin"
Environment="GROQ_API_KEY=your_api_key"
ExecStart=/home/ubuntu/your-repo/.venv/bin/python main.py
Restart=always

[Install]
WantedBy=multi-user.target
```

```bash
# Enable and start service
sudo systemctl enable skinai
sudo systemctl start skinai
sudo systemctl status skinai
```

#### Step 4: Setup Nginx (Optional)
```bash
sudo apt install nginx -y

# Create Nginx config
sudo nano /etc/nginx/sites-available/skinai
```

**Nginx config**:
```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

```bash
sudo ln -s /etc/nginx/sites-available/skinai /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl restart nginx
```

### 💰 Pricing
- **Free tier**: t2.micro (1 vCPU, 1GB RAM) - 750 hours/month for 12 months
- **t2.medium**: ~$0.0464/hour (~$34/month)
- **GPU instances**: g4dn.xlarge ~$0.526/hour (~$384/month)

---

## Option 6: DigitalOcean

### ✅ Why Choose This?
- **Simple VPS** management
- **$200 credit** for new users (60 days)
- **App Platform** (PaaS option)
- **Good documentation**

### 🚀 Deployment Steps

#### Option A: App Platform (Easier)

1. Go to [DigitalOcean](https://www.digitalocean.com)
2. Create App → GitHub repository
3. Configure:
   - **Type**: Web Service
   - **Build Command**: `pip install -r requirements.txt`
   - **Run Command**: `uvicorn main:app --host 0.0.0.0 --port 8080`
   - **Environment Variables**: Add `GROQ_API_KEY`

#### Option B: Droplet (More control)

```bash
# Create droplet (via web console)
# - Ubuntu 22.04
# - Basic plan $6/month
# - Choose datacenter

# SSH into droplet
ssh root@your-droplet-ip

# Follow same setup as AWS EC2 above
```

### 💰 Pricing
- **App Platform**: $5/month (basic)
- **Droplets**: $6/month (1GB RAM, 1 vCPU)
- **New users**: $200 credit

---

## Option 7: Heroku (Now Paid)

### ⚠️ Note: Heroku eliminated free tier in 2022

### 🚀 Quick Setup
```bash
# Install Heroku CLI
brew install heroku/brew/heroku

# Login
heroku login

# Create app
heroku create your-app-name

# Create Procfile
echo "web: uvicorn main:app --host 0.0.0.0 --port \$PORT" > Procfile

# Deploy
git push heroku main

# Set env vars
heroku config:set GROQ_API_KEY=your_key
```

### 💰 Pricing
- **Basic**: $7/month
- **Standard**: $25/month

---

## Local Network Deployment

### For testing within your home/office network:

#### Step 1: Find Your Local IP
```bash
# macOS/Linux
ifconfig | grep "inet " | grep -v 127.0.0.1

# You'll see something like: 192.168.1.100
```

#### Step 2: Run Server
```bash
source .venv/bin/activate
python main.py
```

#### Step 3: Access from Other Devices
- On same WiFi network, open: `http://192.168.1.100:8000`

#### Step 4: Open Firewall (if needed)
```bash
# macOS
sudo /usr/libexec/ApplicationFirewall/socketfilterfw --add /path/to/python
sudo /usr/libexec/ApplicationFirewall/socketfilterfw --unblockapp /path/to/python
```

---

## Docker Deployment

### For any platform supporting Docker:

#### Create `Dockerfile`
```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Create directories
RUN mkdir -p Feedback model

# Expose port
EXPOSE 8000

# Run app
CMD ["python", "main.py"]
```

#### Create `.dockerignore`
```
.venv/
__pycache__/
*.pyc
.git/
.DS_Store
.env
prediction_history.csv
```

#### Build and Run
```bash
# Build image
docker build -t skin-disease-ai .

# Run container
docker run -d \
  -p 8000:8000 \
  -e GROQ_API_KEY=your_key \
  -v $(pwd)/model:/app/model \
  -v $(pwd)/Feedback:/app/Feedback \
  --name skin-ai \
  skin-disease-ai

# Check logs
docker logs -f skin-ai
```

#### Docker Compose (Recommended)

**`docker-compose.yml`**:
```yaml
version: '3.8'

services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - GROQ_API_KEY=${GROQ_API_KEY}
    volumes:
      - ./model:/app/model
      - ./Feedback:/app/Feedback
      - ./prediction_history.csv:/app/prediction_history.csv
    restart: unless-stopped
```

**Create `.env`**:
```
GROQ_API_KEY=your_actual_api_key_here
```

**Run**:
```bash
docker-compose up -d
```

---

## Performance Optimization Tips

### 1. Model Loading
```python
# In main.py, load models once at startup
@app.on_event("startup")
async def load_models():
    global model_dino, model_resnet
    # Load models here
```

### 2. Use Model Quantization
```python
# Reduce model size and increase speed
model = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)
```

### 3. Add Caching
```python
from functools import lru_cache

@lru_cache(maxsize=100)
def predict_cached(image_hash):
    # Cache predictions for identical images
    pass
```

### 4. Use CDN for Static Files
- Upload `Static/index.html` to Cloudflare Pages (free)
- Point API calls to your backend

---

## Recommended Setup for Production

### For Demo/Portfolio:
**→ Hugging Face Spaces** (Free, GPU support, ML-focused)

### For Small Production:
**→ Railway** ($5/month credit, easy) or **Render** (free tier)

### For Scalable Production:
**→ Google Cloud Run** (pay-per-use, auto-scale)

### For Full Control:
**→ AWS EC2** or **DigitalOcean** with Docker

---

## Monitoring & Logging

### Add to your app:
```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

@app.middleware("http")
async def log_requests(request: Request, call_next):
    logger.info(f"{request.method} {request.url}")
    response = await call_next(request)
    return response
```

### Use external monitoring:
- **Sentry**: Error tracking (free tier)
- **LogRocket**: Session replay
- **UptimeRobot**: Uptime monitoring (free)

---

## SSL/HTTPS

All modern platforms provide free SSL:
- Hugging Face: ✅ Automatic
- Railway: ✅ Automatic
- Render: ✅ Automatic
- Cloud Run: ✅ Automatic

For custom domain on EC2/DO:
```bash
# Use Let's Encrypt (free)
sudo apt install certbot python3-certbot-nginx
sudo certbot --nginx -d your-domain.com
```

---

## Final Checklist Before Deployment

- [ ] Set `GROQ_API_KEY` as environment variable (not in code!)
- [ ] Test all endpoints locally
- [ ] Ensure model files are included or downloadable
- [ ] Add error handling for missing models
- [ ] Set appropriate CORS settings
- [ ] Add rate limiting for API endpoints
- [ ] Test file upload size limits
- [ ] Add health check endpoint (`/health`)
- [ ] Configure logging
- [ ] Test on mobile devices
- [ ] Add medical disclaimer on UI

---

## Quick Start Commands

### Hugging Face Spaces:
```bash
git push space main
```

### Railway:
```bash
railway login
railway init
railway up
```

### Render:
```bash
# Just connect GitHub repo via web UI
```

### Docker:
```bash
docker-compose up -d
```

---

## Need Help?

- **Hugging Face**: [docs.huggingface.co/spaces](https://huggingface.co/docs/hub/spaces)
- **Railway**: [docs.railway.app](https://docs.railway.app)
- **Render**: [render.com/docs](https://render.com/docs)
- **Google Cloud**: [cloud.google.com/run/docs](https://cloud.google.com/run/docs)

---

**Recommended Path**: Start with **Hugging Face Spaces** for free ML hosting, then scale to Railway/Cloud Run for production.
