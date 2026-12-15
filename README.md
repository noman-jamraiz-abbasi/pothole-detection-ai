# AI-Based Pothole Detection

## Files
- `main.py`: checks for the dataset, downloads it if absent, trains YOLOv8n, validates it, and copies the best checkpoint to `models/best.pt`.
- `app.py`: Streamlit dashboard for image upload and pothole detection.
- `requirements.txt`: Python dependencies.
- `report.docx`: project report draft.

## Dataset
The training script uses the public Roboflow Universe dataset `public-plan-i3fx2/pothole-detection-yolov8-pmud8`, version 1, published under CC BY 4.0. Dataset download requires a free Roboflow account/API key. The script prompts for the key if `ROBOFLOW_API_KEY` is not set.

## Recommended training environment
Use Google Colab with a GPU for training, or a local computer with an NVIDIA GPU. CPU training is possible but may be slow. Do not train on Streamlit Community Cloud.

## Run locally
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
python main.py
streamlit run app.py
```

If using a Roboflow API key as an environment variable:
```bash
# Windows PowerShell
$env:ROBOFLOW_API_KEY="YOUR_KEY"
python main.py
```

## Colab
Upload this folder to Google Drive or clone your GitHub repository in Colab. Install requirements, set `ROBOFLOW_API_KEY` in the Colab Secrets panel or enter it when prompted, then run `!python main.py`. Download `models/best.pt` after training.

## Deploy
1. Push `app.py`, `requirements.txt`, and `models/best.pt` to a GitHub repository.
2. Open https://share.streamlit.io and sign in with GitHub.
3. Create an app, select the repository and `app.py`, then deploy.
4. Keep the trained model file in `models/best.pt` so the app can load it.

The training dataset does not need to be committed to GitHub. Do not commit API keys.
If `best.pt` exceeds GitHub's file-size limits, use Git LFS or an external model file host and modify the model-loading path accordingly.

## Important
The model's displayed confidence is a prediction confidence, not a validated probability of correctness. Report validation precision, recall, mAP50 and mAP50-95 from your actual training run. Do not invent results.
