# LungCare AI — educational prototype

A Streamlit website demonstrating a supervised chest X-ray image-classification workflow. This is a school project prototype, **not a medical device** and not suitable for diagnosis, screening or treatment decisions.

## Fastest route to a live website

### 1. Create a GitHub repository
Create a new public repository named `lungcare-ai`. Upload:
- `app.py`
- `train.py`
- `requirements.txt`
- `.gitignore`
- `README.md`
- `models/` (after training)

Do not upload private patient data or images without permission.

### 2. Prepare labelled images
Create this structure:

```text
dataset/
  cancer/
    image001.jpg
    image002.jpg
  normal/
    image003.jpg
    image004.jpg
```

Use an appropriately licensed dataset that actually contains labelled **chest X-ray** images for the two classes. Do not substitute CT scans, histology slides, or pneumonia labels and call them lung-cancer X-rays. Check the dataset's licence and label definitions.

For a quick classroom prototype, use a small, balanced subset first. Keep images from the same patient in only one split; random image-level splitting can cause leakage and misleadingly high scores.

### 3. Train in Google Colab
- Open https://colab.research.google.com/
- Upload `train.py` and the `dataset/` folder (or mount Google Drive).
- Install dependencies:

```bash
pip install -r requirements.txt
```

- Run:

```bash
python train.py
```

- Download the generated `models/` folder and add it to your GitHub repository.

Training uses MobileNetV2 transfer learning and creates:
- `models/lungcare_model.keras`
- `models/class_names.json`

If you cannot obtain a suitable dataset and train/evaluate the model today, deploy the website in interface-only mode and clearly state that AI inference is not yet enabled. Never fake predictions.

### 4. Deploy on Streamlit Community Cloud
- Go to https://share.streamlit.io/
- Sign in with GitHub.
- Select the `lungcare-ai` repository.
- Set the main file to `app.py`.
- Deploy.

The public app URL will be shown by Streamlit after deployment.

## Local run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Model notes
The script expects two folders named `cancer` and `normal`. Folder names become output labels in alphabetical order. It uses an 80/20 image split for a quick demonstration. This is not enough for medical validation. For rigorous evaluation, use patient-level splits, an independent external test set, sensitivity, specificity, calibration, confidence intervals and review by qualified experts.

## Safety and privacy
- Do not upload identifiable patient scans to a public website.
- Do not collect names, dates of birth, medical record numbers or other patient identifiers.
- Model confidence is not the probability that a patient has cancer.
- A qualified radiologist/doctor must interpret medical images.
