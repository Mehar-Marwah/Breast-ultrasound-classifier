# SonoCare · Breast Ultrasound AI Study

A Flask educational demo that runs a trained BreastMNIST CNN on a user-selected ultrasound image. The interface uses a brighter clinical palette and a medical imaging visual style; the model and inference behavior are unchanged.

## Run locally

Use Python 3.12, open a terminal in this folder, then run:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m flask --app app run
```

Open http://127.0.0.1:5000.

The model classifies images as Normal/benign or Malignant. It is an educational research model, not a diagnostic device. Do not use its output to guide patient care. Uploads are processed in memory and are not written as app records. Use de-identified sample images, especially in public deployments.

Dataset attribution: [MedMNIST / BreastMNIST](https://medmnist.com/).
