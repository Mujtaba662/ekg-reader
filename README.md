# EKG reader

Take a photo of a paper 12-lead EKG printout and get a read on it in the browser. An image model looks at the photo and gives a probability for six findings, and you can add patient details (age, sex, symptoms, history, pacemaker, smoking) to get context notes and a copyable report.

**Research and learning project only. Not a medical device and not for diagnosis.**

## Results

AUC on EKGs the model never saw during training (PTB-XL fold 10):

| Finding | Clean printouts | Real photos and scans |
| --- | --- | --- |
| Normal | 0.947 | 0.932 |
| Myocardial infarction (MI) | 0.925 | 0.892 |
| ST/T change | 0.929 | 0.932 |
| Conduction disturbance | 0.926 | 0.887 |
| Hypertrophy | 0.913 | 0.910 |
| AFib or flutter | 0.983 | 0.958 |
| **Macro average** | **0.937** | **0.918** |

Real-photo numbers use the final model with test-time augmentation (each photo scored at 4 slight zooms and shifts, then averaged). Before fine-tuning on real photos, the same test set scored 0.817, so photo training added about 0.10 AUC. The real-photo test set is 1,070 images of 107 EKGs, so per-class numbers there are rough.

## How it works

1. **Data.** PTB-XL: 21,799 clinical 12-lead EKGs labeled by cardiologists, grouped into five diagnostic superclasses plus an AFib/flutter label.
2. **Render.** Every EKG is drawn as a standard printout (3x4 leads plus a lead II rhythm strip on pink grid paper).
3. **Train.** EfficientNet-B0, pretrained on ImageNet, trained on the printouts with heavy augmentation (tilt, perspective, blur, color shifts) on an AMD RX 7900 XTX using ROCm on Windows.
4. **Fine-tune on real photos.** ECG-Image-Database (subset D0) has real phone photos, scans and damaged copies of 977 PTB-XL printouts. Each record is matched to PTB-XL by comparing the actual signals, then the model is fine-tuned on a mix of real photos and rendered printouts with weight averaging (EMA). Splits follow PTB-XL's folds, so no EKG appears in both training and testing.
5. **Export.** ONNX, run in the browser with onnxruntime-web (WebAssembly). Photos never leave the device.

## Repo layout

```
01_download.py       download PTB-XL from PhysioNet
02_render.py         draw every EKG as a printout image
03_train.py          train on rendered printouts
03b_evaluate.py      re-score best.pt and write metrics.json (if training ran out of RAM at the end)
04_export.py         export to ONNX (--tag real for the photo-tuned model)
05_prep_real.py      match ECG-Image-Database photos to PTB-XL and shrink them
06_finetune_real.py  fine-tune on real photos
07_compare.py        compare single model vs averaged models vs test-time augmentation
common.py, model.py  shared settings, labels, renderer, model
run_all.bat          runs everything in order on Windows
web/                 the website (open web/index.html through any static host)
```

## Run it

Windows with an AMD GPU (ROCm 7.2.1 needs Python 3.12 and Adrenalin driver 26.2.2 or newer):

```
conda create -n ekg-amd python=3.12 -y
conda activate ekg-amd
pip install <AMD's ROCm SDK and torch/torchvision wheels from repo.radeon.com/rocm/windows/rocm-rel-7.2.1/>
pip install -r requirements.txt
python check_gpu.py
run_all.bat
```

On NVIDIA, install the CUDA build of PyTorch instead and delete the `torch.backends.cudnn.enabled = False` lines (they work around an AMD Windows bug and slow NVIDIA down).

For the real-photo stage, download the D0 folder of ECG-Image-Database from Kaggle and put it in `data/ecg-image-database/`.

## The website

`web/` is a static site: `index.html`, the model (`model.b64.txt`, the ONNX file stored as base64 text), the onnxruntime-web files and four sample printouts. It has to be served over http (GitHub Pages works); opening the file directly won't load the model.

## Data and credits

- PTB-XL: Wagner et al., Scientific Data 2020. CC BY 4.0.
- ECG-Image-Database: Reyna et al., Physiological Measurement 2026. CC BY-ND 4.0. Not redistributed here.
- Sample images in `web/samples` are PTB-XL test records drawn by `02_render.py`.
