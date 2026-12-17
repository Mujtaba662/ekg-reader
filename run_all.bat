@echo off
REM Runs the whole pipeline. Use from Anaconda Prompt with the ekg-amd environment active.
cd /d "%~dp0"
python check_gpu.py || goto :err
python 01_download.py || goto :err
python 02_render.py || goto :err
python 03_train.py --bs 64 || goto :err
if not exist outputs\metrics.json python 03b_evaluate.py || goto :err
python 04_export.py || goto :err
if not exist data\ecg-image-database (
  echo.
  echo Stage 1 done: outputs\ekg_model.onnx
  echo For the real-photo model, put the ECG-Image-Database D0 folder in data\ecg-image-database and run this again.
  goto :eof
)
python 05_prep_real.py || goto :err
python 06_finetune_real.py || goto :err
python 04_export.py --tag real || goto :err
echo.
echo All done. Real-photo model: outputs\ekg_model_real.onnx
goto :eof
:err
echo.
echo A step failed. Scroll up to see the error, fix it, then run this again.
exit /b 1
