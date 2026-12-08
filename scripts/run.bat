@echo off
cd /d "%~dp0\.."
pip install -r requirements.txt
python train_stay.py --all --loo
python web_dashboard.py
pause
