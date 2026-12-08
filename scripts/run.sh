#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
pip install -r requirements.txt
python3 train_stay.py --all --loo
python3 web_dashboard.py
