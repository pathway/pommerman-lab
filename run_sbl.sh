#!/bin/bash
source /root/venv/bin/activate
cd /agent
CUDA_VISIBLE_DEVICES="" python run_sbl.py
