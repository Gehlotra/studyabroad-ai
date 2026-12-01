#!/bin/bash
# Azure App Service startup command: bash startup.sh
python -m streamlit run app/streamlit_app.py --server.port 8000 --server.address 0.0.0.0 --server.headless true
