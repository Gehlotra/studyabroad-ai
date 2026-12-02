#!/bin/bash
# Sets up StudyAbroad AI on an Ubuntu 24.04 Azure VM.
# Run on the VM:  bash setup.sh
set -e

echo "== 1/6 Adding 2 GB swap (extra memory for a 1 GB VM) =="
if [ ! -f /swapfile ]; then
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab > /dev/null
fi

echo "== 2/6 Installing Python and git =="
sudo apt-get update -y
sudo apt-get install -y python3-venv python3-pip git

echo "== 3/6 Downloading the code from GitHub =="
cd ~
if [ -d studyabroad-ai ]; then
  cd studyabroad-ai && git pull
else
  git clone https://github.com/Gehlotra/studyabroad-ai.git
  cd studyabroad-ai
fi

echo "== 4/6 Installing Python packages (this takes a few minutes) =="
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

echo "== 5/6 Saving the database settings =="
read -p "SQL admin login [sqladmin]: " DBUSER
DBUSER=${DBUSER:-sqladmin}
read -s -p "SQL admin password (typing is hidden): " DBPASS
echo
sudo tee /etc/studyabroad.env > /dev/null <<ENV
AZURE_SQL_SERVER=gehlotra-server.database.windows.net
AZURE_SQL_DATABASE=gehlotra-db
AZURE_SQL_USER=$DBUSER
AZURE_SQL_PASSWORD=$DBPASS
ENV
sudo chmod 600 /etc/studyabroad.env

echo "== 6/6 Starting the app as a service (keeps running after you log out) =="
sudo tee /etc/systemd/system/studyabroad.service > /dev/null <<UNIT
[Unit]
Description=StudyAbroad AI Streamlit app
After=network-online.target
Wants=network-online.target

[Service]
User=$USER
WorkingDirectory=$HOME/studyabroad-ai
EnvironmentFile=/etc/studyabroad.env
ExecStart=$HOME/studyabroad-ai/.venv/bin/python -m streamlit run app/streamlit_app.py --server.port 80 --server.address 0.0.0.0 --server.headless true
AmbientCapabilities=CAP_NET_BIND_SERVICE
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT

sudo systemctl daemon-reload
sudo systemctl enable studyabroad
sudo systemctl restart studyabroad
sleep 10
sudo systemctl --no-pager status studyabroad | head -12
echo
echo "Done. Open http://$(curl -s https://ifconfig.me) in your browser."
