BTC KALSHI SIGNAL BOT — MOBILE CLOUD PACKAGE (UPDATED)

Includes the 12-minute prediction lock (waits until <= 3 minutes remain)
and automatic reversal/flip signal detection.

WHAT IS INCLUDED
- app.py: phone-friendly Streamlit dashboard with 12m lock & reversal detection
- requirements.txt: Python packages
- .streamlit/config.toml: Streamlit server/theme settings
- Dockerfile: container build for cloud hosting
- README.txt: desktop setup and signal notes

DEPLOYMENT
1. Upload all files inside this folder (including .streamlit/) to your GitHub repo root.
2. Deploy on Streamlit Community Cloud (https://share.streamlit.io/) with main file path: app.py
   OR deploy as a Docker web service (uses the included Dockerfile and PORT env var).
