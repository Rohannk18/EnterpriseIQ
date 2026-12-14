"""Streamlit Community Cloud demo with a process-local FastAPI service."""
import os
import runpy
import secrets
import subprocess
import sys
import time
from pathlib import Path

import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent
URL = 'http://127.0.0.1:8000'


@st.cache_resource
def start_api():
    (ROOT / 'data').mkdir(exist_ok=True)
    env = dict(os.environ, SECRET_KEY=secrets.token_urlsafe(48),
               EMBEDDING_PROVIDER='hash', LLM_PROVIDER='extractive', DEBUG='false')
    process = subprocess.Popen(
        [sys.executable, '-m', 'uvicorn', 'backend.main:app',
         '--host', '127.0.0.1', '--port', '8000'], cwd=ROOT, env=env)
    for _ in range(240):
        try:
            if requests.get(URL + '/api/health', timeout=1).ok:
                return process
        except requests.ConnectionError:
            pass
        if process.poll() is not None:
            raise RuntimeError('API startup failed. Check the app logs.')
        time.sleep(0.5)
    process.terminate()
    raise TimeoutError('API startup timed out.')


os.environ['BACKEND_URL'] = URL
start_api()
runpy.run_path(str(ROOT / 'frontend' / 'app.py'), run_name='__main__')
st.caption('Public demo · Temporary storage · Use sample documents only. Hash embeddings and extractive answers.')
