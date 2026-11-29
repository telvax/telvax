"""The Python job of bndes-data-pipeline as its schedule runs it (`lambda_handler({"year": ...})`), with the API of
fetch_data pointed at the stand-in of BNDES_API_URL. Exits 1 unless the answer is a 200.

    PYTHONPATH=src LOCAL_OUTPUT_DIR=out python bndes_python.py 2023
"""
import os
import sys

import fetch_data

fetch_data.BASE_URL = os.environ["BNDES_API_URL"]
from app import lambda_handler  # noqa: E402

answer = lambda_handler({"year": int(sys.argv[1])}, None)
sys.exit(0 if answer["statusCode"] == 200 else 1)
