import json
import os
from pathlib import Path

# Load configuration from root config.json
config_path = Path(__file__).parent.parent / 'config.json'

with open(config_path, 'r') as f:
    config = json.load(f)

MODEL_NAME = config['model_name']
CAMERA_INDEX = config['camera_index']
FRAME_WIDTH = config['frame_width']
FRAME_HEIGHT = config['frame_height']
SERVER_PORT = config['server_port']
