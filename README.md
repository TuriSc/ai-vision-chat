# AI Vision Chat

A local application that displays a live webcam feed and allows users to chat with an AI vision model about what they see, focusing on object classification while ignoring users' hands and face, and ignoring large objects that might appear in the background.

The app should be able to run on relatively low-spec hardware.

## Features

- Live webcam feed display
- Chat interface for asking questions about visual content
- Fully local processing (no cloud services)
- Uses SmolVLM-256M-Instruct vision-language model

## Requirements

- Python 3.8+
- Webcam
- Modern web browser

## Setup

1. Create a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) Configure settings by editing `config.json` in the root directory:
```json
{
  "model_name": "HuggingFaceTB/SmolVLM-256M-Instruct",
  "camera_index": 0,
  "frame_width": 640,
  "frame_height": 480,
  "server_port": 5000
}
```

4. Run the server:
```bash
python -m backend.main
```

5. Open your browser and navigate to:
```
http://localhost:5000
```
(Or the port you configured in `config.json`)

## Usage

1. Click "Start Camera" to enable webcam access
2. Wait for the system to initialize (model loading)
3. Ask questions about what you see in the webcam feed
4. Examples:
   - "What is this?"
   - "What color is this pen?"
   - "Describe what you see"
   - "What objects are in the image?"

## Architecture

- **Backend**: Flask server with vision model integration
- **Frontend**: HTML/CSS/JavaScript web interface
- **Model**: SmolVLM-256M-Instruct (HuggingFace Transformers)
- **Webcam**: OpenCV for capture

## Notes

- First run will download the model (~500MB) from HuggingFace
- Model loading may take a minute on first startup
- Processing questions takes 2-5 seconds depending on hardware
- All processing happens locally - no data leaves your device

## Version History

- 2025.11.22 - v1.0.0 - Initial release
