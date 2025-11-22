from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
import base64
import numpy as np
import cv2
from backend.camera import Camera
from backend.model import VisionModel
from backend.detector import ObjectDetector
from backend.config import SERVER_PORT

app = Flask(__name__, template_folder='../frontend', static_folder='../frontend', static_url_path='')
CORS(app)

camera = Camera()
vision_model = VisionModel()
object_detector = ObjectDetector()

# Store last detected object info
last_detection = None
last_cropped_image = None


@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')


@app.route('/styles.css')
def styles():
    """Serve CSS file"""
    return send_from_directory('../frontend', 'styles.css')


@app.route('/app.js')
def app_js():
    """Serve JavaScript file"""
    return send_from_directory('../frontend', 'app.js')


@app.route('/api/config', methods=['GET'])
def get_config():
    """Serve configuration to frontend"""
    return jsonify({
        "server_port": SERVER_PORT
    })


@app.route('/api/init', methods=['POST'])
def init():
    """Initialize camera and models"""
    try:
        camera_init = camera.initialize()
        if not camera_init:
            return jsonify({"success": False, "error": "Failed to initialize camera"}), 500
        
        object_detector.load()
        vision_model.load()
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/capture', methods=['POST'])
def capture():
    """Capture a frame from the webcam"""
    try:
        frame = camera.capture_frame()
        if frame is None:
            return jsonify({"success": False, "error": "Failed to capture frame"}), 500
        
        _, buffer = cv2.imencode('.jpg', frame)
        frame_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            "success": True,
            "frame": f"data:image/jpeg;base64,{frame_base64}"
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/detect', methods=['POST'])
def detect():
    """Detect objects in the current frame and return cropped preview"""
    global last_detection, last_cropped_image
    
    try:
        frame = camera.capture_frame()
        if frame is None:
            return jsonify({"success": False, "error": "Failed to capture frame"}), 500
        
        # Detect objects
        detections = object_detector.detect_objects(frame)
        
        if not detections:
            last_detection = None
            last_cropped_image = None
            return jsonify({
                "success": True,
                "detected": False,
                "message": "No objects detected"
            })
        
        # Select best object
        best_object = object_detector.select_best_object(detections, frame.shape)
        
        if best_object is None:
            last_detection = None
            last_cropped_image = None
            return jsonify({
                "success": True,
                "detected": False,
                "message": "Could not select object"
            })
        
        # Crop object
        cropped = object_detector.crop_object(frame, best_object['bbox'])
        
        # Get crop bbox for drawing
        crop_bbox = object_detector.get_crop_bbox(frame, best_object['bbox'])
        
        # Validate crop doesn't contain faces/hands
        if not object_detector.validate_crop(cropped):
            # Try next best object if available
            filtered_detections = [d for d in detections if d != best_object]
            best_object = object_detector.select_best_object(filtered_detections, frame.shape)
            if best_object is None:
                last_detection = None
                last_cropped_image = None
                return jsonify({
                    "success": True,
                    "detected": False,
                    "message": "Cropped image contains unwanted elements"
                })
            cropped = object_detector.crop_object(frame, best_object['bbox'])
            crop_bbox = object_detector.get_crop_bbox(frame, best_object['bbox'])
        
        # Store for later use
        last_detection = best_object
        last_cropped_image = cropped
        
        return jsonify({
            "success": True,
            "detected": True,
            "bbox": crop_bbox,
            "object_info": {
                "class": best_object['class_name'],
                "confidence": round(best_object['confidence'], 2)
            }
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/ask', methods=['POST'])
def ask():
    """Process a question about the current frame using detected object"""
    global last_cropped_image
    
    try:
        data = request.json
        question = data.get('question', '')
        
        if not question:
            return jsonify({"success": False, "error": "No question provided"}), 400
        
        # First, detect and crop the object
        frame = camera.capture_frame()
        if frame is None:
            return jsonify({"success": False, "error": "Failed to capture frame"}), 500
        
        detections = object_detector.detect_objects(frame)
        
        if not detections:
            return jsonify({
                "success": False,
                "error": "No objects detected in the image"
            }), 400
        
        best_object = object_detector.select_best_object(detections, frame.shape)
        
        if best_object is None:
            return jsonify({
                "success": False,
                "error": "Could not identify object to focus on"
            }), 400
        
        # Crop the object
        cropped = object_detector.crop_object(frame, best_object['bbox'])
        
        # Get crop bbox for drawing
        crop_bbox = object_detector.get_crop_bbox(frame, best_object['bbox'])
        
        # Validate crop doesn't contain faces/hands
        if not object_detector.validate_crop(cropped):
            # Try next best object if available
            filtered_detections = [d for d in detections if d != best_object]
            best_object = object_detector.select_best_object(filtered_detections, frame.shape)
            if best_object is None:
                return jsonify({
                    "success": False,
                    "error": "Cropped image contains unwanted elements"
                }), 400
            cropped = object_detector.crop_object(frame, best_object['bbox'])
            crop_bbox = object_detector.get_crop_bbox(frame, best_object['bbox'])
        
        # Process with vision model using cropped image
        answer = vision_model.process_query(cropped, question)
        
        return jsonify({
            "success": True,
            "answer": answer,
            "bbox": crop_bbox,
            "object_info": {
                "class": best_object['class_name'],
                "confidence": round(best_object['confidence'], 2)
            }
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/shutdown', methods=['POST'])
def shutdown():
    """Cleanup resources"""
    try:
        camera.release()
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=SERVER_PORT, debug=True)

