from ultralytics import YOLO
import numpy as np
import cv2
from typing import Optional, Tuple, Dict


class ObjectDetector:
    def __init__(self):
        self.model: Optional[YOLO] = None
        self.model_name = "yolov8n.pt"
    
    def load(self):
        """Load the YOLO detection model"""
        print(f"Loading object detection model {self.model_name}...")
        try:
            self.model = YOLO(self.model_name)
            print("Object detection model loaded successfully")
        except Exception as e:
            print(f"Error loading detection model: {e}")
            raise
    
    def detect_objects(self, image: np.ndarray) -> list:
        """Detect objects in the image and return list of detections"""
        if self.model is None:
            return []
        
        try:
            results = self.model(image, verbose=False)
            detections = []
            
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = float(box.conf[0].cpu().numpy())
                    class_id = int(box.cls[0].cpu().numpy())
                    class_name = self.model.names[class_id]
                    
                    detections.append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': confidence,
                        'class_id': class_id,
                        'class_name': class_name,
                        'center': [int((x1 + x2) / 2), int((y1 + y2) / 2)]
                    })
            
            return detections
        except Exception as e:
            print(f"Error detecting objects: {e}")
            return []
    
    def select_best_object(self, detections: list, image_shape: Tuple[int, int]) -> Optional[Dict]:
        """Select the best object to focus on - minimal filtering, maximum scoring"""
        if not detections:
            return None
        
        # Only exclude these classes
        excluded_classes = ['person', 'hand', 'face']
        
        # Prioritize classes that are likely to be held objects
        preferred_classes = [
            'pen', 'pencil', 'book', 'mobile phone', 'remote', 'keyboard', 'mouse',
            'cup', 'bottle', 'fork', 'knife', 'spoon', 'bowl', 'apple', 'banana',
            'scissors', 'umbrella', 'backpack', 'handbag', 'suitcase',
            'watch', 'clock', 'vase', 'potted plant', 'toothbrush'
        ]
        
        # Detect exclusion zones for scoring (not filtering)
        exclusion_zones = []
        for det in detections:
            class_name = det['class_name'].lower()
            if any(excluded in class_name for excluded in excluded_classes):
                x1, y1, x2, y2 = det['bbox']
                # Smaller expansion for scoring (10% instead of 15%)
                padding = int((x2 - x1 + y2 - y1) / 20.0)  # ~10% expansion
                exclusion_zones.append([
                    max(0, x1 - padding),
                    max(0, y1 - padding),
                    min(image_shape[1], x2 + padding),
                    min(image_shape[0], y2 + padding)
                ])
        
        filtered_detections = []
        image_area = image_shape[0] * image_shape[1]
        
        def overlaps_exclusion_zone(bbox, zones):
            """Check if bounding box overlaps with any exclusion zone and return overlap ratio"""
            x1, y1, x2, y2 = bbox
            max_overlap_ratio = 0.0
            obj_area = (x2 - x1) * (y2 - y1)
            
            for ex_x1, ex_y1, ex_x2, ex_y2 in zones:
                if not (x2 < ex_x1 or x1 > ex_x2 or y2 < ex_y1 or y1 > ex_y2):
                    overlap_x1 = max(x1, ex_x1)
                    overlap_y1 = max(y1, ex_y1)
                    overlap_x2 = min(x2, ex_x2)
                    overlap_y2 = min(y2, ex_y2)
                    if overlap_x2 > overlap_x1 and overlap_y2 > overlap_y1:
                        overlap_area = (overlap_x2 - overlap_x1) * (overlap_y2 - overlap_y1)
                        overlap_ratio = overlap_area / obj_area if obj_area > 0 else 0
                        max_overlap_ratio = max(max_overlap_ratio, overlap_ratio)
            return max_overlap_ratio
        
        # Minimal filtering: Only exclude person/hand/face and extremely large objects
        for det in detections:
            class_name = det['class_name'].lower()
            
            # Skip excluded classes entirely
            if any(excluded in class_name for excluded in excluded_classes):
                continue
            
            # Calculate object size
            bbox = det['bbox']
            x1, y1, x2, y2 = bbox
            obj_area = (x2 - x1) * (y2 - y1)
            obj_size_ratio = obj_area / image_area
            
            # Only exclude extremely large objects (>80% of image)
            if obj_size_ratio > 0.80:
                continue
            
            # Lower confidence threshold (0.20 instead of 0.25)
            if det['confidence'] < 0.20:
                continue
            
            # Calculate overlap ratio for scoring (not filtering)
            overlap_ratio = overlaps_exclusion_zone(bbox, exclusion_zones)
            det['exclusion_overlap'] = overlap_ratio
            filtered_detections.append(det)
        
        if not filtered_detections:
            # Very permissive fallback: only exclude person/hand/face and extremely large objects
            for det in detections:
                class_name = det['class_name'].lower()
                if any(excluded in class_name for excluded in excluded_classes):
                    continue
                
                bbox = det['bbox']
                x1, y1, x2, y2 = bbox
                obj_area = (x2 - x1) * (y2 - y1)
                obj_size_ratio = obj_area / image_area
                
                # Only exclude extremely large objects (>90% of image)
                if obj_size_ratio > 0.90:
                    continue
                
                # Very low confidence threshold for fallback (0.15)
                if det['confidence'] < 0.15:
                    continue
                
                overlap_ratio = overlaps_exclusion_zone(bbox, exclusion_zones)
                det['exclusion_overlap'] = overlap_ratio
                filtered_detections.append(det)
        
        if not filtered_detections:
            return None
        
        if len(filtered_detections) == 1:
            return filtered_detections[0]
        
        image_center = [image_shape[1] // 2, image_shape[0] // 2]
        image_area = image_shape[0] * image_shape[1]
        
        best_score = -1
        best_detection = None
        
        for det in filtered_detections:
            bbox = det['bbox']
            x1, y1, x2, y2 = bbox
            
            # Calculate object area
            obj_area = (x2 - x1) * (y2 - y1)
            obj_size_ratio = obj_area / image_area
            
            # Calculate distance from image center
            center = det['center']
            distance = np.sqrt(
                (center[0] - image_center[0]) ** 2 + 
                (center[1] - image_center[1]) ** 2
            )
            
            # Normalize distance (max distance is diagonal)
            max_distance = np.sqrt(image_center[0] ** 2 + image_center[1] ** 2)
            normalized_distance = distance / max_distance if max_distance > 0 else 1.0
            
            # Score components:
            # 1. Confidence (higher is better) - most important
            confidence_score = det['confidence']
            
            # 2. Prefer objects closer to center
            center_score = 1 - normalized_distance
            
            # 3. Size preference - prefer medium-sized objects (1-40% of image)
            if 0.01 <= obj_size_ratio <= 0.40:
                size_score = 1.0
            elif 0.005 <= obj_size_ratio < 0.01:
                size_score = 0.8  # Small but acceptable
            elif 0.40 < obj_size_ratio <= 0.60:
                size_score = 0.7  # Getting large
            elif obj_size_ratio < 0.005:
                size_score = 0.5  # Very small
            else:
                size_score = 0.6  # Large but acceptable
            
            # 4. Bonus for preferred classes
            class_name = det['class_name'].lower()
            class_bonus = 1.3 if any(pref in class_name for pref in preferred_classes) else 1.0
            
            # 5. Penalty for exclusion zone overlap (penalize but don't exclude)
            exclusion_overlap = det.get('exclusion_overlap', 0.0)
            # More lenient penalty: only penalize significantly if overlap >50%
            if exclusion_overlap > 0.50:
                overlap_penalty = max(0.6, 1.0 - exclusion_overlap * 0.5)  # Less severe penalty
            else:
                overlap_penalty = 1.0  # No penalty for small overlaps
            
            # 6. Position bonus/penalty - prefer center-middle region
            y_position = center[1] / image_shape[0]  # 0 = top, 1 = bottom
            x_position = center[0] / image_shape[1]  # 0 = left, 1 = right
            
            # Simplified position scoring - less severe penalties
            if y_position < 0.20:
                position_bonus = 0.7  # Penalty for top region (was 0.4)
            elif y_position < 0.30:
                position_bonus = 0.85  # Smaller penalty (was 0.6)
            elif x_position < 0.05 or x_position > 0.95:
                position_bonus = 0.8  # Penalty for very far edges
            elif x_position < 0.10 or x_position > 0.90:
                position_bonus = 0.9  # Small penalty for edges
            # Strong bonus for center-middle region (ideal holding position)
            elif 0.30 <= y_position <= 0.85 and 0.10 <= x_position <= 0.90:
                position_bonus = 1.4  # Strong bonus (was 1.3)
            elif 0.25 <= y_position <= 0.90 and 0.05 <= x_position <= 0.95:
                position_bonus = 1.2
            else:
                position_bonus = 1.0
            
            # Combined score - simplified formula
            # Confidence is most important, then position, then size
            score = (
                confidence_score * 0.5 +  # Increased weight on confidence
                center_score * 0.2 +
                size_score * 0.3
            ) * class_bonus * position_bonus * overlap_penalty
            
            if score > best_score:
                best_score = score
                best_detection = det
        
        return best_detection
    
    def crop_object(self, image: np.ndarray, bbox: list, padding: int = 20) -> np.ndarray:
        """Crop the object from the image with Phase 1 adaptive padding"""
        x1, y1, x2, y2 = bbox
        
        h, w = image.shape[:2]
        obj_width = x2 - x1
        obj_height = y2 - y1
        
        # Phase 1: Adaptive padding based on object size
        # Smaller objects get less padding (5-10% of object dimensions)
        adaptive_padding_x = max(3, min(15, int(obj_width * 0.08)))
        adaptive_padding_y = max(3, min(15, int(obj_height * 0.08)))
        
        # Phase 1: Reduce padding if object is near edges (avoid including hands/face)
        # No padding on top if near top edge (avoid face region)
        if y1 < h * 0.25:
            adaptive_padding_y = 0
        
        # Minimal padding on sides if near edges
        if x1 < w * 0.15:
            adaptive_padding_x = max(2, adaptive_padding_x // 3)
        if x2 > w * 0.85:
            adaptive_padding_x = max(2, adaptive_padding_x // 3)
        
        # Add padding
        x1 = max(0, x1 - adaptive_padding_x)
        y1 = max(0, y1 - adaptive_padding_y)
        x2 = min(w, x2 + adaptive_padding_x)
        y2 = min(h, y2 + adaptive_padding_y)
        
        # Ensure we have a valid crop
        if x2 <= x1 or y2 <= y1:
            return image
        
        cropped = image[y1:y2, x1:x2]
        
        # Resize if too small (maintain aspect ratio, min 224x224)
        min_size = 224
        h_crop, w_crop = cropped.shape[:2]
        
        if h_crop < min_size or w_crop < min_size:
            scale = max(min_size / h_crop, min_size / w_crop)
            new_h = int(h_crop * scale)
            new_w = int(w_crop * scale)
            cropped = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        return cropped
    
    def get_crop_bbox(self, image: np.ndarray, bbox: list) -> list:
        """Get the bounding box coordinates after padding (for drawing on video)"""
        x1, y1, x2, y2 = bbox
        
        h, w = image.shape[:2]
        obj_width = x2 - x1
        obj_height = y2 - y1
        
        # Adaptive padding
        adaptive_padding_x = max(3, min(15, int(obj_width * 0.08)))
        adaptive_padding_y = max(3, min(15, int(obj_height * 0.08)))
        
        # Reduce padding if object is near edges
        if y1 < h * 0.25:
            adaptive_padding_y = 0
        
        if x1 < w * 0.15:
            adaptive_padding_x = max(2, adaptive_padding_x // 3)
        if x2 > w * 0.85:
            adaptive_padding_x = max(2, adaptive_padding_x // 3)
        
        # Calculate final bbox
        final_x1 = max(0, x1 - adaptive_padding_x)
        final_y1 = max(0, y1 - adaptive_padding_y)
        final_x2 = min(w, x2 + adaptive_padding_x)
        final_y2 = min(h, y2 + adaptive_padding_y)
        
        return [final_x1, final_y1, final_x2, final_y2]
    
    def validate_crop(self, cropped_image: np.ndarray) -> bool:
        """Relaxed validation - cropped image should not be dominated by faces/hands"""
        if self.model is None:
            return True
        
        try:
            # Re-detect in cropped image
            cropped_detections = self.detect_objects(cropped_image)
            
            # Relaxed check - reject only if face/hand/person dominates the crop (>30% of crop area)
            excluded_classes = ['person', 'hand', 'face']
            h, w = cropped_image.shape[:2]
            crop_area = h * w
            
            for det in cropped_detections:
                class_name = det['class_name'].lower()
                if any(excluded in class_name for excluded in excluded_classes):
                    bbox = det['bbox']
                    obj_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                    if obj_area / crop_area > 0.30:  # Relaxed threshold: 30% (was 25%)
                        return False
            
            return True
        except:
            return True  # If validation fails, allow crop (be more permissive)

