import cv2
import numpy as np
from ultralytics import YOLO
import os
import time
import torch
import gc
from collections import defaultdict, deque
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

class ProductionHelmetDetector:
    def __init__(self, model_path=None, confidence_threshold=0.65):
        self.model = None
        self.confidence_threshold = confidence_threshold
        
        # Production tracking system
        self.trackers = {}
        self.next_id = 1
        self.track_decisions = defaultdict(lambda: deque(maxlen=25))
        self.track_confidences = defaultdict(lambda: deque(maxlen=25))
        self.position_history = defaultdict(lambda: deque(maxlen=10))
        self.track_final_labels = {}  # Lock final decisions
        
        # ONLY helmet detection classes (NO vehicles)
        self.helmet_classes = {
            0: ('driver_with_helmet', True),
            1: ('driver_without_helmet', False),
            2: ('passenger_with_helmet', True), 
            3: ('passenger_without_helmet', False)
        }
        
        # Production parameters
        self.min_confidence = 0.65
        self.decision_threshold = 0.85
        self.stability_frames = 15
        self.iou_threshold = 0.25
        
        self.load_model(model_path)
        self.clear_memory()
    
    def load_model(self, model_path=None):
        """Load production model"""
        possible_paths = [
            model_path,
            "production_models/production_helmet_detector/weights/best.pt",
            "runs/detect/production_helmet_detector/weights/best.pt", 
            "best_helmet_model.pt"
        ]
        
        model_loaded = False
        for path in possible_paths:
            if path and os.path.exists(path):
                try:
                    self.model = YOLO(path)
                    print(f"✅ Production model loaded: {path}")
                    model_loaded = True
                    break
                except Exception:
                    continue
        
        if not model_loaded:
            print("⚠️ Using YOLOv8 fallback")
            self.model = YOLO("yolov8s.pt")
    
    def clear_memory(self):
        """Memory optimization"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            gc.collect()
    
    def calculate_iou(self, box1, box2):
        """Calculate IoU between two boxes"""
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # Intersection coordinates
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i < x1_i or y2_i < y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def apply_production_nms(self, detections):
        """Production-grade NMS to prevent conflicts"""
        if len(detections) <= 1:
            return detections
        
        # Sort by confidence (highest first)
        detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
        
        keep = []
        for detection in detections:
            should_keep = True
            for kept_detection in keep:
                iou = self.calculate_iou(detection['bbox'], kept_detection['bbox'])
                if iou > self.iou_threshold:
                    should_keep = False
                    break
            
            if should_keep:
                keep.append(detection)
        
        return keep
    
    def production_helmet_classification(self, class_id, track_id, confidence):
        """Production-grade helmet classification"""
        if class_id not in self.helmet_classes:
            return None, None, None, 0.0
        
        class_name, has_helmet = self.helmet_classes[class_id]
        
        if confidence < self.min_confidence:
            return None, None, None, 0.0
        
        # Store decision and confidence
        self.track_decisions[track_id].append(has_helmet)
        self.track_confidences[track_id].append(confidence)
        
        # Production decision making with strong consensus
        if len(self.track_decisions[track_id]) >= 10:
            decisions = list(self.track_decisions[track_id])
            confidences = list(self.track_confidences[track_id])
            
            # Weighted voting with exponential recency bias
            total_weight = 0
            weighted_sum = 0
            
            for i, (decision, conf) in enumerate(zip(decisions, confidences)):
                # Exponential weight for recent frames (2x multiplier)
                weight = conf * (2.0 ** (i / len(decisions)))
                weighted_sum += decision * weight
                total_weight += weight
            
            final_score = weighted_sum / total_weight if total_weight > 0 else 0.5
            
            # Very strong decision threshold
            if final_score > self.decision_threshold:
                final_decision = True
                final_label = "HELMET"
                emoji = "🟢"
                final_conf = final_score
            elif final_score < (1 - self.decision_threshold):
                final_decision = False
                final_label = "NO HELMET"
                emoji = "🔴"
                final_conf = 1 - final_score
            else:
                return None, None, None, 0.5  # Skip uncertain
            
            # Lock the decision to prevent future conflicts
            self.track_final_labels[track_id] = (final_decision, final_label, emoji, final_conf)
            return final_decision, final_label, emoji, final_conf
        
        # Return locked decision if exists
        if track_id in self.track_final_labels:
            return self.track_final_labels[track_id]
        
        # Single frame decision
        status = "HELMET" if has_helmet else "NO HELMET"
        emoji = "🟢" if has_helmet else "🔴"
        return has_helmet, status, emoji, confidence
    
    def production_tracking(self, detections, frame_width, frame_height):
        """Production tracking with Hungarian algorithm"""
        if len(detections) == 0:
            # Age existing trackers
            to_remove = []
            for track_id in self.trackers:
                self.trackers[track_id]['age'] += 1
                if self.trackers[track_id]['age'] > 25:
                    to_remove.append(track_id)
            
            for track_id in to_remove:
                self._cleanup_tracker(track_id)
            return []
        
        # Apply production NMS to remove conflicts
        detections = self.apply_production_nms(detections)
        
        # Prepare detection data
        detection_data = []
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            center = ((x1 + x2) / 2, (y1 + y2) / 2)
            area = (x2 - x1) * (y2 - y1)
            detection_data.append({
                'center': center,
                'area': area,
                'detection': det
            })
        
        matched_tracks = []
        
        if len(self.trackers) == 0:
            # Create new trackers
            for det_data in detection_data:
                track_id = self._create_tracker(det_data)
                matched_tracks.append({
                    'track_id': track_id,
                    'detection': det_data['detection'],
                    'stable': False
                })
        else:
            # Hungarian algorithm matching
            matched_tracks = self._hungarian_matching(detection_data, frame_width, frame_height)
        
        return matched_tracks
    
    def _hungarian_matching(self, detection_data, frame_width, frame_height):
        """Hungarian algorithm for optimal detection-tracker matching"""
        if not detection_data or not self.trackers:
            return []
        
        # Get tracker data
        tracker_ids = list(self.trackers.keys())
        tracker_centers = [self.trackers[tid]['center'] for tid in tracker_ids]
        
        # Calculate cost matrix (distance + area difference)
        detection_centers = [dd['center'] for dd in detection_data]
        distance_matrix = cdist(detection_centers, tracker_centers)
        
        # Normalize distances
        max_distance = min(frame_width, frame_height) * 0.15
        cost_matrix = distance_matrix / max_distance
        
        # Add area similarity cost
        for i, det_data in enumerate(detection_data):
            for j, track_id in enumerate(tracker_ids):
                area_diff = abs(det_data['area'] - self.trackers[track_id]['area'])
                area_cost = area_diff / max(det_data['area'], self.trackers[track_id]['area'])
                cost_matrix[i, j] += area_cost * 0.3
        
        # Hungarian assignment
        row_indices, col_indices = linear_sum_assignment(cost_matrix)
        
        matched_tracks = []
        used_trackers = set()
        used_detections = set()
        
        # Process assignments
        for row, col in zip(row_indices, col_indices):
            if cost_matrix[row, col] < 1.2:  # Threshold for valid assignment
                track_id = tracker_ids[col]
                det_data = detection_data[row]
                
                # Update tracker
                self._update_tracker(track_id, det_data)
                
                is_stable = (self.trackers[track_id]['hits'] >= self.stability_frames and
                           len(self.position_history[track_id]) >= 8)
                
                matched_tracks.append({
                    'track_id': track_id,
                    'detection': det_data['detection'],
                    'stable': is_stable
                })
                
                used_trackers.add(col)
                used_detections.add(row)
        
        # Create new trackers for unmatched detections
        for i, det_data in enumerate(detection_data):
            if i not in used_detections:
                track_id = self._create_tracker(det_data)
                matched_tracks.append({
                    'track_id': track_id,
                    'detection': det_data['detection'],
                    'stable': False
                })
        
        # Age unmatched trackers
        for j, track_id in enumerate(tracker_ids):
            if j not in used_trackers:
                self.trackers[track_id]['age'] += 1
        
        return matched_tracks
    
    def _create_tracker(self, det_data):
        """Create new tracker"""
        track_id = self.next_id
        self.next_id += 1
        
        center = det_data['center']
        self.trackers[track_id] = {
            'center': center,
            'age': 0,
            'hits': 1,
            'bbox': det_data['detection']['bbox'],
            'area': det_data['area']
        }
        
        self.position_history[track_id].append(center)
        return track_id
    
    def _update_tracker(self, track_id, det_data):
        """Update existing tracker"""
        center = det_data['center']
        self.trackers[track_id].update({
            'center': center,
            'age': 0,
            'hits': self.trackers[track_id]['hits'] + 1,
            'bbox': det_data['detection']['bbox'],
            'area': det_data['area']
        })
        self.position_history[track_id].append(center)
    
    def _cleanup_tracker(self, track_id):
        """Clean up old tracker"""
        if track_id in self.trackers:
            del self.trackers[track_id]
        if track_id in self.track_decisions:
            del self.track_decisions[track_id]
        if track_id in self.track_confidences:
            del self.track_confidences[track_id]
        if track_id in self.position_history:
            del self.position_history[track_id]
        if track_id in self.track_final_labels:
            del self.track_final_labels[track_id]
    
    def production_filtering(self, box_width, box_height, frame_width, frame_height):
        """Production filtering for human riders only"""
        # Minimum size for human detection
        min_size = max(30, min(frame_width, frame_height) * 0.025)
        if box_width < min_size or box_height < min_size:
            return False
        
        # Maximum size to prevent vehicle detection
        max_width = frame_width * 0.35
        max_height = frame_height * 0.45
        if box_width > max_width or box_height > max_height:
            return False
        
        # Human proportions (avoid wide vehicle shapes)
        aspect_ratio = box_height / max(box_width, 1)
        if aspect_ratio < 0.9 or aspect_ratio > 2.8:
            return False
        
        # Area constraints for human-sized objects
        area = box_width * box_height
        frame_area = frame_width * frame_height
        area_ratio = area / frame_area
        if area_ratio < 0.005 or area_ratio > 0.12:
            return False
        
        return True
    
    def production_enhance_frame(self, frame):
        """Production frame enhancement"""
        enhanced = frame.copy()
        
        # LAB color space enhancement
        lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Adaptive CLAHE based on lighting
        brightness = np.mean(l)
        if brightness < 75:
            clahe = cv2.createCLAHE(clipLimit=3.8, tileGridSize=(8,8))
        elif brightness > 165:
            clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8,8))
        else:
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        # Adaptive sharpening
        kernel = np.array([[-0.4, -0.4, -0.4],
                          [-0.4,  4.2, -0.4],
                          [-0.4, -0.4, -0.4]])
        enhanced = cv2.filter2D(enhanced, -1, kernel)
        
        # Bilateral noise reduction
        enhanced = cv2.bilateralFilter(enhanced, 7, 85, 85)
        
        return enhanced
    
    def detect_video_production(self, video_path, output_path="production_helmet_detection.mp4",
                               enhance_frames=True, frame_skip=1, save_results=True):
        """Production video detection system"""
        
        if not os.path.exists(video_path):
            print(f"❌ Video not found: {video_path}")
            return None
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Cannot open video: {video_path}")
            return None
        
        # Video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"🏭 PRODUCTION Helmet Detection System")
        print(f"📊 Video: {width}x{height} @ {fps}fps, {total_frames} frames")
        print(f"🎯 Human-Only Detection: ENABLED")
        print(f"⚡ Hungarian Tracking: ENABLED") 
        print(f"🔧 Conflict Resolution: ENABLED")
        
        # Output setup
        if save_results:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        else:
            out = None
        
        # Counters
        frame_count = 0
        processed_frames = 0
        helmet_count = 0
        no_helmet_count = 0
        unique_tracks = set()
        
        print("🚀 Starting PRODUCTION helmet detection...")
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                if frame_count % frame_skip != 0:
                    if out:
                        out.write(frame)
                    continue
                
                processed_frames += 1
                frame_start = time.time()
                
                # Production enhancement
                if enhance_frames:
                    detection_frame = self.production_enhance_frame(frame)
                else:
                    detection_frame = frame
                
                # High-precision detection
                results = self.model(detection_frame,
                                   conf=self.confidence_threshold,
                                   iou=0.2,  # Lower IoU for better separation
                                   verbose=False,
                                   imgsz=640,
                                   max_det=25)
                
                # Collect ONLY helmet-related detections
                current_detections = []
                for result in results:
                    if result.boxes is not None:
                        for box in result.boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            confidence = float(box.conf[0])
                            class_id = int(box.cls[0])
                            class_name = self.model.names[class_id]
                            
                            # ONLY accept helmet classes
                            if class_id not in self.helmet_classes:
                                continue
                            
                            box_width, box_height = x2 - x1, y2 - y1
                            
                            # Production filtering for humans only
                            if not self.production_filtering(box_width, box_height, width, height):
                                continue
                            
                            current_detections.append({
                                'bbox': (x1, y1, x2, y2),
                                'confidence': confidence,
                                'class_id': class_id,
                                'class_name': class_name
                            })
                
                # Production tracking
                tracked_objects = self.production_tracking(current_detections, width, height)
                
                # Process and visualize ONLY confirmed human detections
                for tracked_obj in tracked_objects:
                    track_id = tracked_obj['track_id']
                    detection = tracked_obj['detection']
                    stable = tracked_obj['stable']
                    
                    x1, y1, x2, y2 = detection['bbox']
                    confidence = detection['confidence']
                    class_id = detection['class_id']
                    
                    unique_tracks.add(track_id)
                    
                    # Production classification
                    has_helmet, status, emoji, helmet_conf = self.production_helmet_classification(
                        class_id, track_id, confidence)
                    
                    # Only show confirmed decisions
                    if has_helmet is True:
                        color = (0, 255, 0)  # GREEN
                        helmet_count += 1
                        final_label = f"{emoji} HELMET"
                    elif has_helmet is False:
                        color = (0, 0, 255)  # RED
                        no_helmet_count += 1
                        final_label = f"{emoji} NO HELMET"
                    else:
                        continue  # Skip uncertain
                    
                    # Production visualization
                    thickness = 5 if stable else 3
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                    
                    # Professional labeling
                    label_text = f"{final_label} {helmet_conf:.2f}"
                    track_text = f"ID:{track_id}"
                    
                    # Label background
                    label_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
                    track_size = cv2.getTextSize(track_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
                    label_width = max(label_size[0], track_size[0]) + 15
                    label_height = label_size[1] + track_size[1] + 18
                    
                    cv2.rectangle(frame, (x1, y1-label_height), 
                                (x1+label_width, y1), color, -1)
                    
                    # Draw text
                    cv2.putText(frame, label_text, (x1+8, y1-track_size[1]-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    cv2.putText(frame, track_text, (x1+8, y1-4),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                
                # Professional watermark
                cv2.putText(frame, "PRODUCTION HELMET DETECTION SYSTEM", 
                          (15, height-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                if out:
                    out.write(frame)
                
                # Progress
                if processed_frames % 25 == 0:
                    progress = (frame_count / total_frames) * 100
                    elapsed = time.time() - start_time
                    fps_current = processed_frames / elapsed
                    eta = (total_frames - frame_count) / (frame_count / elapsed) / 60
                    
                    print(f"🔄 {frame_count}/{total_frames} ({progress:.1f}%) | "
                          f"{fps_current:.1f} FPS | Riders: {len(unique_tracks)} | ETA: {eta:.1f}min")
                
                self.clear_memory()
        
        finally:
            cap.release()
            if out:
                out.release()
            cv2.destroyAllWindows()
            self.clear_memory()
        
        # Final results
        total_time = time.time() - start_time
        avg_fps = processed_frames / total_time
        total_detections = helmet_count + no_helmet_count
        compliance = (helmet_count / max(total_detections, 1)) * 100
        
        results = {
            'total_time': total_time,
            'avg_fps': avg_fps,
            'frames_processed': processed_frames,
            'unique_tracks': len(unique_tracks),
            'helmet_detections': helmet_count,
            'no_helmet_detections': no_helmet_count,
            'compliance_rate': compliance,
            'output_path': output_path if save_results else None
        }
        
        print(f"\n🏭 PRODUCTION DETECTION COMPLETE!")
        print(f"📁 Output: {output_path if save_results else 'No file saved'}")
        print(f"⚡ Time: {total_time/60:.1f} minutes")
        print(f"⚡ FPS: {avg_fps:.1f}")
        print(f"👥 Unique Riders: {len(unique_tracks)}")
        print(f"🟢 With Helmet: {helmet_count}")
        print(f"🔴 Without Helmet: {no_helmet_count}")
        print(f"📊 Compliance: {compliance:.1f}%")
        print(f"🏭 PRODUCTION GRADE ACHIEVED!")
        
        return results


def main():
    print("🏭 PRODUCTION-GRADE Helmet Detection System")
    print("=" * 65)
    print("🎯 Features: Human-Only | Conflict-Free | Hungarian Tracking | Production Ready")
    
    # Configuration
    model_path = input("🤖 Model path (Enter for auto): ").strip() or None
    
    confidence = input("🎯 Confidence (0.6-0.8, default 0.65): ").strip()
    try:
        confidence = float(confidence) if confidence else 0.65
    except:
        confidence = 0.65
    
    enhance = input("🔧 Enable enhancement? (Y/n): ").strip().lower()
    enhance = enhance != 'n'
    
    save = input("💾 Save output? (Y/n): ").strip().lower()
    save = save != 'n'
    
    print(f"\n🚀 Initializing PRODUCTION detector...")
    detector = ProductionHelmetDetector(model_path=model_path, confidence_threshold=confidence)
    
    video_path = input("\n📁 Video path: ").strip()
    
    if save:
        output_name = input("💾 Output (default: production_result.mp4): ").strip()
        output_name = output_name or "production_result.mp4"
    else:
        output_name = "temp.mp4"
    
    # Run production detection
    results = detector.detect_video_production(
        video_path=video_path,
        output_path=output_name,
        enhance_frames=enhance,
        frame_skip=1,
        save_results=save
    )
    
    if results:
        print(f"\n✅ Production detection completed!")
        if save:
            print(f"📁 Results: {output_name}")

if __name__ == "__main__":
    main()
