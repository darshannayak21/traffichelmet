import os
import cv2
import numpy as np
from pathlib import Path
import yaml

def validate_video(video_path):
    """Validate video file"""
    if not os.path.exists(video_path):
        return False, "Video file not found"
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, "Cannot open video file"
    
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    cap.release()
    
    info = {
        'frames': frame_count,
        'fps': fps,
        'width': width,
        'height': height,
        'duration': frame_count / fps if fps > 0 else 0
    }
    
    return True, info

def create_output_directory(base_path="outputs"):
    """Create output directory with timestamp"""
    from datetime import datetime
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(base_path) / f"detection_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    return str(output_dir)

def save_detection_report(results, output_path):
    """Save detection results to report"""
    report_content = f"""
🏭 PRODUCTION HELMET DETECTION REPORT
{'='*50}

📊 PROCESSING SUMMARY:
- Total Processing Time: {results['total_time']/60:.1f} minutes
- Average FPS: {results['avg_fps']:.1f}
- Frames Processed: {results['frames_processed']}/{results['total_frames']}
- Unique Objects Tracked: {results['unique_tracks']}

🎯 DETECTION RESULTS:
- Helmet Detections: {results['helmet_detections']}
- No Helmet Detections: {results['no_helmet_detections']}
- Vehicle Detections: {results['vehicle_detections']}
- Helmet Compliance Rate: {results['compliance_rate']:.1f}%

⚡ PERFORMANCE METRICS:
- Average Detection Time: {results['avg_detection_time']:.1f}ms per frame
- Processing Efficiency: {(results['frames_processed']/results['total_frames'])*100:.1f}%

📁 OUTPUT:
- Video File: {results['output_path']}
- Report Generated: {output_path}

🏭 PRODUCTION-GRADE HELMET DETECTION COMPLETED ✅
    """
    
    with open(output_path, 'w') as f:
        f.write(report_content)
    
    print(f"📝 Detection report saved: {output_path}")

def optimize_video_settings(video_info):
    """Recommend optimal settings based on video"""
    width, height = video_info['width'], video_info['height']
    fps = video_info['fps']
    
    # Resolution-based recommendations
    if width * height > 1920 * 1080:  # 4K+
        return {
            'frame_skip': 2,
            'enhancement': True,
            'batch_size': 16
        }
    elif width * height > 1280 * 720:  # HD+
        return {
            'frame_skip': 1,
            'enhancement': True,
            'batch_size': 24
        }
    else:  # Lower resolution
        return {
            'frame_skip': 1,
            'enhancement': False,
            'batch_size': 32
        }
