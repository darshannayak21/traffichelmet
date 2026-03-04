import os
import sys
import torch
import cv2
import ultralytics  # ← Add this line



def check_system():
    """Check system requirements"""
    try:
        import torch
        import cv2
        import ultralytics
        print("✅ All dependencies installed")
        
        if torch.cuda.is_available():
            print(f"🔥 GPU: {torch.cuda.get_device_name()}")
            print(f"💾 VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
        else:
            print("⚠️ CPU mode (slower)")
        
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        return False

def main():
    print("🏭 PRODUCTION HELMET DETECTION SYSTEM")
    print("=" * 60)
    print("🎯 Smart Helmet Dataset | Multi-Object Tracking | Production-Grade")
    print()
    
    if not check_system():
        print("Run: python setup_production.py")
        return
    
    # Check components
    dataset_ready = os.path.exists("data/data.yaml")
    model_ready = any([
        os.path.exists("production_models/production_helmet_detector/weights/best.pt"),
        os.path.exists("runs/detect/production_helmet_detector/weights/best.pt"),
        os.path.exists("best_helmet_model.pt")
    ])
    
    print(f"📊 Dataset: {'✅ Ready' if dataset_ready else '❌ Setup needed'}")
    print(f"🤖 Model: {'✅ Trained' if model_ready else '❌ Training needed'}")
    
    print("\n🎮 Choose option:")
    print("1. 🔧 Setup production environment")
    print("2. 🚀 Train production model (2-4 hours)")
    print("3. 🎯 Production helmet detection")
    print("4. ℹ️ System information")
    print("5. 🧪 Quick test detection")
    
    choice = input("\nChoice (1-5): ").strip()
    
    if choice == "1":
        print("🔧 Setting up production environment...")
        from setup_production import setup_production
        setup_production()
        
    elif choice == "2":
        if not dataset_ready:
            print("❌ Dataset not ready! Run option 1 first.")
            return
        print("🚀 Starting production training...")
        from production_train import main as train_main
        train_main()
        
    elif choice == "3":
        print("🎯 Starting production detection...")
        from production_detect import main as detect_main
        detect_main()
        
    elif choice == "4":
        show_system_info()
        
    elif choice == "5":
        if not model_ready:
            print("⚠️ No trained model found - using pre-trained YOLO")
        print("🧪 Quick test detection...")
        from production_detect import ProductionHelmetDetector
        
        detector = ProductionHelmetDetector()
        video_path = input("Video path: ")
        
        if os.path.exists(video_path):
            detector.detect_video_production(
                video_path, "quick_test.mp4", 
                enhance_frames=True, frame_skip=2, save_results=True)
        else:
            print("❌ Video file not found!")
    
    else:
        print("❌ Invalid choice!")

def show_system_info():
    """Show detailed system information"""
    print("\n🖥️ SYSTEM INFORMATION")
    print("=" * 40)
    
    try:
        import torch
        import cv2
        from ultralytics import YOLO
        
        print(f"Python: {sys.version.split()[0]}")
        print(f"PyTorch: {torch.__version__}")
        print(f"OpenCV: {cv2.__version__}")
        print(f"Ultralytics: {ultralytics.__version__}")
        
        if torch.cuda.is_available():
            print(f"\n🔥 GPU Information:")
            print(f"   Device: {torch.cuda.get_device_name()}")
            print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
            print(f"   CUDA: {torch.version.cuda}")
            print(f"   cuDNN: {torch.backends.cudnn.version()}")
        else:
            print("\n⚠️ CUDA not available - using CPU")
        
        # Dataset info
        if os.path.exists("data"):
            train_images = len([f for f in os.listdir("data/train/images") if f.lower().endswith(('.jpg', '.png', '.jpeg'))]) if os.path.exists("data/train/images") else 0
            valid_images = len([f for f in os.listdir("data/valid/images") if f.lower().endswith(('.jpg', '.png', '.jpeg'))]) if os.path.exists("data/valid/images") else 0
            test_images = len([f for f in os.listdir("data/test/images") if f.lower().endswith(('.jpg', '.png', '.jpeg'))]) if os.path.exists("data/test/images") else 0
            
            print(f"\n📊 Dataset Information:")
            print(f"   Train images: {train_images}")
            print(f"   Validation images: {valid_images}")
            print(f"   Test images: {test_images}")
            print(f"   Total: {train_images + valid_images + test_images}")
        
        # Model info
        model_paths = [
            "production_models/production_helmet_detector/weights/best.pt",
            "runs/detect/production_helmet_detector/weights/best.pt",
            "best_helmet_model.pt"
        ]
        
        print(f"\n🤖 Model Information:")
        for path in model_paths:
            if os.path.exists(path):
                size = os.path.getsize(path) / 1e6
                print(f"   ✅ {path} ({size:.1f}MB)")
            else:
                print(f"   ❌ {path}")
        
        print(f"\n🎯 Production Features:")
        print(f"   ✅ Multi-object tracking")
        print(f"   ✅ Fast vehicle detection")
        print(f"   ✅ Long distance detection")
        print(f"   ✅ Temporal smoothing")
        print(f"   ✅ Smart helmet classification")
        print(f"   ✅ Real-time processing")
        
    except Exception as e:
        print(f"❌ Error getting system info: {e}")

if __name__ == "__main__":
    main()
