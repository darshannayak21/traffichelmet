import os
import subprocess
import sys

def install_requirements():
    """Install all required packages for production"""
    packages = [
        "ultralytics>=8.0.0",
        "opencv-python>=4.8.0",
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "numpy>=1.21.0",
        "scipy>=1.9.0",
        "Pillow>=9.0.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0",
        "pandas>=1.4.0",
        "tqdm>=4.64.0"
    ]
    
    print("📦 Installing production packages...")
    for package in packages:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✅ {package}")
        except subprocess.CalledProcessError:
            print(f"⚠️ Failed to install {package}")

def verify_dataset():
    """Verify the Smart Helmet dataset structure"""
    print("🔍 Verifying dataset structure...")
    
    required_paths = [
        "data/train/images",
        "data/train/labels", 
        "data/valid/images",
        "data/valid/labels",
        "data/test/images",
        "data/test/labels",
        "data/data.yaml"
    ]
    
    missing_paths = []
    for path in required_paths:
        if not os.path.exists(path):
            missing_paths.append(path)
    
    if missing_paths:
        print("❌ Missing dataset paths:")
        for path in missing_paths:
            print(f"   - {path}")
        return False
    else:
        print("✅ Dataset structure verified!")
        
        # Count images
        train_count = len([f for f in os.listdir("data/train/images") if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        valid_count = len([f for f in os.listdir("data/valid/images") if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        test_count = len([f for f in os.listdir("data/test/images") if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        
        print(f"📊 Dataset size: Train={train_count}, Valid={valid_count}, Test={test_count}")
        return True

def setup_production():
    """Complete production setup"""
    print("🏭 Setting up PRODUCTION helmet detection system...")
    print("=" * 60)
    
    # Install packages
    install_requirements()
    
    # Verify dataset
    if verify_dataset():
        print("✅ Production setup complete!")
        print("\n🚀 Usage:")
        print("1. Train: python production_train.py")
        print("2. Detect: python production_detect.py")
        print("3. Interface: python main.py")
        return True
    else:
        print("❌ Dataset setup incomplete!")
        return False

if __name__ == "__main__":
    setup_production()
