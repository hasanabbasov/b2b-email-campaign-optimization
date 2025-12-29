"""
Ana Pipeline - Tüm modülleri çalıştırır
"""
import os
import sys


def run_module(module_name, script_name):
    """Belirtilen modülün scriptini çalıştırır."""
    print(f"\n{'='*60}")
    print(f"🚀 {module_name}")
    print(f"{'='*60}")
    
    module_path = f"{module_name}"
    os.makedirs(f"{module_path}/data", exist_ok=True)
    os.makedirs(f"{module_path}/models", exist_ok=True)
    os.makedirs(f"{module_path}/results", exist_ok=True)
    
    original_dir = os.getcwd()
    os.chdir(module_path)
    
    exit_code = os.system(f"python3 {script_name}")
    
    os.chdir(original_dir)
    
    return exit_code == 0


def run_all():
    """Tüm modülleri sırayla çalıştırır."""
    print("=" * 60)
    print("  OTEL EMAIL KAMPANYA OPTİMİZASYON SİSTEMİ")
    print("  Ana Pipeline")
    print("=" * 60)
    
    results = {}
    
    # Module 1: Email Engagement
    results["module1"] = {
        "data": run_module("module1_engagement", "data.py"),
        "train": run_module("module1_engagement", "train.py"),
        "evaluate": run_module("module1_engagement", "evaluate.py")
    }
    
    # Module 2: Seasonal Demand
    results["module2"] = {
        "data": run_module("module2_seasonal", "data.py"),
        "analysis": run_module("module2_seasonal", "analysis.py"),
        "train": run_module("module2_seasonal", "train.py")
    }
    
    # Module 3: Hotel Need
    results["module3"] = {
        "data": run_module("module3_hotel_need", "data.py"),
        "train": run_module("module3_hotel_need", "train.py")
    }
    
    # Module 4: Timing
    results["module4"] = {
        "data": run_module("module4_timing", "data.py"),
        "analysis": run_module("module4_timing", "analysis.py")
    }
    
    # Summary
    print("\n" + "=" * 60)
    print("  SONUÇ ÖZETİ")
    print("=" * 60)
    
    for module, scripts in results.items():
        status = "✅" if all(scripts.values()) else "❌"
        print(f"{status} {module}")
        for script, success in scripts.items():
            indicator = "✓" if success else "✗"
            print(f"   {indicator} {script}")
    
    return results


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--all":
        run_all()
    else:
        print("Kullanım: python3 main.py --all")
        print("Tüm modülleri sırayla çalıştırır.")
