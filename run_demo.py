#!/usr/bin/env python3
"""Script to run the inventory optimization system demo."""

import subprocess
import sys
import os
from pathlib import Path

def main():
    """Main function to run the demo."""
    
    print("=" * 60)
    print("INVENTORY OPTIMIZATION SYSTEM - DEMO LAUNCHER")
    print("=" * 60)
    print()
    
    # Check if we're in the right directory
    if not Path("src/demo/app.py").exists():
        print("Error: Please run this script from the project root directory")
        print("Expected to find: src/demo/app.py")
        sys.exit(1)
    
    print("Available options:")
    print("1. Run basic EOQ example")
    print("2. Run full system demonstration")
    print("3. Launch interactive Streamlit demo")
    print("4. Run tests")
    print("5. Exit")
    print()
    
    while True:
        try:
            choice = input("Enter your choice (1-5): ").strip()
            
            if choice == "1":
                print("\nRunning basic EOQ example...")
                subprocess.run([sys.executable, "0809.py"])
                break
                
            elif choice == "2":
                print("\nRunning full system demonstration...")
                subprocess.run([sys.executable, "main.py"])
                break
                
            elif choice == "3":
                print("\nLaunching interactive Streamlit demo...")
                print("The demo will open in your web browser.")
                print("Press Ctrl+C to stop the demo.")
                subprocess.run([sys.executable, "-m", "streamlit", "run", "src/demo/app.py"])
                break
                
            elif choice == "4":
                print("\nRunning tests...")
                subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v"])
                break
                
            elif choice == "5":
                print("Goodbye!")
                break
                
            else:
                print("Invalid choice. Please enter 1-5.")
                
        except KeyboardInterrupt:
            print("\n\nOperation cancelled by user.")
            break
        except Exception as e:
            print(f"Error: {e}")
            break
    
    print("\n" + "=" * 60)
    print("Thank you for using the Inventory Optimization System!")
    print("=" * 60)

if __name__ == "__main__":
    main()
