#!/usr/bin/env python3
"""
Setup and Run Script for Enhanced Political Stance Evolution Analysis
Installs dependencies and runs the complete analysis pipeline
"""

import subprocess
import sys
import os
from pathlib import Path

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    
    try:
        # Install basic requirements
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements_enhanced.txt"])
        print("✓ Basic requirements installed")
        
        # Install NLTK data
        import nltk
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('averaged_perceptron_tagger', quiet=True)
        print("✓ NLTK data downloaded")
        
        # Try to install spaCy German model (optional)
        try:
            subprocess.check_call([sys.executable, "-m", "spacy", "download", "de_core_news_sm"])
            print("✓ SpaCy German model installed")
        except:
            print("⚠ SpaCy German model not installed (optional)")
        
        return True
        
    except Exception as e:
        print(f"Error installing requirements: {e}")
        return False

def check_data_files():
    """Check if data files exist"""
    data_dir = Path("files")
    if not data_dir.exists():
        print("Error: 'files' directory not found")
        return False
    
    # Check for some key files
    key_files = [
        "US_DemocraticParty_2020.csv",
        "US_RepublicanParty_2020.csv", 
        "DE_CDUParty_2021.csv",
        "DE_SDPParty_2021.csv"
    ]
    
    missing_files = []
    for file in key_files:
        if not (data_dir / file).exists():
            missing_files.append(file)
    
    if missing_files:
        print(f"Warning: Missing files: {missing_files}")
        return False
    
    print("✓ Data files found")
    return True

def run_analysis():
    """Run the enhanced political analysis"""
    print("\n" + "="*60)
    print("RUNNING ENHANCED POLITICAL STANCE EVOLUTION ANALYSIS")
    print("="*60)
    
    try:
        # Import and run the analysis
        from run_enhanced_analysis import main
        main()
        return True
        
    except Exception as e:
        print(f"Error running analysis: {e}")
        return False

def main():
    """Main setup and run function"""
    print("ENHANCED POLITICAL STANCE EVOLUTION ANALYSIS SETUP")
    print("="*60)
    print("This will:")
    print("1. Install required packages (including RoBERTa)")
    print("2. Download NLTK data")
    print("3. Check data files")
    print("4. Run comprehensive political stance evolution analysis")
    print("="*60)
    
    # Step 1: Install requirements
    if not install_requirements():
        print("Failed to install requirements. Exiting.")
        return
    
    # Step 2: Check data files
    if not check_data_files():
        print("Data files not found. Please ensure CSV files are in the 'files' directory.")
        return
    
    # Step 3: Run analysis
    if not run_analysis():
        print("Analysis failed. Check error messages above.")
        return
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETED SUCCESSFULLY!")
    print("Check the 'results' directory for:")
    print("- Evolution reports (JSON)")
    print("- Visualizations (PNG)")
    print("- Comparative analysis")
    print("="*60)

if __name__ == "__main__":
    main() 