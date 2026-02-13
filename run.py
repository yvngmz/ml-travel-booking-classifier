#!/usr/bin/env python3
"""Script de lancement de l'application"""

import os
import sys
import subprocess

def check_requirements():
    """Vérifie que les fichiers nécessaires sont présents"""
    required_files = [
        'app.py',
        'requirements.txt',
        'models/modele_reservation_complet.pkl'
    ]

    missing_files = [f for f in required_files if not os.path.exists(f)]

    if missing_files:
        print(f"Fichiers manquants : {', '.join(missing_files)}")
        print("Executez le notebook jusqu'à la section 16 pour générer le modèle.")
        return False

    print("Tous les fichiers nécessaires sont présents.")
    return True

def install_dependencies():
    """Installe les dépendances si nécessaire"""
    try:
        import streamlit
        import pandas
        import joblib
        import plotly
        print("Toutes les dépendances sont installées.")
        return True
    except ImportError as e:
        print(f"Dépendance manquante : {e}")
        print("Installation des dépendances...")

        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
            print("Dépendances installées avec succès.")
            return True
        except subprocess.CalledProcessError:
            print("Erreur lors de l'installation des dépendances.")
            return False

def launch_app():
    """Lance l'application Streamlit"""
    print("Lancement de l'application...")
    print("L'application va s'ouvrir à : http://localhost:8501")
    print("Pour arrêter : Ctrl+C")
    print("-" * 60)

    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])
    except KeyboardInterrupt:
        print("\nApplication arrêtée.")
    except Exception as e:
        print(f"Erreur lors du lancement : {e}")

def main():
    print("Prédicteur de Réservations Clients")
    print("=" * 50)

    if not check_requirements():
        sys.exit(1)

    if not install_dependencies():
        sys.exit(1)

    launch_app()

if __name__ == "__main__":
    main() 