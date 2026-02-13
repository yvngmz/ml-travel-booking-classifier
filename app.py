import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime
import io

# Configuration de la page
st.set_page_config(
    page_title="Prédicteur de Réservations",
    page_icon="✈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Titre principal
st.title("Prédicteur de Réservations Clients")
st.markdown("---")

# Sidebar pour les contrôles
st.sidebar.header("Upload & Configuration")

def load_model():
    """Charge le modèle ML sauvegardé"""
    model_path = 'models/modele_reservation_complet.pkl'

    from pathlib import Path
    if not Path(model_path).exists():
        st.error(f"""
        ### Modèle introuvable

        Le fichier modèle est manquant : `{model_path}`

        **Solutions :**
        1. Recréez-le avec le notebook : `notebooks/reservation_clients_pipeline.ipynb`
        2. Vérifiez que le fichier est dans le dossier `models/`
        """)
        st.stop()

    try:
        pipeline = joblib.load(model_path)
        st.success("Modèle chargé avec succès")
        return pipeline
    except Exception as e:
        st.error(f"""
        ### Erreur lors du chargement du modèle

        **Erreur :** `{str(e)}`

        **Solutions possibles :**
        - Vérifiez que le fichier n'est pas corrompu
        - Installez les dépendances : `pip install -r requirements.txt`
        - Recréez le modèle avec le notebook fourni
        """)
        st.stop()

def validate_csv_format(df, required_columns):
    """Valide le format du CSV uploadé"""
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        st.error(f"Colonnes manquantes dans le CSV : {missing_columns}")
        return False
    return True

def validate_uploaded_file(uploaded_file, max_size_mb=10):
    """Valide les fichiers uploadés"""
    size_mb = uploaded_file.size / (1024 * 1024)
    if size_mb > max_size_mb:
        st.error(f"""
        ### Fichier trop volumineux

        **Taille :** {size_mb:.2f} MB
        **Limite :** {max_size_mb} MB

        Veuillez réduire la taille de votre fichier.
        """)
        return False

    if not uploaded_file.name.lower().endswith('.csv'):
        st.error(f"""
        ### Format de fichier non supporté

        **Fichier :** `{uploaded_file.name}`

        Seuls les fichiers **.csv** sont acceptés.
        """)
        return False

    return True

def preprocess_and_predict(df, pipeline):
    """Applique le preprocessing et fait les prédictions"""
    try:
        X_prediction = df[pipeline['feature_columns']]
        X_processed = pipeline['preprocessor'].transform(X_prediction)
        probabilites = pipeline['model'].predict_proba(X_processed)[:, 1]
        predictions_binaires = pipeline['model'].predict(X_processed)

        return probabilites, predictions_binaires
    except Exception as e:
        st.error(f"Erreur lors des prédictions : {str(e)}")
        return None, None

def create_predictions_table(df, probabilites, predictions_binaires):
    """Crée la table de prédictions finale"""
    predictions_table = pd.DataFrame({
        'id': df.get('id', range(len(df))),
        'nom': df.get('nom', f"Client_{range(len(df))}"),
        'email': df.get('email', ''),
        'age': df.get('age', ''),
        'destination_preferee': df.get('destination_preferee', ''),
        'nb_voyages': df.get('nb_voyages', ''),
        'probabilite_reservation_6_mois': probabilites.round(4),
        'prediction_reservation_6_mois': predictions_binaires,
        'interpretation': pd.Series(predictions_binaires).astype(str).replace({
            '1': 'Susceptible de réserver', 
            '0': 'Peu susceptible de réserver'
        }),
        'niveau_risque': pd.cut(probabilites, 
                               bins=[0, 0.3, 0.7, 1.0], 
                               labels=['Faible', 'Moyen', 'Élevé'])
    })
    
    return predictions_table.sort_values('probabilite_reservation_6_mois', ascending=False)

# Charger le modèle
pipeline = load_model()

if pipeline:
    uploaded_file = st.sidebar.file_uploader(
        "Choisir un fichier CSV",
        type=['csv'],
        help="Uploadez votre fichier CSV contenant les données clients"
    )

    if uploaded_file is not None:
        if not validate_uploaded_file(uploaded_file, max_size_mb=10):
            st.stop()

        try:
            df = pd.read_csv(uploaded_file, nrows=10000)
            st.sidebar.success(f"Fichier chargé : {len(df)} lignes")

            required_columns = pipeline['feature_columns']

            if validate_csv_format(df, required_columns):
                if st.sidebar.button("Lancer les prédictions", type="primary"):

                    with st.spinner("Traitement en cours..."):
                        probabilites, predictions_binaires = preprocess_and_predict(df, pipeline)

                        if probabilites is not None:
                            predictions_table = create_predictions_table(df, probabilites, predictions_binaires)

                            st.session_state['predictions'] = predictions_table
                            st.session_state['probabilities'] = probabilites
                            st.session_state['binary_predictions'] = predictions_binaires

                            st.success("Prédictions générées avec succès !")
            else:
                st.sidebar.error("Format du CSV incorrect")

        except Exception as e:
            st.sidebar.error(f"Erreur de lecture : {str(e)}")

# Affichage des résultats
if 'predictions' in st.session_state:
    predictions_table = st.session_state['predictions']
    probabilites = st.session_state['probabilities']
    predictions_binaires = st.session_state['binary_predictions']

    st.header("Résumé des Prédictions")

    col1, col2, col3, col4 = st.columns(4)

    total_clients = len(predictions_table)
    clients_susceptibles = len(predictions_table[predictions_table['prediction_reservation_6_mois'] == 1])
    pourcentage_susceptibles = (clients_susceptibles / total_clients) * 100
    prob_moyenne = probabilites.mean()

    with col1:
        st.metric("Total Clients", total_clients)

    with col2:
        st.metric("Susceptibles de réserver", clients_susceptibles, f"{pourcentage_susceptibles:.1f}%")

    with col3:
        st.metric("Peu susceptibles", total_clients - clients_susceptibles, f"{100-pourcentage_susceptibles:.1f}%")

    with col4:
        st.metric("Probabilité moyenne", f"{prob_moyenne:.3f}")

    st.markdown("---")

    st.header("Dashboard Visuel")

    col1, col2 = st.columns(2)
    
    with col1:
        fig_pie = px.pie(
            values=predictions_table['interpretation'].value_counts().values,
            names=predictions_table['interpretation'].value_counts().index,
            title="Répartition des Prédictions",
            color_discrete_sequence=['#ff7f7f', '#7fbf7f']
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        fig_hist = px.histogram(
            x=probabilites,
            nbins=30,
            title="Distribution des Probabilités",
            labels={'x': 'Probabilité de réservation', 'y': 'Nombre de clients'},
            color_discrete_sequence=['#7f7fff']
        )
        fig_hist.update_layout(showlegend=False)
        st.plotly_chart(fig_hist, use_container_width=True)

    col1, col2 = st.columns(2)
    
    with col1:
        top_clients = predictions_table.head(10)
        fig_bar = px.bar(
            x=top_clients['probabilite_reservation_6_mois'],
            y=top_clients['nom'],
            orientation='h',
            title="Top 10 - Clients les plus susceptibles",
            labels={'x': 'Probabilité', 'y': 'Client'},
            color=top_clients['probabilite_reservation_6_mois'],
            color_continuous_scale='Viridis'
        )
        fig_bar.update_layout(height=400)
        st.plotly_chart(fig_bar, use_container_width=True)

    with col2:
        niveau_counts = predictions_table['niveau_risque'].value_counts()
        fig_risk = px.bar(
            x=niveau_counts.index,
            y=niveau_counts.values,
            title="Répartition par Niveau de Risque",
            labels={'x': 'Niveau de Risque', 'y': 'Nombre de clients'},
            color=niveau_counts.values,
            color_continuous_scale='RdYlGn_r'
        )
        st.plotly_chart(fig_risk, use_container_width=True)

    st.markdown("---")

    st.header("Table de Prédictions Détaillée")

    col1, col2, col3 = st.columns(3)
    
    with col1:
        filtre_interpretation = st.selectbox(
            "Filtrer par prédiction:",
            ['Tous'] + list(predictions_table['interpretation'].unique())
        )

    with col2:
        filtre_risque = st.selectbox(
            "Filtrer par niveau de risque:",
            ['Tous'] + list(predictions_table['niveau_risque'].unique())
        )

    with col3:
        nb_lignes = st.slider("Nombre de lignes à afficher:", 10, len(predictions_table), 50)

    df_filtered = predictions_table.copy()

    if filtre_interpretation != 'Tous':
        df_filtered = df_filtered[df_filtered['interpretation'] == filtre_interpretation]

    if filtre_risque != 'Tous':
        df_filtered = df_filtered[df_filtered['niveau_risque'] == filtre_risque]

    st.dataframe(
        df_filtered.head(nb_lignes),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    st.header("Téléchargement des Résultats")

    col1, col2 = st.columns(2)

    with col1:
        csv_complete = predictions_table.to_csv(index=False)
        st.download_button(
            label="Télécharger table complète (CSV)",
            data=csv_complete,
            file_name=f"predictions_clients_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    
    with col2:
        clients_susceptibles_df = predictions_table[predictions_table['prediction_reservation_6_mois'] == 1]
        csv_susceptibles = clients_susceptibles_df.to_csv(index=False)
        st.download_button(
            label="Télécharger clients susceptibles (CSV)",
            data=csv_susceptibles,
            file_name=f"clients_susceptibles_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )

else:
    st.header("Instructions d'utilisation")

    st.markdown("""
    ### Comment utiliser cette application :

    1. Uploadez votre fichier CSV dans la barre latérale
    2. Vérifiez que le format est correct (colonnes requises affichées ci-dessous)
    3. Lancez les prédictions en cliquant sur le bouton
    4. Consultez le dashboard et les résultats
    5. Téléchargez les résultats au format CSV

    ### Colonnes requises dans votre CSV :
    """)

    if pipeline:
        required_cols = pipeline['feature_columns']
        for i, col in enumerate(required_cols, 1):
            st.write(f"{i}. `{col}`")

    st.markdown("""
    ### Exemple de données attendues :
    - **genre** : 'Homme' ou 'Femme'
    - **destination_preferee** : 'Paris', 'Rome', 'New York', etc.
    - **age** : âge numérique (18-100)
    - **revenu_estime** : revenu estimé
    - **nb_voyages** : nombre de voyages effectués
    - **etc.**
    """)

 