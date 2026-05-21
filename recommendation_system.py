""" 
Objectif :
    Construire un système de recommandation pour la page d'accueil à partir de l'historique utilisateur,
    afin de prédire et classer les produits les plus pertinents pour un client donné.

Entrées : .
    data
    |__user data
    |____user_profile:  métadonnée des utilisateurs (id, age, pays ...)
    |____user_history : données historiques du client (produits consultés, temps passé, clics, achats)
    |____user_search_history : historique des requêtes du client
    |__product data
    |____product_catalog : liste des produits actifs avec leurs features (catégorie, prix, description, etc.)
    |____product_embeddings : représentations vectorielles pré-calculées des produits

Sortie :
    - ranked_products : liste ordonnée des produits à recommander au client selon leur score de pertinence


Approche utilisée pour résoudre la problèmatique: 
- Construire un modèle Two-Tower où l’utilisateur et le produit sont encodés séparément dans le même espace latent.
- Extraire et agréger les signaux utilisateur (profil, historique de navigation, requêtes, comportements).
- Encoder les produits via leur ID, catégorie, prix et description textuelle pour générer un embedding robuste.
- Générer un dataset d’entraînement via interactions positives et échantillonnage négatif contrôlé.
- Optimiser les embeddings en entraînant le modèle avec un produit scalaire user–item (sigmoïdé en probabilité).
- Utiliser les embeddings finaux pour calculer un score de pertinence et produire un ranking personnalisé.

Comment utiliser ce code: 
- Préparer un fichier de configuration (config.yaml) contenant les chemins vers les datasets, le tokenizer, les hyperparamètres et le répertoire de sauvegarde du modèle.
- Lancer l'entraînement via la commande: python main.py --mode train --config config.yaml
    -- le script charge les données, construit le dataset, entraîne le modèle Two-Tower, génère les embeddings produits et sauvegarde le package complet.
- Pour effectuer des recommandations, charger le modèle sauvegardé avec : python main.py --mode infer --config config.yaml --model_path <chemin_du_modele.h5> --user_id <id>
    -- le script reconstruit l’embedding utilisateur, calcule les similarités avec tous les produits puis retourne les Top-K recommandations.
- Les logs d'entraînement sont automatiquement enregistrés dans training.log et les artefacts du modèle dans le dossier indiqué dans la configuration
- Le pipeline assure ainsi un workflow complet : preprocessing -> training -> packaging -> inference.

"""




# BLOC 1 — Imports, Logging, Config Loader, Utility (versioning & save package)
from tensorflow.keras.preprocessing.sequence import pad_sequences
import tensorflow as tf
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Embedding, Dense, Concatenate, 
    GlobalAveragePooling1D, Flatten, Dot, Activation
)
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.sequence import pad_sequences

import numpy as np
import pandas as pd
import random
import os
import json
import yaml
import logging
from datetime import datetime
import argparse

## Logging: pour enregister les logs
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("training.log", mode="a")
    ]
)
logger = logging.getLogger(__name__)

## Config Loader: pour lire le fichier yaml contenant les nécessaires arguments
def load_config(config_path):
    if config_path.endswith(".yaml") or config_path.endswith(".yml"):
        with open(config_path, "r") as f:
            return yaml.safe_load(f)


## Versionning: pour garantir le tracking des modèles enregistrés
def generate_model_filename(num_users, num_products, neg_ratio, epochs):
    date = datetime.now().strftime("%Y%m%d_%H%M")
    return f"two_tower_{date}_U{num_users}_P{num_products}_neg{neg_ratio}_e{epochs}.h5"

## Model saving: pour enregistrer le modèle entrainé dans une format adéquate
def save_model_package(model,
                       product_embeddings,
                       tokenizer,
                       params,
                       output_dir="saved_models"):

    os.makedirs(output_dir, exist_ok=True)

    model_name = generate_model_filename(
        num_users=params["num_users"],
        num_products=params["num_products"],
        neg_ratio=params["neg_ratio"],
        epochs=params["epochs"]
    )
    basepath = os.path.join(output_dir, model_name)

    # 1— Save model
    model.save(basepath)

    # 2— Save embeddings
    np.save(basepath + "_product_embeddings.npy", product_embeddings)

    # 3— Save tokenizer
    with open(basepath + "_tokenizer.json", "w") as f:
        json.dump(tokenizer.to_json(), f)

    # 4— Save hyperparameters
    with open(basepath + "_params.json", "w") as f:
        json.dump(params, f, indent=4)

    logger.info(f"Modèle packagé et sauvegardé : {basepath}")

    return basepath

# BLOC 2 - Preprocessing

## 1. PREPROCESSING DES DONNÉES STATIQUES UTILISATEUR
def preprocess_user_data(user_id, user_profile_df):
    """
    Retourne des features utilisateur statiques (metadonnées profil).
    """
    logger.debug(f"[Preprocess user data] user_id={user_id}")

    user_row = user_profile_df[user_profile_df["user_id"] == user_id]

    if user_row.empty:
        return None

    user_row = user_row.iloc[0]

    # Normalisation
    age_norm = (user_row["age"] - user_profile_df["age"].mean()) / (user_profile_df["age"].std() or 1)

    # Encodage simple (sera remplacé par un embedding dans le modèle)
    country = hash(user_row["country"]) % 1000
    device = hash(user_row["device"]) % 50

    return {
        "user_id": user_id,
        "age_norm": age_norm,
        "country_encoded": country,
        "device_encoded": device,
    }


# 2. PREPROCESSING : HISTORIQUE PRODUITS CONSULTÉS

def preprocess_user_history(user_id, user_history):
    """
    Préprocess l’historique produit :
        - comportement par catégorie
        - séquence des derniers produits vus
        - dernières catégories consultées
    """
    logger.debug(f"[Preprocess] user_id={user_id}")
    df = user_history[user_history["user_id"] == user_id]

    if df.empty:
        return {}, [], []

    # 1) AGRÉGATION PAR CATÉGORIE
    behavior_by_category = {}

    for category, g in df.groupby("category"):
        behavior_by_category[category] = {
            "views": len(g),
            "clicks": int(g["clicked"].sum()),
            "purchases": int(g["purchased"].sum()),
            "avg_time_spent": g["time_spent"].mean(),
            "last_interaction": g["timestamp"].max()
        }

    # 2) SÉQUENCE DES PRODUITS
    recent_products = (
        df.sort_values("timestamp", ascending=False)
        .head(20)["product_id"]
        .tolist()
    )

    # 3) HISTORIQUE CATÉGORIES
    recent_categories = (
        df.sort_values("timestamp", ascending=False)
        .head(10)["category"]
        .tolist()
    )

    return behavior_by_category, recent_products, recent_categories


# 3. PREPROCESSING : HISTORIQUE DES RECHERCHES
def preprocess_user_search_history(user_id, user_search_history, tokenizer, max_len=20):
    """
    Nettoie et tokenise l’historique des recherches utilisateur.
    """
    logger.debug(f"[Preprocess search history] user_id={user_id}")

    df = user_search_history[user_search_history["user_id"] == user_id]

    if df.empty:
        return [], {}

    df = df.sort_values("timestamp", ascending=False)

    # Tokenisation
    cleaned_queries = df["search_text"].str.lower().tolist()
    seqs = tokenizer.texts_to_sequences(cleaned_queries)
    seqs = pad_sequences(seqs, maxlen=max_len, padding="post")

    # Distribution des catégories recherchées
    searched_categories = df["category"].value_counts(normalize=True).to_dict()

    return seqs, searched_categories


# 4. PREPROCESSING : CATALOGUE PRODUIT
def preprocess_products(products, tokenizer, max_len=50):
    """
    Normalise les features produits et tokenise les descriptions.
    """
    logger.debug("[Preprocess products]")


    df = products.copy()

    if df.empty:
        return {}

    # Normalisation prix
    df["price_norm"] = (df["price"] - df["price"].min()) / (df["price"].max() - df["price"].min() or 1)

    # Encodage catégorie
    df["category_encoded"] = df["category"].apply(lambda x: hash(x) % 1000)

    # Nettoyage + tokenisation description
    df["clean_desc"] = df["description"].str.lower()
    desc_seqs = tokenizer.texts_to_sequences(df["clean_desc"].tolist())
    desc_seqs = pad_sequences(desc_seqs, maxlen=max_len, padding="post")

    # Conversion en dict
    return {
        row["product_id"]: {
            "price_norm": row["price_norm"],
            "category_encoded": row["category_encoded"],
            "desc_seq": desc_seqs[i],
        }
        for i, row in df.iterrows()
    }


# 5. FEATURES AGRÉGÉES UTILISATEUR
def create_user_features(user_id, user_history, user_search_history):
    """
    Regroupe les features comportementales d’un utilisateur :
        - Top 3 catégories préférées
        - Engagement global
        - Dernières activités
        - Infos sur les recherches faite par l'utilisateur ( pour extraire une idée sur ses intentions)
    """
    logger.debug(f"[Creating user features] user_id={user_id}")


    hist = user_history[user_history["user_id"] == user_id]
    searches = user_search_history[user_search_history["user_id"] == user_id]

    # Catégories préférées
    category_dist = hist["category"].value_counts(normalize=True).to_dict() if not hist.empty else {}

    if category_dist:
        sorted_cat = sorted(category_dist.items(), key=lambda x: x[1], reverse=True)
        top_3_categories = [cat for cat, _ in sorted_cat[:3]]
    else:
        top_3_categories = []

    # Engagement
    purchase_rate = hist["purchased"].mean() if not hist.empty else 0
    click_rate = hist["clicked"].mean() if not hist.empty else 0
    avg_time_spent = hist["time_spent"].mean() if not hist.empty else 0
    total_views = len(hist)

    # Dernière activités
    last_interaction_ts = hist["timestamp"].max() if not hist.empty else None

    # Infos sur les recherches faite par l'utilisateur
    searched_categories = searches["category"].value_counts(normalize=True).to_dict()
    last_searched_category = (
        searches.sort_values("timestamp", ascending=False)["category"].iloc[0]
        if not searches.empty else None
    )
    search_frequency = len(searches)

    return {
        "user_id": user_id,
        "top_3_categories": top_3_categories,
        "category_distribution": category_dist,
        "purchase_rate": purchase_rate,
        "click_rate": click_rate,
        "avg_time_spent": avg_time_spent,
        "total_views": total_views,
        "last_interaction_ts": last_interaction_ts,
        "searched_categories": searched_categories,
        "last_searched_category": last_searched_category,
        "search_frequency": search_frequency,
    }


# BLOC 3 - Création de l'architecture du modèle
"""
Le modèle repose sur une architecture Two-Tower, où l’on encode séparément l’utilisateur et le produit dans un même espace latent.
La User Tower transforme le profil, l’historique de navigation et les recherches du client en un embedding utilisateur.
La Item Tower encode les caractéristiques des produits (ID, catégorie, prix, description) en un embedding produit.
La pertinence entre un utilisateur et un produit est ensuite estimée via un produit scalaire entre les deux embeddings, puis transformée en probabilité d’intérêt pour produire un ranking personnalisé des produits à afficher en page d’accueil.
"""
## 1. Création de user tower
def user_tower(
    num_users,
    user_id_emb_dim=32,
    country_vocab_size=1000,
    device_vocab_size=50,
    country_emb_dim=8,
    device_emb_dim=8,
    text_vocab_size=20000,
    text_emb_dim=64,
    max_recent_products=20,
    max_query_len=20,
    user_num_features_dim=5,
    product_id_emb_layer=None,   # Shared product embedding layer
    text_emb_layer=None          # Shared text embedding layer
    ):
    """
    Construit la User Tower
    Retourne :
        - user_inputs (dict d'inputs)
        - user_embedding (Output tensor)
    """
    
    logger.info("Construction du User Tower")


    # Définition des inputs
    user_id_input = Input(shape=(), dtype="int32", name="user_id")
    age_input = Input(shape=(1,), dtype="float32", name="age_norm")
    country_input = Input(shape=(), dtype="int32", name="country_encoded")
    device_input = Input(shape=(), dtype="int32", name="device_encoded")
    user_features_input = Input(shape=(user_num_features_dim,),
                                dtype="float32",
                                name="user_features_vec")
    recent_products_input = Input(shape=(max_recent_products,),
                                  dtype="int32",
                                  name="recent_products")
    user_query_seq_input = Input(shape=(max_query_len,),
                                 dtype="int32",
                                 name="user_query_seq")

    # 2. Embeddings
    user_id_emb = Embedding(num_users, user_id_emb_dim)(user_id_input)
    user_id_emb = Flatten()(user_id_emb)

    country_emb = Embedding(country_vocab_size, country_emb_dim)(country_input)
    country_emb = Flatten()(country_emb)

    device_emb = Embedding(device_vocab_size, device_emb_dim)(device_input)
    device_emb = Flatten()(device_emb)

    # produits récents : via product embedding partagé
    recent_prod_emb = product_id_emb_layer(recent_products_input)
    recent_prod_pooled = GlobalAveragePooling1D()(recent_prod_emb)

    # requêtes utilisateur (texte) : via embedding texte partagé
    query_emb = text_emb_layer(user_query_seq_input)
    query_pooled = GlobalAveragePooling1D()(query_emb)

    # Concaténation
    user_concat = Concatenate()([
        user_id_emb,
        age_input,
        country_emb,
        device_emb,
        user_features_input,
        recent_prod_pooled,
        query_pooled
    ])


    # Denses → user embedding final
    x_user = Dense(128, activation="relu")(user_concat)
    x_user = Dense(64, activation="relu")(x_user)
    user_embedding = Dense(32, name="user_embedding")(x_user)


    # Resultats

    user_inputs = {
        "user_id": user_id_input,
        "age_norm": age_input,
        "country_encoded": country_input,
        "device_encoded": device_input,
        "user_features_vec": user_features_input,
        "recent_products": recent_products_input,
        "user_query_seq": user_query_seq_input,
    }

    return user_inputs, user_embedding

# 2. Création de product tower
def product_tower(num_products, product_id_emb_layer, text_emb_layer, max_desc_len=50, product_num_features_dim=1):
    """
    Construit la Product Tower
    Retourne :
        - item_inputs (dict d'inputs)
        - item_embedding (Output tensor)
    """
    logger.info("Construction du Product Tower")

    product_id_input = Input(shape=(), dtype="int32", name="product_id")
    product_price_input = Input(shape=(product_num_features_dim,), name="price_norm_vec")
    product_category_input = Input(shape=(), dtype="int32", name="category_encoded")
    product_desc_seq_input = Input(shape=(max_desc_len,), dtype="int32", name="product_desc_seq")

    # Embeddings
    prod_id_emb = product_id_emb_layer(product_id_input)
    prod_id_emb = Flatten()(prod_id_emb)

    category_emb = Embedding(1000, 16)(product_category_input)
    category_emb = Flatten()(category_emb)

    desc_emb = text_emb_layer(product_desc_seq_input)
    desc_pooled = GlobalAveragePooling1D()(desc_emb)

    # Concaténation
    item_concat = Concatenate()([
        prod_id_emb,
        category_emb,
        product_price_input,
        desc_pooled
    ])

    # Dense → item embedding
    x_item = Dense(128, activation="relu")(item_concat)
    x_item = Dense(64, activation="relu")(x_item)
    item_embedding = Dense(32, name="item_embedding")(x_item)

    # Inputs
    item_inputs = {
        "product_id": product_id_input,
        "price_norm_vec": product_price_input,
        "category_encoded": product_category_input,
        "product_desc_seq": product_desc_seq_input,
    }

    return item_inputs, item_embedding


# 3. Modèle final: two tower model (user and product towers)
def two_tower_model(num_users, num_products, text_vocab_size):
    """
    Assemble les deux tours + dot product.
    """
    logger.info("Construction du Two-Tower Model")

    # Layers partagés
    product_id_emb_layer = Embedding(num_products, 32, name="shared_product_id_emb")
    text_emb_layer = Embedding(text_vocab_size, 64, name="shared_text_emb")

    # Construire User Tower
    user_inputs, user_embedding = user_tower(
        num_users=num_users,
        product_id_emb_layer=product_id_emb_layer,
        text_emb_layer=text_emb_layer
    )

    # Construire Item Tower
    item_inputs, item_embedding = item_tower(
        num_products=num_products,
        product_id_emb_layer=product_id_emb_layer,
        text_emb_layer=text_emb_layer
    )

    # Dot product final
    dot = Dot(axes=-1)([user_embedding, item_embedding])
    output = Activation("sigmoid")(dot)

    # Modèle complet
    model = Model(inputs=[*user_inputs.values(), *item_inputs.values()],
                  outputs=output)

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["AUC"]
    )

    return model

# BLOC4 - Pipeline du training
## Création du training data en ajoutant des labels positive (les produits consultés par l'utilisateur) + negative (les produits non vus par l'utilisateur) sampling
def build_training_dataset(user_history, product_catalog, neg_ratio=4):
    """
    Construit un dataset (user_id, product_id, label)
    à partir de l'historique utilisateur.

    Positifs = interactions user-product existantes
    Négatifs = produits non visités, échantillonnés
    """

    # 1) Positifs = produits cliqués / consultés / achetés
    positives = user_history[["user_id", "product_id"]].copy()
    positives["label"] = 1

    # Liste des produits existants
    all_products = set(product_catalog["product_id"].tolist())

    negative_rows = []

    # 2) Pour chaque user, échantillonner des produits négatifs
    for user_id, group in user_history.groupby("user_id"):
        seen_products = set(group["product_id"].tolist())
        not_seen = list(all_products - seen_products)

        # On prend neg_ratio × nombre de positifs pour ce user
        n_pos = len(group)
        n_neg = min(len(not_seen), n_pos * neg_ratio)

        sampled = random.sample(not_seen, n_neg)

        for pid in sampled:
            negative_rows.append({"user_id": user_id, "product_id": pid, "label": 0})

    negatives = pd.DataFrame(negative_rows)

    # Dataset final
    dataset = pd.concat([positives, negatives], ignore_index=True)
    dataset = dataset.sample(frac=1).reset_index(drop=True)  # shuffle

    return dataset

## préparation du batch
def prepare_batch(batch_df, 
                  user_history, 
                  user_search_history, 
                  user_profile_df, 
                  product_features, 
                  tokenizer):
    """
    Prépare le batch X, y pour un training du two tower model.
    Compatible avec TON modèle et TON preprocessing.
    """

    X = {
        "user_id": [],
        "age_norm": [],
        "country_encoded": [],
        "device_encoded": [],
        "user_features_vec": [],
        "recent_products": [],
        "user_query_seq": [],
        "product_id": [],
        "price_norm_vec": [],
        "category_encoded": [],
        "product_desc_seq": []
    }

    y = batch_df["label"].values

    for _, row in batch_df.iterrows():
        uid = row["user_id"]
        pid = row["product_id"]

        # USER PROCESSING
        static = preprocess_user_data(uid, user_profile_df)
        behavior, recent_products, _ = preprocess_user_history(uid, user_history)
        queries_seq, _ = preprocess_user_search_history(uid, user_search_history, tokenizer)
        agg = create_user_features(uid, user_history, user_search_history)

        # pad recent products à 20
        rp = recent_products[:20] + [0] * (20 - len(recent_products))

        # pad query seq
        uq = queries_seq[0] if len(queries_seq) > 0 else [0] * 20

        X["user_id"].append(uid)
        X["age_norm"].append([static["age_norm"]])
        X["country_encoded"].append(static["country_encoded"])
        X["device_encoded"].append(static["device_encoded"])
        X["user_features_vec"].append([
            agg["purchase_rate"],
            agg["click_rate"],
            agg["avg_time_spent"],
            agg["total_views"],
            agg["search_frequency"],
        ])
        X["recent_products"].append(rp)
        X["user_query_seq"].append(uq)

        # PRODUCT PROCESSING
        pf = product_features[pid]

        X["product_id"].append(pid)
        X["price_norm_vec"].append([pf["price_norm"]])
        X["category_encoded"].append(pf["category_encoded"])
        X["product_desc_seq"].append(pf["desc_seq"])

    # Convertir en tensors
    for key in X:
        X[key] = tf.constant(X[key])

    return X, y

## training final du modèle
def train_two_tower_model(config,
                          user_history,
                          user_search_history,
                          user_profile_df,
                          product_catalog,
                          tokenizer):
    """
    Entraîne le modèle Two-Tower selon les paramètres définis dans config.
    """

    # Lire paramètres
    train_cfg = config["training"]
    text_vocab_size = train_cfg["text_vocab_size"]
    neg_ratio = train_cfg["neg_ratio"]
    batch_size = train_cfg["batch_size"]
    epochs = train_cfg["epochs"]

    logger.info("Construction du dataset d'entraînement")
    train_df = build_training_dataset(user_history, product_catalog, neg_ratio)

    logger.info("Préprocessing du catalogue produit")
    product_features = preprocess_products(product_catalog, tokenizer)

    logger.info("Construction du Two-Tower Model")
    num_users = user_profile_df["user_id"].nunique()
    num_products = product_catalog["product_id"].nunique()

    model = two_tower_model(num_users, num_products, text_vocab_size)

    n = len(train_df)
    logger.info("Début training")

    for epoch in range(epochs):
        logger.info(f"===== Epoch {epoch+1}/{epochs} =====")
        train_df = train_df.sample(frac=1).reset_index(drop=True)

        for i in range(0, n, batch_size):
            batch = train_df.iloc[i : i+batch_size]
            X, y = prepare_batch(
                batch,
                user_history,
                user_search_history,
                user_profile_df,
                product_features,
                tokenizer
            )
            loss, auc = model.train_on_batch(X, y)
            logger.info(f"Batch {i//batch_size}: loss={loss:.4f} | AUC={auc:.4f}")

    logger.info("Training terminé.")

    # Générer embeddings produits
    product_embeddings = generate_product_embeddings(model, product_catalog, tokenizer)

    # Sauvegarder modèle et artefacts
    save_model_package(
        model=model,
        product_embeddings=product_embeddings,
        tokenizer=tokenizer,
        params={
            "num_users": num_users,
            "num_products": num_products,
            "neg_ratio": neg_ratio,
            "batch_size": batch_size,
            "epochs": epochs,
            "text_vocab_size": text_vocab_size
        },
        output_dir=config["model"]["save_dir"]
    )

    return model


#BLOC 5 - Pipeline d'inférence:
## extraire la User Tower entraînée à partir du modèle complet préentrainé
def extract_user_model(trained_model):
    """
    Extrait la User Tower entraînée à partir du modèle complet.
    Retourne un modèle Keras : user_inputs → user_embedding
    """
    user_inputs = {
        "user_id": trained_model.get_layer("user_id").input,
        "age_norm": trained_model.get_layer("age_norm").input,
        "country_encoded": trained_model.get_layer("country_encoded").input,
        "device_encoded": trained_model.get_layer("device_encoded").input,
        "user_features_vec": trained_model.get_layer("user_features_vec").input,
        "recent_products": trained_model.get_layer("recent_products").input,
        "user_query_seq": trained_model.get_layer("user_query_seq").input,
    }

    user_output = trained_model.get_layer("user_embedding").output

    return Model(inputs=user_inputs, outputs=user_output)

## extraire la Product Tower entraînée à partir du modèle complet préentrainé
def extract_product_model(trained_model):
    """
    Extrait la Product Tower entraînée depuis le modèle complet.
    Retourne un modèle Keras : product_inputs → item_embedding
    """

    item_inputs = {
        "product_id": trained_model.get_layer("product_id").input,
        "price_norm_vec": trained_model.get_layer("price_norm_vec").input,
        "category_encoded": trained_model.get_layer("category_encoded").input,
        "product_desc_seq": trained_model.get_layer("product_desc_seq").input,
    }

    item_output = trained_model.get_layer("item_embedding").output

    return Model(inputs=item_inputs, outputs=item_output)


## création des embeddings de tout les produits à partie du Product Tower (Ce process est à faire une seule fois vu que la liste des produits sont statiques sauf dans le cas d'ajout d'un nouveau produit)
def generate_product_embeddings(trained_model, product_catalog, tokenizer):
    """
    Génère un embedding pour chaque produit via la Product Tower.
    Retourne un dict : product_id → vecteur d'embedding
    """

    product_features = preprocess_products(product_catalog, tokenizer)
    product_model = extract_product_model(trained_model)

    product_embeddings = {}

    for pid, features in product_features.items():

        inputs = {
            "product_id": tf.constant([pid]),
            "price_norm_vec": tf.constant([[features["price_norm"]]]),
            "category_encoded": tf.constant([features["category_encoded"]]),
            "product_desc_seq": tf.constant([features["desc_seq"]]),
        }

        emb = product_model.predict(inputs, verbose=0)[0]
        product_embeddings[pid] = emb

    return product_embeddings

## calculer un embedding utilisateur pour l'inférence
def get_user_embedding(user_id,
                       trained_model,
                       user_profile_df,
                       user_history,
                       user_search_history,
                       tokenizer):
    """
    Retourne un embedding utilisateur (vecteur de dimension 32)
    """

    # Préprocessing utilisateur
    static = preprocess_user_data(user_id, user_profile_df)
    behavior, recent_products, _ = preprocess_user_history(user_id, user_history)
    queries_seq, _ = preprocess_user_search_history(user_id, user_search_history, tokenizer)
    agg = create_user_features(user_id, user_history, user_search_history)

    # padding
    rp = recent_products[:20] + [0] * (20 - len(recent_products))
    uq = queries_seq[0] if len(queries_seq) > 0 else [0] * 20

    # Inputs
    X = {
        "user_id": tf.constant([user_id]),
        "age_norm": tf.constant([[static["age_norm"]]]),
        "country_encoded": tf.constant([static["country_encoded"]]),
        "device_encoded": tf.constant([static["device_encoded"]]),
        "user_features_vec": tf.constant([[
            agg["purchase_rate"],
            agg["click_rate"],
            agg["avg_time_spent"],
            agg["total_views"],
            agg["search_frequency"],
        ]]),
        "recent_products": tf.constant([rp]),
        "user_query_seq": tf.constant([uq]),
    }

    user_model = extract_user_model(trained_model)
    return user_model.predict(X, verbose=0)[0]

## inférence finale - Recommendation des k produits
def recommend_top_k(user_id,
                    trained_model,
                    product_embeddings,
                    K=10,
                    user_profile_df=None,
                    user_history=None,
                    user_search_history=None,
                    tokenizer=None):
    """
    Retourne les top-K produits recommandés pour un user donné.
    """
    logger.info(f"Recommandation top-{K} pour user {user_id}")
    # 1) embedding utilisateur
    u_emb = get_user_embedding(
        user_id,
        trained_model,
        user_profile_df,
        user_history,
        user_search_history,
        tokenizer
    )

    # 2) calcul des scores (dot product user × produit)
    scores = {
        pid: float(np.dot(u_emb, emb))
        for pid, emb in product_embeddings.items()
    }

    # 3) top-K
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_k = [pid for pid, score in ranked[:K]]

    return top_k


# BLOC 6 - MAIN FUNCTION

def main():
    """
    Main controller : lance le mode training OU inference
    en fonction du paramètre --mode passé dans la ligne de commande.
    """

    parser = argparse.ArgumentParser(description="Two-Tower Recommendation System")
    parser.add_argument("--mode", type=str, required=True,
                        choices=["train", "infer"],
                        help="Mode d'exécution : train ou infer")

    parser.add_argument("--config", type=str, required=True,
                        help="Chemin vers le fichier de config YAML/JSON")

    parser.add_argument("--user_id", type=int, default=None,
                        help="User ID pour l'inférence")

    parser.add_argument("--top_k", type=int, default=10,
                        help="Nombre de recommandations en mode infer")

    parser.add_argument("--model_path", type=str, default=None,
                        help="Chemin vers le modèle sauvegardé pour l'inférence")

    args = parser.parse_args()

    # ---------------------------------------------------------
    # Charger config
    # ---------------------------------------------------------
    config = load_config(args.config)
    logger.info(f"Configuration chargée depuis {args.config}")

    # ---------------------------------------------------------
    # Mode TRAINING
    # ---------------------------------------------------------
    if args.mode == "train":
        logger.info("===== MODE TRAINING =====")

        # Charger les datasets (fichiers définis dans le YAML)
        user_history = pd.read_csv(config["data"]["user_history"])
        user_search_history = pd.read_csv(config["data"]["user_search_history"])
        user_profile_df = pd.read_csv(config["data"]["user_profile"])
        product_catalog = pd.read_csv(config["data"]["product_catalog"])

        # Charger tokenizer
        tokenizer_path = config["training"]["tokenizer_path"]
        with open(tokenizer_path, "r") as f:
            tokenizer_json = json.load(f)
        tokenizer = tf.keras.preprocessing.text.tokenizer_from_json(tokenizer_json)

        logger.info("Lancement du training...")
        trained_model = train_two_tower_model(
            config=config,
            user_history=user_history,
            user_search_history=user_search_history,
            user_profile_df=user_profile_df,
            product_catalog=product_catalog,
            tokenizer=tokenizer
        )

        logger.info("Training terminé et modèle sauvegardé.")

    # ---------------------------------------------------------
    # Mode INFERENCE
    # ---------------------------------------------------------
    elif args.mode == "infer":
        logger.info("===== MODE INFERENCE =====")

        if args.model_path is None:
            raise ValueError("En mode infer, --model_path est obligatoire.")

        if args.user_id is None:
            raise ValueError("En mode infer, vous devez fournir --user_id")

        # Charger model
        logger.info(f"Chargement du modèle depuis {args.model_path}...")
        trained_model = tf.keras.models.load_model(args.model_path)

        # Charger embeddings produits
        emb_path = args.model_path + "_product_embeddings.npy"
        product_embeddings = np.load(emb_path, allow_pickle=True).item()

        # Charger tokenizer
        with open(args.model_path + "_tokenizer.json", "r") as f:
            tok_json = json.load(f)
        tokenizer = tf.keras.preprocessing.text.tokenizer_from_json(tok_json)

        # Charger datasets utilisateur
        user_history = pd.read_csv(config["data"]["user_history"])
        user_search_history = pd.read_csv(config["data"]["user_search_history"])
        user_profile_df = pd.read_csv(config["data"]["user_profile"])

        logger.info(f"Calcul des recommandations pour user={args.user_id}...")
        top_products = recommend_top_k(
            user_id=args.user_id,
            trained_model=trained_model,
            product_embeddings=product_embeddings,
            K=args.top_k,
            user_profile_df=user_profile_df,
            user_history=user_history,
            user_search_history=user_search_history,
            tokenizer=tokenizer
        )

        logger.info(f"Top-{args.top_k} recommandations : {top_products}")
        print(top_products)


if __name__ == "__main__":
    main()

