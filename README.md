# Système de recommandation Two-Tower

Ce projet implémente un système de recommandation personnalisé pour une page d'accueil e-commerce. Il utilise une architecture **Two-Tower** avec TensorFlow/Keras afin d'encoder séparément les utilisateurs et les produits dans un même espace latent, puis de classer les produits selon leur pertinence pour un utilisateur donné.

## Objectif

L'objectif est de prédire et classer les produits les plus pertinents pour chaque client à partir de plusieurs sources de données :

- profil utilisateur ;
- historique de navigation ;
- historique de recherche ;
- catalogue produit ;
- descriptions textuelles des produits.

Le résultat final est une liste ordonnée de produits recommandés, appelée `ranked_products` ou `top_k`.

## Structure du projet

```text
.
├── recommendation_system.py
└── README.md
```

Le fichier `recommendation_system.py` contient l'ensemble du pipeline :

- chargement de la configuration ;
- prétraitement des données utilisateur et produit ;
- construction du modèle Two-Tower ;
- génération du dataset d'entraînement avec échantillonnage négatif ;
- entraînement du modèle ;
- sauvegarde du modèle et des artefacts ;
- inférence et génération des recommandations Top-K.

## Données attendues

Le script attend des fichiers de données définis dans un fichier `config.yaml`.

### Données utilisateur

- `user_profile` : métadonnées utilisateur, par exemple `user_id`, `age`, `country`, `device`.
- `user_history` : historique des interactions, par exemple produits vus, clics, achats, temps passé et timestamp.
- `user_search_history` : historique des recherches utilisateur, avec texte recherché, catégorie et timestamp.

### Données produit

- `product_catalog` : catalogue des produits actifs, avec `product_id`, catégorie, prix et description.
- `product_embeddings` : embeddings produit générés après entraînement et sauvegardés avec le modèle.

## Approche utilisée

Le modèle repose sur une architecture **Two-Tower** :

- **User Tower** : encode les informations utilisateur, les données de profil, les produits récemment consultés, les requêtes de recherche et les signaux comportementaux.
- **Product Tower** : encode les informations produit, notamment l'identifiant, la catégorie, le prix et la description textuelle.
- **Scoring** : calcule un produit scalaire entre l'embedding utilisateur et l'embedding produit, puis applique une activation sigmoïde pour estimer la probabilité d'intérêt.

Les exemples positifs proviennent des interactions observées entre utilisateurs et produits. Les exemples négatifs sont générés par échantillonnage de produits non consultés par chaque utilisateur.

## Prérequis

Installez Python 3, puis les dépendances principales :

```bash
pip install tensorflow numpy pandas pyyaml
```

Le projet utilise également les modules standards suivants :

- `argparse`
- `json`
- `logging`
- `os`
- `random`
- `datetime`

## Configuration

Créez un fichier `config.yaml` contenant les chemins vers les données, les paramètres d'entraînement et le dossier de sauvegarde.

Exemple :

```yaml
data:
  user_history: data/user_history.csv
  user_search_history: data/user_search_history.csv
  user_profile: data/user_profile.csv
  product_catalog: data/product_catalog.csv

training:
  tokenizer_path: data/tokenizer.json
  text_vocab_size: 20000
  neg_ratio: 4
  batch_size: 128
  epochs: 5

model:
  save_dir: saved_models
```

## Entraînement

Pour entraîner le modèle :

```bash
python recommendation_system.py --mode train --config config.yaml
```

Pendant l'entraînement, le script :

1. charge les datasets ;
2. charge le tokenizer ;
3. construit le dataset d'entraînement ;
4. prépare les batchs ;
5. entraîne le modèle Two-Tower ;
6. génère les embeddings produits ;
7. sauvegarde le modèle et ses artefacts.

Les logs sont enregistrés dans `training.log`.

## Inférence

Pour générer des recommandations pour un utilisateur :

```bash
python recommendation_system.py --mode infer --config config.yaml --model_path saved_models/nom_du_modele.h5 --user_id 123 --top_k 10
```

Le script charge le modèle sauvegardé, reconstruit l'embedding de l'utilisateur, calcule les scores avec les embeddings produits, puis retourne les `top_k` produits les plus pertinents.

## Artefacts sauvegardés

Après entraînement, le pipeline sauvegarde :

- le modèle Keras entraîné ;
- les embeddings produits au format `.npy` ;
- le tokenizer au format JSON ;
- les hyperparamètres utilisés ;
- les logs d'entraînement.

## Sortie attendue

En mode inférence, le programme affiche une liste de produits recommandés :

```text
[1042, 881, 230, 765, 91]
```

Chaque identifiant correspond à un `product_id` du catalogue produit.

## Remarques

- Les résultats dépendent fortement de la qualité des données d'interaction.
- Les embeddings produits peuvent être recalculés après mise à jour du catalogue.
- Le modèle est adapté à un workflow complet : preprocessing, entraînement, packaging et inférence.
