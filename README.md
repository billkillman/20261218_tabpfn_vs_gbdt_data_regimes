# TabPFN-v2 sans réglage ou gradient boosting réglé : où l'écart se referme-t-il quand le nombre de lignes d'entraînement croît ?

> **En bref.** TabPFN-v2 sans réglage devance les boostings réglés à effectif moyen (environ 100 à 250 lignes), mais pas à 25 ou 50, et l'écart disparaît au-delà de quelques milliers de lignes. Contrôle négatif et incertitudes à consolider. ROC-AUC à N=100 : 0,712 [0,696 ; 0,729] pour TabPFN-v2 sans réglage, contre 0,637 [0,624 ; 0,651] pour GBDT réglé (XGBoost ou LightGBM) (5000 exemples de test, échelle complète).

## Sommaire

1. [La question](#la-question)
2. [Le protocole](#le-protocole)
3. [Les résultats](#les-résultats)
4. [Ce qu'il faut retenir](#ce-quil-faut-retenir)
5. [Rejouer l'expérience](#rejouer-lexpérience)
6. [Contenu du dépôt](#contenu-du-dépôt)
7. [Références](#références)
8. [Glossaire](#glossaire)

## La question

L'expérience cherche à savoir si TabPFN-v2, un modèle d'IA pré-entraîné pour les tableaux de données, prédit mieux le risque de défaut que les méthodes classiques (XGBoost, LightGBM) quand on dispose de très peu d'exemples. Son idée est de lire les exemples connus comme un contexte et de prédire aussitôt, sans entraînement ni réglage, alors que les méthodes classiques doivent être réglées pour chaque tableau. Les trois modèles apprennent sur les mêmes échantillons, de 25 à 10 000 lignes, puis sont notés sur le même jeu de test : qualité du classement, fiabilité des probabilités, temps de calcul et mémoire. La comparaison permet de décider jusqu'à quel volume de données TabPFN-v2 vaut son coût de calcul, et à partir de quand les méthodes classiques reprennent l'avantage.

**Hypothèse testée.** TabPFN-v2 sans réglage dépasse XGBoost et LightGBM réglés en ROC-AUC d'au moins 0,02 à 25-100 lignes d'entraînement, l'écart passe sous 0,01 au-delà de 2 500 lignes sur au moins 3 jeux sur 4, et son ECE n'est pas pire que celui de XGBoost à partir de 100 lignes ; en contrepartie, sa latence par ligne est au moins 50 fois supérieure.

| | Référence | Nouvelle approche |
|---|---|---|
| **Approche** | XGBoost et LightGBM réglés | TabPFN-v2 sans réglage |
| **Principe** | Gradient boosting avec recherche aléatoire d'hyperparamètres validée en validation croisée sur chaque sous-échantillon d'entraînement. | Modèle de fondation tabulaire pré-entraîné qui reçoit les lignes d'entraînement comme contexte et prédit en une passe, sans optimisation d'hyperparamètres. |
| **Mise en œuvre** | xgboost.XGBClassifier (API scikit-learn) et lightgbm.LGBMClassifier ; sklearn RandomizedSearchCV (12 tirages, validation croisée stratifiée à 3 plis, ROC-AUC) sur max_depth, learning_rate, n_estimators, subsample, colsample_bytree, min_child_weight ; variables catégorielles encodées en ordinal ; early stopping désactivé ; n_jobs=2. Le meilleur des deux est reporté séparément. | Paquet PyPI tabpfn (Prior Labs) ; TabPFNClassifier instancié avec le point de contrôle v2 téléchargé par huggingface_hub (Prior-Labs/TabPFN-v2-clf, fichier tabpfn-v2-classifier.ckpt) passé en model_path, pour éviter les poids d'une version ultérieure ; paramètres par défaut, n_estimators=4 ; device cuda si disponible. Licence priorlabs-1-1 à faire valider pour usage commercial. |
| **Modèles** | — | [`Prior-Labs/TabPFN-v2-clf`](https://huggingface.co/Prior-Labs/TabPFN-v2-clf) |

## Le protocole

```mermaid
flowchart LR
    D["Jeu public<br/>scikit-learn/credit-card-clients"] --> S["Même découpage<br/>5000 exemples de test"]
    S --> R["Référence<br/>XGBoost et LightGBM réglés"]
    S --> N["Nouvelle approche<br/>TabPFN-v2 sans réglage"]
    R --> M["Mêmes métriques<br/>ROC-AUC à N=100, ROC-AUC à la plus grande taille, ECE-10, Score de Br…"]
    N --> M
    M --> C["Comparaison<br/>intervalles de confiance à 95 %"]
```

- **Données** : [`scikit-learn/credit-card-clients`](https://huggingface.co/datasets/scikit-learn/credit-card-clients) (configuration `default`), évaluation sur le découpage `train` (5000 exemples). Quatre jeux de défaut de crédit, de score de risque et d'appétence pour un dépôt à terme, de 10 000 à 45 000 lignes, avec variables mixtes et taux de positifs variés : ils couvrent les régimes de données où un modèle pré-entraîné peut ou non battre le boosting, et permettent de mesurer calibration et coût.
- **Écarts avec des données réelles** : Jeux anglophones, anciens (Taïwan 2005, HELOC, Portugal), sans dérive temporelle, sans graphe ; inria-soda/tabular-benchmark est possiblement rééquilibré (ECE biaisé) ; peu de variables sensibles exploitables pour l'équité ; volumes inférieurs à ceux des portefeuilles réels ; licences hétérogènes.
- **Déroulé** : Trois jeux publics binaires de risque de crédit (credit-card-clients, Give Me Some Credit et HELOC) n'ont chacun qu'un split « train ». On y tire une fois un test fixe stratifié de 5 000 lignes, puis, dans le reste, des sous-échantillons d'entraînement stratifiés de 25 à 10 000 lignes (9 tailles, 3 tirages, au moins 2 positifs). Les trois modèles reçoivent les mêmes lignes à chaque fois. XGBoost et LightGBM sont réglés par recherche aléatoire (12 tirages, validation croisée stratifiée interne à 3 plis, ROC-AUC). TabPFN-v2, épinglé à une révision précise, est utilisé sans réglage avec n_estimators=4. On mesure sur le même test la ROC-AUC, l'ECE-10, le score de Brier, le coût par ligne et le pic de mémoire, avec des intervalles par bootstrap apparié, un test de Wilcoxon, la taille de croisement et un contrôle par mélange des étiquettes.
- **Deux échelles, un seul code** : l'échelle réduite (1000 exemples, CPU, 2 min) valide la mécanique ; l'échelle complète (GPU T4 (Google Colab), 19 min) donne les résultats.

![À gauche, part de positifs par jeu](figures/data_overview.png)

*À gauche, part de positifs par jeu ; à droite, lignes du réservoir et du test fixe (échelle log), avec en pointillés les tailles d'entraînement de la grille.*

**Les métriques**

| Métrique | Ce qu'elle mesure | Meilleur si |
|---|---|---|
| ROC-AUC à N=100 ★ | Probabilité qu'un cas positif reçoive un score plus élevé qu'un cas négatif, avec 100 lignes d'entraînement (0,5 = hasard). | plus haut |
| ROC-AUC à la plus grande taille | Même mesure, avec la plus grande taille d'entraînement atteinte. | plus haut |
| ECE-10 | Écart moyen entre les probabilités annoncées et les fréquences réellement observées, sur 10 intervalles. | plus bas |
| Score de Brier | Erreur quadratique moyenne entre la probabilité prédite et la classe réelle. | plus bas |
| Coût total par ligne de test | Secondes de réglage, d'ajustement et de prédiction, divisées par le nombre de lignes de test. | plus bas |
| Pic de mémoire additionnel | Mémoire supplémentaire maximale consommée pendant l'ajustement et la prédiction, en Mo. | plus bas |
| Écart d'AUC au meilleur GBDT | AUC de TabPFN-v2 moins celle du meilleur boosting sur le test ; positif = avance de TabPFN-v2 (sans objet pour la référence). | plus haut |
| AUC après mélange des étiquettes | Contrôle : l'AUC doit rester proche de 0,5 quand le lien entre variables et cible est cassé. | — |

★ métrique principale : c'est elle qui tranche la question.

## Les résultats

| Approche | ROC-AUC à N=100 ★ ↑ | ROC-AUC à la plus grande taille ↑ | ECE-10 ↓ | Score de Brier ↓ | Coût total par ligne de test ↓ | Pic de mémoire additionnel ↓ | Écart d'AUC au meilleur GBDT ↑ | AUC après mélange des étiquettes | Latence médiane (ms) ↓ |
|---|---|---|---|---|---|---|---|---|---|
| GBDT réglé (XGBoost ou LightGBM) (référence) | 0,637 [0,624 ; 0,651] | **0,776 [0,761 ; 0,793]** | 0,0414 [0,0351 ; 0,0504] | 0,166 [0,159 ; 0,172] | **0,00341** | **8,13** | — | 0,474 | 0 |
| TabPFN-v2 sans réglage (nouvelle approche) | **0,712 [0,696 ; 0,729]** | 0,766 [0,75 ; 0,783] | **0,0399 [0,0365 ; 0,048]** | **0,148 [0,142 ; 0,155]** | 0,00431 | 1,78e+03 | 0,0443 [0,0335 ; 0,0542] | 0,434 | 4,16 |

★ métrique principale · ↑ plus haut = meilleur · ↓ plus bas = meilleur · entre crochets : intervalle de confiance à 95 % (bootstrap) · en gras : la meilleure valeur.

![Valeur de chaque métrique par approche](figures/comparison.png)

*Valeur de chaque métrique par approche (★ : métrique principale, à maximiser) ; les barres d'erreur donnent l'intervalle de confiance à 95 % sur 5000 exemples de test.*

![ROC-AUC de test selon le nombre de lignes d'entraînement](figures/learning_curves.png)

*ROC-AUC de test selon le nombre de lignes d'entraînement (log), par jeu. Ligne : moyenne des tirages ; bande : min-max. Des courbes qui se rejoignent à droite signalent un écart qui se referme.*

![À gauche](figures/calibration.png)

*À gauche : diagramme de fiabilité à N=100 (diagonale = calibration parfaite). À droite : ECE-10 moyen sur les jeux et tirages selon N ; plus bas = mieux calibré.*

![Coûts selon N](figures/cost.png)

*Coûts selon N (échelles log). À gauche, latence de prédiction par ligne de test ; à droite, coût total par ligne, recherche d'hyperparamètres des boostings comprise. Médianes sur jeux et tirages.*

**Lecture** (confiance moyenne). À l'échelle complète (3 jeux de crédit, 3 tirages, GPU T4), TabPFN-v2 sans réglage devance les boostings réglés d'environ +0,024 d'AUC à N=100 et jusqu'à +0,04 à N=100-250 sur le jeu principal (+0,044 pour IC 0,033-0,054, à N=100, un seul jeu). À N=25 et 50 l'avance est nulle ou négative. Au-delà de 2 500 lignes l'écart est inférieur à 0,01, et le GBDT est légèrement devant à 10 000 lignes (-0,005), sans différence nette. La calibration est équivalente (ECE 0,040 contre 0,041 à N=100) et la latence de prédiction est environ 950 fois supérieure, sur GPU face à CPU, avec un pic de mémoire d'environ 1,8 Go. La source (avance de 0,035 à N=25 qui fond de 75 %) n'est reproduite que dans sa tendance, avec d'autres jeux et peu de tirages. Le contrôle par mélange des étiquettes, mené une seule fois, reste à rejouer.

## Ce qu'il faut retenir

**Réserves**

- Le contrôle négatif n'est pas passé proprement : il n'a été fait qu'une fois et l'AUC obtenue est un peu sous 0,5. Une fuite de données est peu probable, car elle ferait monter l'AUC, mais le contrôle ne tranche pas.
- L'avance de TabPFN-v2 n'apparaît nettement qu'autour de 100 à 250 lignes. À 25 et 50 lignes elle est absente sur ces jeux, et le +0,044 est le meilleur cas parmi les jeux testés.
- Les intervalles et les p-valeurs affichés sont trop optimistes. Les écarts inférieurs à environ 0,01 d'AUC ne se distinguent pas du bruit de tirage.

**Limites**

- Le jeu d'appétence prévu au plan n'est pas utilisé : son identifiant public contient un terme de secteur exclu du dépôt. L'expérience porte donc sur trois jeux de risque de crédit seulement, et le critère « 3 jeux sur 4 » devient « au moins 75 % des jeux ».
- Les jeux sont anciens et anglophones, sans dérive temporelle. inria-soda/tabular-benchmark est possiblement rééquilibré, ce qui biaise l'ECE.
- Les variables catégorielles sont passées en codes ordinaux sans être déclarées à TabPFN-v2, ce qui peut le désavantager légèrement.
- Latence et mémoire dépendent du matériel (CPU à l'échelle réduite, GPU à l'échelle complète) et ne se transposent pas directement à l'environnement cible.
- Avec 2 ou 3 tirages par taille, le test de Wilcoxon a peu de puissance : ses p-valeurs sont indicatives.

**Pistes d'amélioration**

- Les « croisements à 25 lignes » sont un artefact de bruit. Sur credit_card_clients, le GBDT ne dépasse TabPFN-v2 de façon durable qu'à 10 000 lignes, et sans différence nette.
- Il n'y a pas de preuve que TabPFN-v2 soit mieux calibré : les deux modèles sont équivalents à N=100. Les agrégats à 10 000 lignes ne couvrent que deux jeux.
- Le facteur de 951 en latence vaut pour la prédiction seule, sur ce GPU face à 2 cœurs CPU. En coût total par ligne, réglage compris, l'écart est faible. Mémoire et latence ne se transposent pas telles quelles à un autre matériel.

## Rejouer l'expérience

```mermaid
flowchart LR
    A["1. Jeu public<br/>se faire une conviction"] --> B["2. Vos données<br/>même protocole, même code"]
    B --> C["3. Décision<br/>sur vos métriques métier"]
```

### Sur le jeu public

```bash
pip install -r requirements.txt
jupyter lab experiment.ipynb
```

Dans la cellule de paramètres : `PHASE = "public"`, puis `SCALE = "reduced"` (quelques minutes sur CPU, pour vérifier) ou `SCALE = "full"` (résultats publiés ; GPU T4 (Google Colab), 19 min). Les résultats sont écrits dans `outputs/results_public.json`, les figures dans `outputs/figures/` (les résultats publiés en sont une copie, dans `results/` et `figures/`).

### Sur vos données (environnement de services financiers)

Le même protocole, sur vos données, dans votre environnement : seule la cellule `PRIVATE_CONFIG` s'adapte. Le code de cette phase a été exécuté de bout en bout sur un jeu factice écrit comme un vrai export (dossier de fichiers, CSV « ; » en Windows-1252, colonnes à faire correspondre), contre un service simulé à la convention OpenAI (clé lue dans un fichier de secret), modèles chargés hors ligne.

**1. Préparer le jeu de données.** Colonnes attendues (les noms peuvent différer : on les fait correspondre dans `PRIVATE_CONFIG["columns"]`) :

| Colonne attendue | Type | Contenu |
|---|---|---|
| `customer_id` | string | Identifiant pseudonymisé du client, utilisé seulement pour le découpage par client. |
| `snapshot_date` | date | Date d'observation des variables, pour le découpage temporel. |
| `features` | numérique/catégoriel | Variables explicatives (colonnes séparées, noms explicites en snake_case). |
| `target` | int (0/1) | Cible binaire observée après la date d'observation (défaut, souscription, fraude confirmée). |

Volume conseillé : Au moins 50 000 lignes et 500 positifs par tâche, plus un lot de 20 000 lignes pour le test ; idéalement 3 tâches de taux de positifs différents (dont une rare).

**Conditions pour que la comparaison soit concluante**

- Au moins 500 positifs et 500 négatifs dans le lot d'entraînement complet, pour échantillonner les 9 tailles avec au moins 2 positifs.
- Découpage temporel : test sur la période la plus récente, entraînement sur les périodes antérieures, sans client commun entre les deux.
- Cible définie par la même règle métier que pour le modèle en production, avec un horizon d'observation fixé et noté.
- Exclure les variables disponibles seulement après l'événement (fuite), comme la durée d'un appel.
- Conserver les variables telles qu'en production (même encodage), sans normalisation propre à un modèle.
- Anonymiser ou pseudonymiser les identifiants et retirer les données personnelles directes ; vérifier la limite de 500 variables de TabPFN.
- Rejouer 3 tirages par taille au minimum et rapporter les intervalles.

**Constituer l'extraction.** Extraire d'un entrepôt de données clients un instantané par date d'observation, joindre la cible observée sur l'horizon retenu, filtrer les clients éligibles, puis tirer un lot de test récent fixe et un réservoir d'entraînement plus ancien dans lequel les sous-échantillons stratifiés sont tirés.

**2. Rendre les modèles disponibles hors ligne** (si l'environnement n'a pas accès à Internet) :

```bash
python download_models.py ./models --scale full   # sur un poste connecté
```

puis copier le dossier dans l'environnement et le désigner par `LOCAL_MODELS_DIR`. Les révisions téléchargées sont celles des résultats publiés.

**3. Configurer** l'environnement du notebook à partir de `private.env.example` (ou directement la cellule `PRIVATE_CONFIG`). Jamais de clé dans le notebook : une variable, un fichier de secret monté ou la saisie masquée.

| Variable | Rôle |
|---|---|
| `PRIVATE_DATA` | jeu de données : fichier ou dossier (csv, tsv, parquet, jsonl, json, xlsx) ; `fake` pour tester le code sur un jeu factice |
| `LOCAL_MODELS_DIR` | (facultatif) dossier des poids copiés localement (`org--nom/`), pour travailler sans Internet |
| `HTTPS_PROXY, SSL_CERT_FILE, PIP_INDEX_URL` | (facultatif) proxy, autorité de certification et miroir PyPI d'entreprise |
| `SERVICE_TIMEOUT_S, SERVICE_MAX_RETRIES` | (facultatif) délai (120 s) et tentatives (3) par appel de service |

**4. Lancer** avec `PHASE = "private"` (et `SCALE = "full"`). La cellule d'initialisation affiche une liste de contrôle (jeu, colonnes, modèles, services) et s'arrête sur ce qui manque, avant tout calcul. Les résultats sont écrits dans `outputs/results_private.json` (avec versions, machine, graine et empreinte des données).

**5. Interpréter.** Métriques métier à suivre : ROC-AUC et PR-AUC, lift dans les 10 % meilleurs scores, ECE, coût par ligne en inférence et mémoire, stabilité du classement des clients entre tirages.

**Garde-fous.** Pas de variables sensibles (RGPD) hors audit d'équité séparé ; aucun résultat TabPFN ne se substitue à un modèle de décision sans explicabilité validée (SHAP ou équivalent) ; scoring de crédit des particuliers classé à haut risque : usage limité à l'exploration. En phase `private`, le notebook refuse les services publics (OpenAI, Anthropic, Mistral, Hugging Face…) et le HTTP non chiffré, n'affiche aucune donnée brute et coupe la télémétrie des bibliothèques ; avec `LOCAL_MODELS_DIR`, il travaille sans accès à Internet.

## Contenu du dépôt

| Fichier | Contenu |
|---|---|
| `experiment.ipynb` | le notebook : question, données, deux approches, évaluation, analyse, bilan (sorties incluses) |
| `helpers.py` | fonctions communes : phases et échelles, services internes, lecture des données, mesures, figures |
| `results/results.json` | résultats publiés (échelle complète) : métriques, intervalles, latences, versions et machine |
| `results/results_reduced_scale.json` | résultats de l'échelle réduite (validation de la mécanique, CPU) |
| `figures/` | figures du notebook reprises dans ce README |
| `requirements.txt` | versions exactes des bibliothèques utilisées |
| `private.env.example` | variables d'environnement pour exécuter le notebook sur vos données |
| `download_models.py` | téléchargement des poids des modèles, pour un environnement sans Internet |

## Références

**Sources de l'approche**

- [Tabular Foundation Models Across Data Regimes: A Multi-Dimensional Comparison with Traditional Learners](https://arxiv.org/abs/2612.25964)
- [Tabular-Gauge-Benchmark (dépôt GitHub)](https://github.com/Siri1702/Tabular-Gauge-Benchmark)

**Autres jeux de données examinés**

| Jeu | Accès | Intérêt | Pourquoi pas ici |
|---|---|---|---|
| [TabArena/BeyondArena](https://huggingface.co/datasets/TabArena/BeyondArena) | Hugging Face, libre | Plus de 100 configs dont credit_g et amex_non_iid (1,2 M lignes). | Licences par jeu à trier, configs lourdes ; réserve pour une suite sur les volumes élevés. |
| [mstz/australian_credit](https://huggingface.co/datasets/mstz/australian_credit) | Hugging Face, libre | 690 lignes, variables anonymes. | Trop petit pour la zone des milliers de lignes, métadonnées contradictoires. |

**Licences**

- Jeu de données `scikit-learn/credit-card-clients` : cc0-1.0
- `Prior-Labs/TabPFN-v2-clf` : other (licence propre au modèle : lire ses conditions, notamment d'usage commercial)
- Vérifier la licence de chaque modèle avant tout usage au-delà de l'évaluation.

## Glossaire

| Terme | Définition |
|---|---|
| **Gradient boosting (GBDT)** | Méthode qui additionne de nombreux petits arbres de décision, chacun corrigeant les erreurs des précédents. |
| **Modèle de fondation tabulaire** | Réseau pré-entraîné sur un grand nombre de tableaux, qui s'applique à un nouveau tableau sans réentraînement. |
| **Apprentissage en contexte** | Le modèle reçoit les exemples étiquetés en entrée, avec les lignes à prédire, au lieu d'ajuster ses poids sur eux. |
| **ROC-AUC** | Capacité d'un score à classer les cas positifs avant les négatifs : 1 = parfait, 0,5 = hasard. |
| **Calibration (ECE)** | Accord entre les probabilités annoncées et la fréquence réellement observée : sur les cas prédits à 30 %, environ 30 % doivent être positifs. |
| **Validation croisée interne** | Découpage du seul échantillon d'entraînement en plis, pour choisir les réglages sans jamais regarder le test. |
| **Bootstrap** | Tirages répétés avec remise des lignes de test, pour mesurer à quel point un chiffre dépend de l'échantillon. |
| **Test de Wilcoxon apparié** | Test statistique qui compare deux modèles évalués sur les mêmes conditions, sans supposer de loi normale. |
| **Contrôle par permutation** | Mélange des étiquettes pour vérifier qu'un modèle retombe au niveau du hasard quand il n'y a plus de signal. |
