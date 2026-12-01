# Reconnaissance vocale (speech-to-text) par Transformer, écrite de zéro

Un modèle de **reconnaissance vocale en français**, conçu, codé et entraîné **sans aucun modèle pré-entraîné** : un Transformer encodeur avec une loss CTC, en PyTorch, entraîné sur **894 heures** de Common Voice FR.

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Python](https://img.shields.io/badge/Python_3.12-3776AB?style=flat&logo=python&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-Kaggle_·_Colab_T4-20BEFF?style=flat&logo=kaggle&logoColor=white)

## Résultats

| Mesure | Valeur | Ce que ça veut dire |
|---|---|---|
| **WER sur le test officiel** | **43,3 %** (15 936 clips, voix jamais entendues) | Mesuré **une seule fois**, sur un jeu qui n'a servi à aucun choix |
| **CER sur le test officiel** | **14,4 %** | 6 lettres sur 7 sont justes : le son est bien perçu, les erreurs restantes sont surtout de l'orthographe |
| **Effet des données** | WER de **70,8 % → 38,3 %** sur **les mêmes 484 clips** | Même modèle, même code : seul le volume de données change (19 h → 894 h) |
| **Vitesse sur CPU** | **RTF 0,014**, 75 ms par phrase de 6 s | Environ 70 fois plus rapide que le temps réel, sur un portable Intel i5 de 2017 |
| **Taille** | **3,6 M de paramètres** | Environ 10 fois moins que le plus petit Whisper (39 M) |

![Courbes de l'entraînement sur 894 h](figures/courbes_grand_s_specaug_20ep.png)

*WER : pourcentage de mots faux. CER : pourcentage de lettres fausses. RTF : temps de calcul ÷ durée de l'audio.*

**En cours :** la comparaison avec **Whisper large-v3-turbo** (le modèle du robot) sur les mêmes 15 936 clips, avec deux protocoles de comptage (avec et sans ponctuation) et la vitesse mesurée sur le même GPU ([`stt_10`](stt_10_whisper_test_officiel.ipynb)).

## Ce que j'ai construit

```
mp3 ──► 16 kHz mono ──► log-Mel (80 bandes, 25 ms / 10 ms) ──► normalisation
                                                                   │
                                                 (train seulement) SpecAugment
                                                                   ▼
   texte normalisé                Conv2D ×2 (÷ 4 en temps) ──► encodage des positions
   (49 caractères + blank)                                 ──► 12 blocs Transformer
          │                                                ──► 50 scores par instant
          └─────────────────► loss CTC ◄───────────────────────────┘
                                 │
                    décodage glouton ──► texte ──► WER / CER
```

Tout est écrit à la main dans [`stt/`](stt/), sans bibliothèque de reconnaissance vocale :

- **Le modèle** ([`stt/model.py`](stt/model.py)) : sous-échantillonnage par convolutions, encodage sinusoïdal des positions, attention multi-tête avec masque de padding, blocs Transformer *pre-norm*. Chaque bloc a été **vérifié contre l'implémentation de référence de PyTorch** (écart maximum de l'ordre de 10⁻⁷).
- **Les données** ([`stt/audio.py`](stt/audio.py), [`stt/text.py`](stt/text.py), [`stt/dataset.py`](stt/dataset.py)) : log-Mel, normalisation du texte, vocabulaire de 49 caractères choisi après analyse, mise en batch avec padding.
- **L'entraînement** ([`stt/training.py`](stt/training.py), [`stt/augment.py`](stt/augment.py)) : SpecAugment, AdamW, warmup puis décroissance cosinus, clipping du gradient. Un *sampler* reproductible permet de **reprendre au milieu d'une époque** après une coupure de session GPU.
- **L'évaluation** ([`stt/metrics.py`](stt/metrics.py)) : décodage CTC, distance d'édition, WER et CER.

## La démarche

Chaque étape repose sur une observation chiffrée, notée dans le [journal](JOURNAL_PROJET.md).

1. **Analyse des données** (19 h, 275 voix) : choix du vocabulaire (de 178 à 49 caractères), du sous-échantillonnage (÷ 4, compatible avec la contrainte du CTC), et des réglages audio.
2. **Test d'overfitting sur 10 clips** : le modèle apprend 10 phrases par cœur (WER 3,7 %). Le code d'entraînement est donc correct avant de dépenser du temps GPU.
3. **Première référence** (200 époques, GPU Kaggle) : WER 72,5 %, avec un net **sur-apprentissage**. Le meilleur modèle est choisi sur le WER, pas sur la loss : la loss aurait gardé un modèle moins bon (80,9 %).
4. **SpecAugment** : sur-apprentissage supprimé, mais le WER plafonne à 70,8 %. **Diagnostic : le modèle manque de données**, pas de capacité.
5. **Passage à 894 h** (10 295 voix, environ 21 h de GPU en 3 sessions Kaggle et Colab, avec reprise automatique) : WER 37,4 % sur le dev officiel.
6. **Évaluation honnête** : test officiel mesuré une seule fois (43,3 %), puis le nouveau modèle sur l'**ancien dev** pour comparer sur le même examen (70,8 % → 38,3 %). Le diagnostic de l'étape 4 est confirmé.
7. **Vitesse** : RTF de 0,014 sur CPU, contre environ 11,7 pour Whisper turbo sur la même machine (mesure indicative sur 3 clips).

**Les règles suivies tout au long :**
- une seule modification par essai ;
- le test n'est mesuré qu'une fois ;
- les comparaisons se font sur les mêmes clips ;
- aucune phrase du dataset n'est publiée, conformément aux conditions de Mozilla Data Collective.

## Limites et suite

- **Un WER de 43 % reste trop haut pour le robot** : l'objectif est sous 20 %. Les phrases courtes, de moins de 3 s, sont les plus difficiles (WER 56,5 %). C'est un vrai problème, parce que les commandes vocales sont souvent courtes.
- **Pistes, par ordre de priorité :**
  - un modèle de langue au décodage, pour l'orthographe ;
  - un modèle plus gros : la vitesse le permet largement ;
  - un travail sur les phrases courtes.

## Contexte

Ce dépôt est ma partie **recherche** du projet de fin d'études **J-ONE** : une interaction vocale en français et en anglais avec un robot humanoïde **Unitree G1**, réalisée en équipe ([dépôt de l'équipe](https://github.com/mohamed-943/projet-J-ONE)). Le robot utilise Whisper en production. Ce travail vise à comprendre et maîtriser toute la chaîne, puis à mesurer jusqu'où un modèle fait main peut s'en approcher.

## Pour aller plus loin

- [`JOURNAL_PROJET.md`](JOURNAL_PROJET.md) : chaque étape, ce qui a été observé, décidé, et pourquoi ;
- [`NOTIONS_THEORIQUES.md`](NOTIONS_THEORIQUES.md) : 28 notions (CTC, attention, SpecAugment, RTF…), chacune avec un exemple, l'endroit où elle est appliquée et le code commenté ;
- [`DEROULE_TECHNIQUE.md`](DEROULE_TECHNIQUE.md) : le détail des étapes, des fichiers et de la façon de relancer les calculs ;
- les notebooks `stt_01` à `stt_10`, dans l'ordre du projet.

**Lancer le code :** `uv sync`, puis les notebooks. Les données Common Voice ne sont pas incluses : leur redistribution est interdite. Elles se téléchargent avec un compte Mozilla Data Collective (voir le [journal](JOURNAL_PROJET.md), entrée du 30 octobre).

## Auteur

**Junior Stevy Gatsoundou**, élève ingénieur en informatique et IA à HESTIM (Casablanca). Disponible pour un **stage de fin d'études de 6 mois à partir de janvier 2027**.

[LinkedIn](https://www.linkedin.com/in/junior-stevy-gatsoundou) · [Portfolio](https://gatsoundoujuniior-netizen.github.io/portfolio-junior-gats/)
