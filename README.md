# Albion YOLO Bot (Non-Production)

Ce projet crée un pipeline complet pour **collecter des captures**, **entraîner YOLOv5**, puis **détecter et cliquer automatiquement** sur des ressources (wood/ore/fiber/stone) dans une version non-production d'Albion Online.

> ⚠️ Usage strictement éducatif / non-production dans le cadre du projet scolaire décrit.

## Structure du projet
```
albion-yolo-bot/
  README.md
  requirements.txt
  albion.yaml
  train_model.md
  config.json
  scripts/
    train.py
    collect_screenshots.py
    run_bot.py
    utils.py
  weights/
    best.pt  (non inclus)
```

## Installation
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Guide pas à pas (entraîner + tester)
1) **Préparer le dataset**
   - Placez vos images dans `dataset/images/train` et `dataset/images/val`.
   - Placez les labels YOLO correspondants dans `dataset/labels/train` et `dataset/labels/val`.
   - Vérifiez que vos classes correspondent à `albion.yaml`.

2) **Lancer l'entraînement**
   ```bash
   python train.py --img 640 --batch 16 --epochs 80 --data albion.yaml --weights yolov5s.pt
   ```
   - À la fin, récupérez le modèle dans `runs/train/exp/weights/best.pt`.
   - Copiez-le dans `weights/best.pt`.

3) **Configurer la zone de scan**
   - Ouvrez `config.json` et ajustez `monitor` (top/left/width/height) selon votre écran.
   - Ajustez `confidence_threshold`, `target_strategy` et `allowed_classes` si nécessaire.

4) **Tester le bot**
   ```bash
   python scripts/run_bot.py
   ```
   - **F8** pour activer/désactiver.
   - **q** pour quitter.
   - La fenêtre **Albion Resource Scanner** affiche les détections et les FPS si `display=true`.

## Configuration
Le fichier `config.json` contrôle la zone de capture et la stratégie de ciblage.

Exemple (par défaut) :
```json
{
  "monitor": {"top": 100, "left": 100, "width": 800, "height": 600},
  "confidence_threshold": 0.45,
  "click_cooldown_s": 0.5,
  "duplicate_click_radius": 12,
  "target_strategy": "highest_confidence",
  "display": true,
  "max_fps": 30,
  "allowed_classes": ["wood", "ore", "fiber", "stone"],
  "weights_path": "weights/best.pt"
}
```

## Collecte d'images
```bash
python scripts/collect_screenshots.py
```
- **s** : sauvegarder une capture dans `dataset/images/raw/`
- **q** : quitter

## Entraînement YOLOv5
Voir `train_model.md`. Commande attendue :
```bash
python train.py --img 640 --batch 16 --epochs 80 --data albion.yaml --weights yolov5s.pt
```

Si vous avez cloné YOLOv5 dans `./yolov5` :
```bash
python scripts/train.py
```

## Lancer le bot
```bash
python scripts/run_bot.py
```
Raccourcis :
- **F8** : activer/désactiver le bot
- **q** : quitter

## Debug & Performance
- Fenêtre OpenCV : **Albion Resource Scanner** (avec FPS + temps d'inférence)
- Le bot évite les clics doublons au même endroit (rayon configurable)
- `pyautogui.FAILSAFE` activé : déplacer la souris dans un coin pour stop d'urgence

## Notes Windows
- `keyboard` peut nécessiter un lancement en mode administrateur pour détecter les touches globales.
- Si problème, remplacez `keyboard` par `pynput`.
