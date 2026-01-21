# Entraîner YOLOv5 (Albion Online - non-production)

## Prérequis
- Dataset annoté au format YOLO dans `dataset/`.
- Classes définies dans `albion.yaml`.

## Commande d'entraînement
```bash
python train.py --img 640 --batch 16 --epochs 80 --data albion.yaml --weights yolov5s.pt
```

## Notes
- Utilisez une version officielle de YOLOv5 (Ultralytics).
- Vérifiez que vos labels correspondent à la liste des classes dans `albion.yaml`.
- Les weights finales seront dans `runs/train/exp/weights/` (ex: `best.pt`).
