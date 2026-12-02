from pathlib import Path

import cv2
import numpy as np

eval_dir = Path(__file__).resolve().parent / "evaluation"
mask_dir = eval_dir / "masks"
photos = sorted((eval_dir / "images").glob("*.png"))
photo = next((p for p in photos if not (mask_dir / p.name).exists()), None)

if photo is None:
    raise SystemExit("Aucune photo en attente.")

image = cv2.imread(str(photo))
if image is None:
    raise SystemExit(f"Impossible d'ouvrir {photo}")

# Afficher une vue adaptée à l'écran, calculer le masque en pleine résolution.
height, width = image.shape[:2]
scale = min(1.0, 750 / max(height, width))
preview_size = (round(width * scale), round(height * scale))
preview = cv2.resize(image, preview_size, interpolation=cv2.INTER_AREA)

while True:
    x, y, w, h = cv2.selectROI("Encadre la vis puis appuie sur Entree", preview)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        break

    x0, y0 = round(x / scale), round(y / scale)
    x1, y1 = min(width, round((x + w) / scale)), min(height, round((y + h) / scale))
    rect = (x0, y0, x1 - x0, y1 - y0)
    if rect == (0, 0, width, height):
        print("Laisse un peu de fond à l'extérieur du rectangle.")
        continue

    labels = np.zeros((height, width), dtype=np.uint8)
    bg_model = np.zeros((1, 65), dtype=np.float64)
    fg_model = np.zeros((1, 65), dtype=np.float64)
    cv2.grabCut(image, labels, rect, bg_model, fg_model, 5, cv2.GC_INIT_WITH_RECT)

    mask = np.where(np.isin(labels, [cv2.GC_FGD, cv2.GC_PR_FGD]), 255, 0).astype("uint8")
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    overlay = image.copy()
    cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)

    cv2.imshow("Contour rouge | O = enregistrer | R = refaire | Echap = quitter",
               cv2.resize(overlay, preview_size))
    key = cv2.waitKey(0) & 0xFF
    cv2.destroyAllWindows()

    if key in (ord("o"), ord("O")):
        mask_dir.mkdir(parents=True, exist_ok=True)
        output = mask_dir / photo.name
        if not cv2.imwrite(str(output), mask):
            raise OSError(f"Échec de l'enregistrement de {output}")
        print(f"Masque enregistré : {output}")
        break
    if key == 27:
        break