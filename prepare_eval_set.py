from pathlib import Path
import random
import shutil

# Tous les chemins partent du dossier qui contient ce script.
project_dir = Path(__file__).resolve().parent
source_dir = project_dir / "mvtec_anomaly_detection" / "screw" / "test" / "good"
output_dir = project_dir / "evaluation" / "images"

images = sorted(source_dir.glob("*.png"))
if len(images) < 5:
    raise ValueError(f"Il faut au moins 5 images. Trouvé {len(images)} dans {source_dir}")

# Un tirage reproductible permet de retrouver les mêmes photos.
random.Random(42).shuffle(images)
output_dir.mkdir(parents=True, exist_ok=True)

for image in images[:5]:
    shutil.copy2(image, output_dir / image.name)
    print(image.name)

print(f"5 photos copiées dans {output_dir}")