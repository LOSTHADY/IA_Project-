# Bâtiment de rue : modèle 3D procédural

Reconstruction fidèle, sous Blender, du bâtiment des vues de référence (`reference/vues_reference.png`) :
immeuble de rue en bois et tôle sur trois corps (gauche jaune à croupe, milieu bleu à pignon,
droite en terrasse avec citernes), galeries à balustres, stores en toile, rez-de-chaussée commerçant.

Tout est généré par **un seul script Python** (`build_batiment.py`) : géométrie, matériaux
procéduraux (aucune texture externe), lumière et les 4 caméras des vues de référence.
`batiment.blend` est la scène déjà construite, prête à ouvrir dans Blender.

## Rendus

| Vue | Fichier |
|---|---|
| Face | `renders/front.png` |
| Côté droit | `renders/side.png` |
| 3/4 | `renders/three_quarter.png` |
| Dessus | `renders/top.png` |

## Relancer chez soi

Avec Blender 4.2 ou plus récent (testé sur 5.3) :

```bash
# Toutes les vues, qualité finale, sur la carte graphique
blender --background --python build_batiment.py -- --view all --samples 512 --res 3000 --gpu

# Juste reconstruire le .blend pour l'ouvrir et le retoucher
blender --background --python build_batiment.py -- --view none --blend batiment.blend
```

Ou sans installer Blender : `pip install bpy` puis `python build_batiment.py --view front --samples 64`.

Options : `--view front|side|three_quarter|top|all|none`, `--samples`, `--res` (largeur en px),
`--out` (dossier), `--blend` (chemin du .blend), `--gpu`.

## Organisation du script

- **Repère** : x = façade (0 à 19,7 m), y = profondeur (0 = façade, négatif = rue), z = hauteur.
  Cotes déduites des vues (~81 px par mètre sur la vue de face).
- **Corps** : gauche x 0–6,6 · milieu x 6,6–12,1 · droite x 12,1–19,7 ; niveaux 0 / 3,2 / 6,4 m (5,8 m à gauche).
- `build_ground_floor`, `build_floor1`, `build_floor2`, `build_right_block`, `build_roofs` :
  chaque niveau est décrit par des listes d'ouvertures (position, type : `louvre`, `shutter`,
  `door`, `roll`, `bars`, `window`) faciles à corriger.
- Murs en **vraies planches** (variation de couleur par planche), garde-corps à balustres,
  tôles ondulées en **géométrie réelle**, feuille par feuille, avec une rouille différente sur chacune.
- Matériaux : bois patiné, peinture écaillée (bleu, turquoise, jaune), tôle galvanisée rouillée,
  enduit sale, béton, pavés, asphalte, plastique des citernes, toile translucide.

## Pour aller plus loin

- Remplacer les matériaux procéduraux par des textures PBR scannées (Poly Haven, ambientCG)
  sur les grandes surfaces (toits, murs bleus) : c'est le gain de réalisme le plus important.
- Rendu final : 512 échantillons ou plus, en 3000 px, sur GPU.
- Les vues de référence ne sont pas parfaitement cohérentes entre elles (ce sont des images générées) ;
  la vue de face a été prise comme référence principale.
