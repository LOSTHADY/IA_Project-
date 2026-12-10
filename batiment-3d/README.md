# Bâtiment de rue : modèle 3D procédural

Reconstruction fidèle, sous Blender, du bâtiment des vues de référence (`reference/vues_reference.png`) :
immeuble de rue en bois et tôle sur trois corps (gauche jaune à croupe, milieu bleu à pignon,
droite en terrasse avec citernes), galeries à balustres, stores en toile, rez-de-chaussée commerçant.

Le bâtiment est généré par script (`build_batiment.py` + `interieur.py`) : structure, planches,
tôles, escaliers, cloisons. L'habillage utilise ~100 **modèles 3D scannés** (mobilier, appareils,
contenants, marchandises, plantes, arbres), des **textures scannées** et un **ciel photographié (HDRI)**,
tous issus de [Poly Haven](https://polyhaven.com) sous licence CC0, téléchargés par `assets.py`.

```bash
python assets.py          # télécharge modèles, textures et ciel dans assets/ (≈650 Mo, non versionné)
```
La scène `.blend` (≈270 Mo avec les modèles scannés) n'est pas versionnée : elle se reconstruit avec
`python build_batiment.py --view none --blend batiment.blend` après `python assets.py`.

## Rendus

| Vue | Rendu brut | Après retouche |
|---|---|---|
| Face | `renders/front.png` | `renders/front_final.jpg` |
| Côté droit | `renders/side.png` | `renders/side_final.jpg` |
| 3/4 | `renders/three_quarter.png` | `renders/three_quarter_final.jpg` |
| Dessus | `renders/top.png` | `renders/top_final.jpg` |
| Gros plan rez-de-chaussée | `renders/detail.png` | `renders/detail_final.jpg` |

`renders/comparaison.jpg` met la référence et le modèle côte à côte ;
`renders/interieur/avant_apres.jpg` compare l'ancien mobilier (formes simples) et le nouveau (modèles scannés).
La retouche (étalonnage chaud, contraste, vignettage, netteté, grain) se fait avec
`python post.py renders/*.png`.

## Intérieur

Le bâtiment est entièrement aménagé (`interieur.py`, chargé par `build_batiment.py`).

| Niveau | Contenu |
|---|---|
| Rez-de-chaussée | boutique de céréales, hall d'entrée avec escalier A et moto, boutique de tissus, quincaillerie, atelier de tailleur, épicerie (frigo, congélateur, casiers de boissons) |
| 1er étage | logement A (salon, cuisine, escalier B vers ses chambres du 2e), palier commun, logement B (salon, chambre, cuisine), cage de l'escalier C, logement C (salon, 2 chambres, cuisine, douche/WC) |
| 2e étage | 2 chambres du logement A sous la toiture, studio, terrasse avec citernes et linge |

Circulation : porte du hall → escalier A → palier → galerie de façade (dessert les logements B et C
et l'escalier C) → terrasse → galerie du 2e → studio.

Mobilier et objets : modèles scannés (lits en fer, buffets et armoires en bois peint usé, canapés,
chaises monobloc, télévisions cathodiques, ventilateurs de plafond, réglettes fluorescentes,
bouteilles de gaz, marmites émaillées, canaris, calebasses, bassines, jerricanes, casiers,
sacs, conserves et produits d'entretien sur rayonnages, caisse enregistreuse…). Pagnes et draps
posés par **simulation de tissu** sur des matelas arrondis ; moustiquaires, nattes, rouleaux de tissu.
Éclairage : ampoules nues et néons (lampes réelles dans la scène) + lumière du jour du ciel HDRI.

Rendus : `renders/interieur/` : `coupe.png` (façade retirée), `plan_rdc.png`, `plan_e1.png`,
`plan_e2.png` (plans d'étage vus de dessus) et 6 vues de pièces (`int_*.png`).

```bash
python build_batiment.py --view interieur --samples 64 --res 1600   # coupe, plans, pièces
python build_batiment.py --view int_salon,plan_e1                    # vues au choix
python build_batiment.py --sans-interieur --view exterieur           # façades seules (plus rapide)
```

## Utilisation dans un moteur de jeu

```bash
python build_batiment.py --view none --export-jeu export   # -> export/batiment.glb + export/batiment.fbx
```

Le GLB contient les modèles scannés avec leurs textures (fichier lourd, non versionné : le générer
avec la commande ci-dessus ou la dernière cellule du notebook Colab). Organisation du fichier :

- **Collections / nœuds par niveau** : `Niveau_0_RDC`, `Niveau_1_Etage`, `Niveau_2_Etage_terrasse`,
  `Niveau_3_Toits`, `Portes`, `Lumieres`, `Collisions`, `Environnement`.
- **Portes** (25) : un objet par vantail (`Porte_000`…), origine sur la charnière ; une rotation autour
  de l'axe vertical les ouvre. Propriétés : `angle_ouverture_deg` (sens vers l'intérieur), `niveau`.
- **Collisions** (125 boîtes simplifiées : murs avec les portes laissées libres, planchers, escaliers
  en rampes, garde-corps) : objets `COL_xxx-colonly`, reconnus directement par **Godot** ; dans Unity
  ou Unreal, s'en servir comme colliders (et ne pas les afficher).
- `jeu/portes.gd` (Godot 4) et `jeu/Portes.cs` (Unity) : ouverture des portes par le joueur.

Limite actuelle : les modèles scannés gardent leurs textures dans l'export, mais les matériaux
procéduraux du bâtiment (planches, tôles, enduits) passent en couleur unie. Prochaine étape :
cuire ces textures et alléger les toitures pour le temps réel.

## Crédits

Modèles 3D, textures et ciel HDRI : [Poly Haven](https://polyhaven.com), licence CC0 (liste exacte
dans `assets/choix.json` après téléchargement, et dans `assets.py`).

## Rendu haute qualité sur Google Colab (sans carte graphique chez soi)

[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LOSTHADY/ia_project-/blob/batiment-3d/batiment-3d/rendu_colab.ipynb)

Rendu 3D pur, sans IA générative. Le notebook `rendu_colab.ipynb` utilise la carte graphique gratuite de Colab pour :

1. télécharger les modèles, textures et ciel Poly Haven (`assets.py --res 2k`, licence CC0) ;
2. faire le rendu Cycles de toutes les vues (1024 échantillons, 3000 px) ;
3. télécharger les images et la scène `.blend` texturée dans un zip.

Dans Colab : *Exécution → Modifier le type d'exécution → GPU T4*, puis *Tout exécuter*.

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
`--out` (dossier), `--blend` (chemin du .blend), `--gpu`, `--textures DOSSIER` (par défaut
`assets/textures` s'il existe).

## Organisation du script

- **Repère** : x = façade (0 à 19,7 m), y = profondeur (0 = façade, négatif = rue), z = hauteur.
  Cotes déduites des vues (~81 px par mètre sur la vue de face).
- **Corps** : gauche x 0–6,6 · milieu x 6,6–12,1 · droite x 12,1–19,7 ; niveaux 0 / 3,2 / 6,4 m (5,8 m à gauche).
- `interieur.py` : planchers avec trémies, 3 escaliers, cloisons et portes, mobilier, lampes, collisions.
- `build_ground_floor`, `build_floor1`, `build_floor2`, `build_right_block`, `build_roofs` :
  chaque niveau est décrit par des listes d'ouvertures (position, type : `louvre`, `shutter`,
  `door`, `roll`, `bars`, `window`) faciles à corriger.
- Murs en **vraies planches** (variation de couleur par planche), garde-corps à balustres,
  tôles ondulées en **géométrie réelle**, feuille par feuille, avec une rouille différente sur chacune.
- Matériaux multicouches, couleurs mesurées sur l'image de référence : bois patiné et fendu,
  peinture écaillée sur deux couches (bleu, turquoise, jaune), taches et coulures, tôle rouillée
  (rouille concentrée sur les bords des feuilles et coulures dans la pente), enduit fissuré,
  pavés ensablés, asphalte rapiécé, plastique, toile translucide. Chaque matériau reçoit une
  couche commune de vieillissement : crasse dans les creux, poussière sur le dessus,
  arêtes usées, remontées terreuses au pied des murs.
- Imperfections : planches décalées, cassées ou manquantes, rustines, tôles cabossées
  aux coins soulevés, balustres manquants, poteaux qui penchent.
- Vie quotidienne : bidons, seaux, fûts, chaises en plastique, caisses, plantes en pot,
  sacs et jarres, câbles électriques et compteurs, pierres et gravats.
- Arbres en milliers de feuilles (visibles sur les vues 3/4 et de dessus).
- Volets entrouverts, rideaux, vitres sales, carreaux remplacés par du carton, stores froissés
  cloués en quelques points, faîtières pliées, sable accumulé au pied des murs et des bordures,
  touffes d'herbes sèches.

## Pour aller plus loin

- Remplacer les matériaux procéduraux par des textures PBR scannées (Poly Haven, ambientCG)
  sur les grandes surfaces (toits, murs bleus) : c'est le gain de réalisme le plus important.
- Rendu final : 512 échantillons ou plus, en 3000 px, sur GPU.
- Les vues de référence ne sont pas parfaitement cohérentes entre elles (ce sont des images générées) ;
  la vue de face a été prise comme référence principale.
