# Conserverie abandonnée sur pilotis (Blender, Python)

Modélisation fidèle d'une ancienne conserverie au bord de l'eau, d'après :

- 4 photos du site (dossier `reference/`) : vue 3/4 en hauteur, vue de dessus, vue de face depuis l'eau et vue de face rapprochée ;
- 6 planches de détail (`reference/details/`) : halles, bâtiment de la cheminée, cuve, pension, quai et passerelles, quai effondré.

Toute la scène est générée par script (`bpy`) : aucune modélisation à la main, tout est modifiable par les cotes.

![comparaison](renders/comparaison.jpg)

## Ce qui est modélisé

| Élément | Détail (d'après les planches) |
|---|---|
| Quai | 81 m × 5 m devant, pieux équarris tous les 3,5 m, chapeaux et corbeaux boulonnés, croix de Saint-André boulonnées, longrines, platelage planche par planche, garde-corps à deux lisses ; bois gris fendu, mousse jaune-vert, bande détrempée et croûte de balanes au pied des pieux |
| Halle A (gauche) | 27,5 m × 15 m, bardage rouge à couvre-joints très écaillé (bois gris en bandes verticales, mousse au pied), fenêtres industrielles à petits carreaux (carreaux cassés, fenêtres condamnées), portes de grange coulissantes ouvertes sur le pignon ouest avec l'intérieur visible (poteaux, fermes, débris) |
| Partie effondrée | rez-de-chaussée encore debout, poteaux penchés, fermes déversées, chevrons écroulés, tôles pendantes, gravats |
| Halle B (droite) | 27 m × 15 m, même construction, lanterneau sur le toit |
| Bâtiment de la cheminée | pignon face à l'eau, grande fenêtre 3 × 2 châssis, porte basse, fenêtre de pignon, toit gris-bleu |
| Toitures | environ 1100 tôles ondulées posées feuille par feuille, chacune avec son état (du galvanisé terni à la rouille franche), coulures dans la pente, manques |
| Cuves | 3 cuves rivetées : viroles à couvre-joints et rivets, 4 ceintures rivetées, toit conique à 16 nervures, trou d'homme boulonné, trappe de visite, tuyau latéral à col de cygne, berceau en bois à croix |
| Cheminée | brique (appareil suivant le fût), socle, fût conique, couronne à bandeaux et niches sombres, échelle métallique sur pattes |
| Pension | 2 niveaux en clin blanc écaillé, 8 travées alternant portes vertes vitrées et fenêtres à petits carreaux, galeries superposées sur 7 travées, 3 souches de cheminée, pilotis à jambes de force |
| Passerelles | palées à chapeau et croix, garde-corps à deux lisses ; vers la pension, vers les deux rives |
| Quai effondré | extrémité droite : platelage cassé qui plonge dans l'eau, longrines rompues, pieux penchés, planches et poutres en vrac |
| Ruines | hangar écroulé derrière la halle B |
| Décor | estran (vase, galets, fucus, flaques, haut-fond à gauche), environ 1600 rochers, rochers et troncs scannés, eau transparente avec absorption, environ 3600 résineux, sous-bois, rive lointaine, ciel couvert HDRI |

## Méthode de mesure

1. **Échelle** : 13,2 px/m sur les vues de face et de dessus, vérifiée sur deux objets de taille connue (diamètre d'une cuve, personnage sur le quai) ; longueurs des quatre volumes recoupées sur la vue de face rapprochée et la planche des halles.
2. **Plan** : positions lues sur la vue de dessus (corrigée de son inclinaison d'environ 20°), hauteurs et ouvertures lues sur les vues de face et les planches.
3. **Caméras** : chaque vue en perspective est calée par moindres carrés sur 10 à 12 points repérés dans la photo (angles des halles, pignon, cuves, cheminée, souches de la pension). L'écart moyen entre la photo et le modèle est d'environ 5 px sur la vue rapprochée, 10 px sur la vue de face et 30 px sur la vue 3/4. Les photos ne sont pas parfaitement cohérentes entre elles (images générées) : la géométrie est donc un compromis entre les vues.
4. **Itérations** : rendu, superposition avec la photo, correction ; gros plans de contrôle de chaque élément face à sa planche.

## Textures peintes par IA (essai sur le hangar)

Le dossier `textures_ia/` permet de remplacer les matériaux procéduraux d'une face par une image peinte par une IA :

1. `python textures_ia/gabarits.py` dessine, aux cotes exactes du modèle, un gabarit orthogonal par face de la halle A
   (façade sud, façade nord, pignon ouest, toiture) et écrit `projection.json` (rectangle en pixels et coordonnées monde).
2. Le gabarit, une photo de référence et le prompt de `PROMPTS.md` sont donnés à ChatGPT, qui repeint la face.
3. `python textures_ia/recaler.py facade_sud image.png` recale l'image : repérage de la face, puis chaque fenêtre et
   porte peinte est ramenée sur l'ouverture du modèle (déformation lissée en plaque mince). Il en sort `tex_facade_sud.png`.
4. Au rendu, chaque `tex_<face>.png` présent est projeté à plat sur sa face. Ses murs, couvre-joints, vantaux et tôles
   gardent la géométrie du modèle. `SANS_IA=1` revient aux matériaux procéduraux.

## Utilisation

```bash
pip install bpy                     # Blender en module Python (3.13)
python assets.py                    # modèles, textures et ciel Poly Haven (CC0) dans assets/
python build_conserverie.py --view all --samples 32 --res 1672
python build_conserverie.py --view face --samples 8 --res 800 --out /tmp/test      # essai rapide
python build_conserverie.py --view none --blend conserverie.blend                 # scène à ouvrir dans Blender
```

Vues : `vue_3_4`, `dessus`, `face`, `face_rapprochee`, `all`. Variable `EXPO` pour l'exposition (1,5 par défaut).
Le script réutilise les outils du projet voisin `../batiment-3d/build_batiment.py`
(planches, tôles, garde-corps, matériaux) : garder les deux dossiers côte à côte.
Sur une carte graphique : `blender -b --python build_conserverie.py -- --view all --gpu --samples 512 --res 3344`.
La scène tient dans environ 5 Go de mémoire.

## Fichiers

- `build_conserverie.py` : la scène complète (relief, eau, quai, bâtiments, décor, caméras, rendu)
- `assets.py` : liste et téléchargement des ressources Poly Haven
- `reference/` : photos de référence et planches de détail
- `renders/` : rendus des quatre vues et planche de comparaison

## Crédits

Modèles, textures et ciel : [Poly Haven](https://polyhaven.com), licence CC0
(dead_tree_trunk, tree_stump, fern_02, shrub_02, grass_medium_01, coast_rocks_03/05, rock_moss_set_01/02,
wooden_barrels_01, Barrel_01, wooden_crate_02, lifebuoy, wooden_ladder_02 ; textures weathered_planks,
weathered_peeling_timber, rusty_metal_sheet, rust_coarse_01, factory_brick, brown_mud_rocks_01, low_tide_rocks,
forest_ground_04 ; ciel kloofendal_overcast_puresky).
