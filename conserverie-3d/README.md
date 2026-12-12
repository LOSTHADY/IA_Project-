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

## Textures peintes par IA

Toutes les surfaces visibles sont peintes par ChatGPT à partir de gabarits aux cotes du modèle :
halles A et B, bâtiment de la cheminée, pension, cuves, pieux, plancher du quai et intérieur de la halle A
(murs, pignon, plancher, dessous du toit). Le dossier `textures_ia/` contient la chaîne complète :

1. `python textures_ia/gabarits.py` dessine un gabarit orthogonal par face et écrit `projection.json`
   (rectangle en pixels, coordonnées monde, ouvertures).
2. Le gabarit, une photo de référence et un prompt sont donnés à ChatGPT, qui repeint la face (`ia_<face>.png`).
3. `python textures_ia/recaler.py <face> textures_ia/ia_<face>.png` recale l'image et écrit `tex_<face>.png`.
   Par défaut, la face est repérée par sa boîte englobante et chaque fenêtre peinte est découpée puis recollée sur
   l'ouverture du modèle. Variables utiles quand l'IA a pris des libertés :
   - `BOITE=x0,y0,x1,y1` : la face dans l'image IA (quand un toit, un plancher ou des chevrons l'entourent) ;
   - `EGOUT=y` : hauteur de l'égout dans l'image IA (pignons), recalée sur celle du gabarit ;
   - `COUPES_Y="gab:ia;…"` et `PAIRES_X="gab:ia;…"` : hauteurs et abscisses à faire correspondre
     (plancher d'étage, bords des fenêtres) par un étirement par morceaux, sans découpe ;
   - `SANS_DEPLACEMENT=1` : ne déplace aucune ouverture.
4. `python textures_ia/speciaux.py` prépare les textures répétables : corps de cuve (12 tôles égales, raccord
   invisible, trappe face à l'eau), pieux (ligne d'eau ramenée au niveau 0) et plancher (sans couture).
5. Au rendu, chaque `tex_<face>.png` présent est projeté en coordonnées monde : à plat sur les façades et les toits,
   des deux côtés d'un mur selon sa normale (extérieur ou intérieur), en cylindre sur les cuves et en motif répété
   sur les pieux et le plancher. `SANS_IA=1` revient aux matériaux procéduraux.

Quand l'IA a dessiné les ouvertures nettement plus grandes ou ailleurs (bâtiment de la cheminée, pension),
ce sont les portes et fenêtres du modèle qui ont été déplacées sur la peinture : bois et dessin coïncident
sans retouche de l'image. Les ouvertures de la pension dans `gabarits.py` sont donc celles d'avant ce recalage.

## Intérieurs, épaisseur des murs, effondrement

- murs épais (0,18 m) : parement intérieur jointif aux planches légèrement décalées, ossature visible à l'intérieur
  (poteaux tous les 2,9 m environ, lisse à mi-hauteur, sablière basse, écharpes), fermes et pannes sous les toits des
  halles A et B, tableaux autour des portes et fenêtres, trumeaux entre fenêtres
  voisines, poteaux d'angle, lisse haute, sablière biaise sous la tôle (plus de jour en haut des murs) ; triangles des
  pignons calés sous la tôle, avec planches de rive. Un balayage par rayons des murs doublés est passé de 3 749 points
  de jour à 6 (bords de fenêtres) ;
- bardage intérieur répétable (`tex_int_planches.png`, tiré du mur intérieur peint) pour B, la cheminée, la
  partie effondrée et la pension ; dessous du toit de B peint comme celui de A ;
- partie C : murs et toit entiers, sauf un trou de 4,4 m dans le toit ; une ferme a son arbalétrier sud rompu, le
  faîtage est cassé au-dessus du trou (son morceau du milieu est tombé côté nord), une panne pend, une autre est
  tombée, les tôles sont au sol de part et d'autre de la voie.

## Parcours de jeu (coupe A)

Le jeu est en 2.5D sur un seul plan : `PLAN_Y` = 12,55 m, l'axe des halles, sous le faîtage (objet vide
`PLAN_DE_JEU`). Coupe annotée du modèle dans ce plan : `level/coupe_plan_de_jeu.jpg`.

- véhicules (voiture, 4x4, moto, quad), d'ouest en est au niveau du quai (+7,5 m) : pont sur chevalets (à plat,
  4,4 m de large, culée en caisson), grande porte de 4 × 4,8 m, halles A, C et B d'un seul volume, baie de 4 × 4 m
  dans la cloison de la chaufferie, porte coulissante de 4 × 2,8 m, cale de halage à 15 % jusqu'au banc de sable
  (+1 m) ;
- verticalité : porche sur la grande porte (+5,4 m) avec une échelle de bois depuis le quai et une échelle de fer
  jusqu'au faîtage ; toits des halles (on marche sur le faîtage, +11,4 m) ; trou du toit avec une échelle clouée sur la
  ferme rompue (du sol au faîtage) ; auvent sur la porte est (+3,1 m, on y saute) et échelle à crinoline jusqu'au toit
  de la chaufferie ; deux trappes de visite et une passerelle sous le quai (+4 m), plus une échelle vers la plage ;
- toutes les échelles sont de profil (barreaux le long de y, contre des parois perpendiculaires à la caméra), jamais
  face à la caméra ; elles sont dans le plan et doivent être traversables par les véhicules dans le moteur ;
- bande de ±1,9 m autour du plan gardée libre au ras des planchers (débris, établi, tôles tombées rangés de côté) ;
  `level/controle_plan.py` le vérifie (et rend la coupe) ;
- les trappes sont de vrais trous de 0,9 m dans le quai, sur le trajet des véhicules : leur mettre un collider
  « véhicules seulement » dans le moteur.

## Utilisation

```bash
pip install bpy                     # Blender en module Python (3.13)
python assets.py                    # modèles, textures et ciel Poly Haven (CC0) dans assets/
python build_conserverie.py --view all --samples 32 --res 1672
python build_conserverie.py --view face --samples 8 --res 800 --out /tmp/test      # essai rapide
python build_conserverie.py --view none --blend conserverie_scene_complete.blend                 # scène complète
SANS_DECOR=1 python build_conserverie.py --view none --blend conserverie_seule.blend            # conserverie seule
```

Le `.blend` est autonome (images empaquetées, fichier compressé) et s'ouvre avec les réglages des rendus.
Tout est rattaché à l'objet vide `CONSERVERIE` : pour placer la conserverie dans une autre carte, on déplace,
tourne ou met à l'échelle cet objet, et les textures suivent (les matériaux lisent leurs coordonnées dans son repère).
`SANS_DECOR=1` retire le relief, l'eau, la rive et la forêt. Pour mettre à jour, il suffit de relancer la commande.
Pour un moteur de jeu, `JEU=1` produit une version où chaque surface a de vraies UV et un matériau standard à une
seule image de couleur (export glTF/FBX propre) :

```bash
JEU=1 SANS_DECOR=1 python build_conserverie.py --view none --blend conserverie_jeu.blend
```

`LEGER=1` allège encore la géométrie pour le temps réel (tôles à 4 points par onde et une rangée tous les 0,6 m,
sans épaisseur ; croûtes de balanes plus clairsemées) : environ 1,6 million de triangles au lieu de 15.

- façades, toits, cuves, pieux, plancher et intérieurs peints : UV calculées comme les projections du rendu ;
  les tôles à dessous peint sont doublées (une face par côté) ;
- bois, tôles, peintures, fer… : couleur procédurale cuite en tuiles de 3 m, projection cubique à l'échelle réelle ;
- vitres translucides ; aucune carte de relief ni de rugosité, pour qu'aucun outil d'import ne les prenne pour la
  couleur. Vérifié par un export glTF : 45 matériaux, tous avec une texture de couleur, toutes les primitives avec UV ;
  le repère `PLAN_DE_JEU` est exporté comme un nœud vide.

Vues : `vue_3_4`, `dessus`, `face`, `face_rapprochee`, `interieur` (halle A, exposition réglée automatiquement), `all`. `--res 0` : taille des photos de référence. Variable `EXPO` pour l'exposition (1,5 par défaut).
Le script réutilise les outils du projet voisin `../batiment-3d/build_batiment.py`
(planches, tôles, garde-corps, matériaux) : garder les deux dossiers côte à côte.
Sur une carte graphique : `blender -b --python build_conserverie.py -- --view all --gpu --samples 512 --res 3344`.
La scène tient dans environ 5 Go de mémoire.

## Fichiers

- `build_conserverie.py` : la scène complète (relief, eau, quai, bâtiments, décor, caméras, rendu)
- `assets.py` : liste et téléchargement des ressources Poly Haven
- `level/` : croquis et coupes du niveau, contrôle du plan de jeu (`controle_plan.py`) et coupe annotée
- `reference/` : photos de référence et planches de détail
- `renders/` : rendus des quatre vues entièrement texturés et planche de comparaison ; `renders/procedural/` : premiers rendus aux matériaux procéduraux

## Crédits

Modèles, textures et ciel : [Poly Haven](https://polyhaven.com), licence CC0
(dead_tree_trunk, tree_stump, fern_02, shrub_02, grass_medium_01, coast_rocks_03/05, rock_moss_set_01/02,
wooden_barrels_01, Barrel_01, wooden_crate_02, lifebuoy, wooden_ladder_02 ; textures weathered_planks,
weathered_peeling_timber, rusty_metal_sheet, rust_coarse_01, factory_brick, brown_mud_rocks_01, low_tide_rocks,
forest_ground_04 ; ciel kloofendal_overcast_puresky).
