# Textures peintes par IA : halle A (le hangar)

## Mode d'emploi

Pour chaque face, envoyer à ChatGPT **dans cet ordre** :

1. le gabarit (`gabarit_xxx.png`) ;
2. la référence indiquée ;
3. le prompt ci-dessous, copié tel quel.

Demander une image de **1536 × 1024** (paysage, 3:2), puis la renvoyer telle quelle, sans recadrage.

Règles communes, déjà incluses dans chaque prompt : vue orthogonale, ouvertures aux mêmes positions, éclairage plat sans ombres, fond blanc conservé.

| Gabarit | Référence à joindre |
|---|---|
| `gabarit_facade_sud.png` | `reference/details/halles.jpg` (façade du haut) |
| `gabarit_facade_nord.png` | `reference/details/halles.jpg` |
| `gabarit_pignon_ouest.png` | `reference/details/halles.jpg` (pignon en bas à gauche) |
| `gabarit_toiture.png` | `reference/details/halles.jpg` (toit au milieu) et `reference/vue_dessus.jpg` |

---

### 1. Façade sud (côté eau)

```
The first image is an exact layout template: a strictly orthographic front elevation (no perspective) of the long south wall of an abandoned wooden cannery building, 27.5 m wide and 7 m high. Repaint ONLY the grey wall area as a photorealistic, high-detail texture that matches the second image: vertical board-and-batten siding with old red barn paint that is heavily weathered and peeling in long vertical strips, revealing silver-grey bare wood; dark water stains and drip streaks under the windows; green-yellow moss and algae along the bottom edge. Windows: old white wooden frames, dirty and partly broken glass panes with a dark interior behind. The boarded window: grey vertical planks. The double door: grey weathered planks with a Z brace.
Strict rules: keep every window, pane grid, door and the wall outline at EXACTLY the same position, size and proportions as in the template; do not add, remove, merge or move any opening. Keep the white background pure white and the same framing. Same image size (1536x1024). Flat, even, diffuse overcast light: no cast shadows, no highlights, no vignetting, no perspective, no roof, no sky, no ground, no people, no text.
```

### 2. Façade nord (arrière)

```
The first image is an exact layout template: a strictly orthographic elevation (no perspective) of the long north (back) wall of an abandoned wooden cannery building, 27.5 m wide and 7 m high, with six small multi-pane windows in a row near the top. Repaint ONLY the grey wall area as a photorealistic, high-detail texture that matches the second image: vertical board-and-batten siding with old red barn paint, heavily weathered and peeling in long vertical strips to silver-grey bare wood, dark water stains and long drip streaks, more moss and green-yellow algae along the bottom (this side faces the damp forest). Windows: old white wooden frames, dirty and broken glass panes, dark interior.
Strict rules: keep every window, pane grid and the wall outline at EXACTLY the same position, size and proportions as in the template; do not add, remove or move any opening. Keep the white background pure white and the same framing. Same image size (1536x1024). Flat, even, diffuse overcast light: no cast shadows, no highlights, no vignetting, no perspective, no roof, no sky, no ground, no text.
```

### 3. Pignon ouest (grande porte de grange)

```
The first image is an exact layout template: a strictly orthographic elevation (no perspective) of the west gable end of an abandoned wooden cannery barn, 15 m wide, 7 m to the eaves and 11.4 m to the peak. Repaint ONLY the grey wall area (rectangle plus triangle) as a photorealistic, high-detail texture that matches the second image (the gable view): vertical board-and-batten siding with old red barn paint, heavily weathered and peeling in long vertical strips to silver-grey bare wood, a horizontal trim board at eave height, dark stains and drip streaks, green-yellow moss along the bottom. The two big sliding barn door leaves on each side of the opening: grey weathered vertical planks with a diagonal Z brace and top and bottom rails, traces of red paint. The central opening stays a dark shadowed interior. The small gable window: white frame, 2x2 dirty broken panes.
Strict rules: keep the wall outline, the triangle, both door leaves, the dark opening and the small window at EXACTLY the same position, size and proportions as in the template; do not add, remove or move anything. Keep the white background pure white and the same framing. Same image size (1536x1024). Flat, even, diffuse overcast light: no cast shadows, no highlights, no vignetting, no perspective, no roof edge, no sky, no ground, no text.
```

### 4. Toiture (vue de dessus)

```
The first image is an exact layout template: a strictly top-down orthographic view (no perspective) of the corrugated metal gable roof of an abandoned cannery building, 28.5 m by 15.9 m. The black horizontal line is the ridge: the upper half slopes towards the top edge, the lower half towards the bottom edge. The thin vertical lines show the corrugated sheets (about 0.85 m wide); the corrugations run from the ridge down to the eaves (vertical in the image). Repaint ONLY the grey rectangle as a photorealistic, high-detail texture that matches the reference images: old corrugated iron sheets, mostly orange-brown rust with patches of dull grey galvanized metal, every sheet slightly different, darker rust streaks running down the slope from the ridge, overlapping sheet edges, a narrow ridge cap along the black line, a few dented or slightly lifted sheets, moss and dirt in the lower corners.
Strict rules: keep the rectangle outline and the ridge line at EXACTLY the same position; the sheet seams must stay vertical and aligned with the template; no holes, no chimneys, no extra objects. Keep the white background pure white and the same framing. Same image size (1536x1024). Flat, even, diffuse overcast light: no cast shadows, no highlights, no vignetting, no perspective, no text.
```

---

## Retour des images

Me renvoyer les 4 images générées. Pour chacune, je :

1. recale l'image sur le gabarit en repérant le contour de la face (si l'IA a décalé ou mis à l'échelle) ;
2. la projette sur la face d'après `projection.json`, qui donne le rectangle en pixels et les coordonnées monde ;
3. tire de l'image un relief léger (luminance) et une rugosité ;
4. garde la géométrie du modèle : vraies fenêtres, couvre-joints, tôles ondulées.
