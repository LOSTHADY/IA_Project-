#!/bin/sh
# Recale toutes les images IA du dossier, avec les réglages relevés face par face.
# Lancer depuis conserverie-3d/ :  sh textures_ia/recaler_tout.sh
cd "$(dirname "$0")" || exit 1
R="python3 recaler.py"

# halle A, halle B : boîte englobante et déplacement des ouvertures
for f in facade_sud facade_nord pignon_ouest toiture b_facade_sud b_facade_nord b_toiture; do $R $f ia_$f.png; done
# bâtiment de la cheminée : ouvertures du modèle déplacées sur la peinture
for f in r_pignon_sud r_facade_est r_toiture; do SANS_DEPLACEMENT=1 $R $f ia_$f.png; done

# pension : l'IA a ajouté le toit au-dessus des façades ; plancher d'étage ramené à 2,85 m ;
# ouvertures du modèle déplacées sur la peinture
SANS_DEPLACEMENT=1 BOITE=55,180,2115,672 COUPES_Y="520.5:418" $R p_facade_sud ia_p_facade_sud.png
SANS_DEPLACEMENT=1 BOITE=55,203,2113,685 COUPES_Y="520.5:440" $R p_facade_nord ia_p_facade_nord.png
for f in p_pignon_ouest p_pignon_est; do
  SANS_DEPLACEMENT=1 BOITE=62,168,1078,1340 EGOUT=590 COUPES_Y="688.3:880" $R $f ia_$f.png
done
SANS_DEPLACEMENT=1 BOITE=38,289,1500,735 $R p_toiture ia_p_toiture.png

# intérieur de la halle A : image étirée par morceaux pour que les fenêtres peintes tombent sur les vraies
SANS_DEPLACEMENT=1 BOITE=0,12,2172,640 \
  PAIRES_X="198.9:230;273.3:340;421.4:556;495.2:671;643.3:879;717.7:989;865.9:1206;940.3:1316;1088.4:1525;1162.2:1641;1311.0:1859;1384.7:1974" \
  COUPES_Y="358.6:149;432.3:292" $R int_mur_nord ia_int_mur_nord.png
SANS_DEPLACEMENT=1 BOITE=0,12,2172,652 \
  PAIRES_X="89.6:94;389.9:542;402.7:564;628.6:892;666.1:949;829.0:1179;911.5:1306;916.8:1314;979.2:1413;1059.6:1515;1154.8:1662;1235.2:1772" \
  COUPES_Y="348.1:69;432.7:215;559.5:390;646.9:531" $R int_mur_sud ia_int_mur_sud.png
SANS_DEPLACEMENT=1 BOITE=0,30,1536,966 EGOUT=405 PAIRES_X="598.2:557;929.5:977;730.7:720;813.5:820" \
  COUPES_Y="586.5:560;155.9:136;238.7:244" $R int_pignon_ouest ia_int_pignon_ouest.png
for f in int_sol int_sous_toiture cuve_toit; do $R $f ia_$f.png; done

# textures répétables : corps de cuve, pieux, plancher
python3 speciaux.py
