# Godot 4 — portes du bâtiment (batiment.glb).
# Attacher ce script au nœud racine de la scène importée.
# Chaque vantail s'appelle « Porte_XXX » et a son origine sur la charnière :
# il suffit de le faire tourner autour de l'axe Y.
extends Node3D

const ANGLE_DEG := 95.0      # sens vers l'intérieur : voir la métadonnée angle_ouverture_deg
const DUREE := 0.6
const DISTANCE_MAX := 1.8

var portes: Array[Node3D] = []
var ouvertes := {}

func _ready() -> void:
	for n in find_children("Porte_*", "Node3D", true, false):
		portes.append(n)
		ouvertes[n] = false

func basculer(porte: Node3D) -> void:
	var angle := ANGLE_DEG
	var extras = porte.get_meta("extras", {})
	if extras is Dictionary and extras.has("angle_ouverture_deg"):
		angle = float(extras["angle_ouverture_deg"])
	ouvertes[porte] = not ouvertes[porte]
	var cible := deg_to_rad(angle) if ouvertes[porte] else 0.0
	var t := create_tween()
	t.tween_property(porte, "rotation:y", cible, DUREE).set_trans(Tween.TRANS_SINE)

# À appeler depuis le joueur (touche « interagir ») avec sa position globale.
func ouvrir_porte_proche(position_joueur: Vector3) -> void:
	var meilleure: Node3D = null
	var d_min := DISTANCE_MAX
	for p in portes:
		var d := p.global_position.distance_to(position_joueur)
		if d < d_min:
			d_min = d
			meilleure = p
	if meilleure:
		basculer(meilleure)
