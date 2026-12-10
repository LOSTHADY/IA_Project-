// Unity — portes du bâtiment (batiment.glb importé avec glTFast, ou batiment.fbx).
// Attacher à la racine du bâtiment ; appuyer sur E près d'une porte pour l'ouvrir / la fermer.
// Chaque vantail « Porte_XXX » a son pivot sur la charnière. Unity étant en repère main gauche,
// l'angle de Blender est inversé.
using System.Collections;
using System.Collections.Generic;
using UnityEngine;

public class Portes : MonoBehaviour
{
    public Transform joueur;
    public float angle = -95f;          // inverser le signe si une porte s'ouvre vers l'extérieur
    public float duree = 0.6f;
    public float distanceMax = 1.8f;
    readonly Dictionary<Transform, bool> ouvertes = new Dictionary<Transform, bool>();

    void Start()
    {
        foreach (var t in GetComponentsInChildren<Transform>())
            if (t.name.StartsWith("Porte_")) ouvertes[t] = false;
    }

    void Update()
    {
        if (joueur == null || !Input.GetKeyDown(KeyCode.E)) return;
        Transform proche = null;
        float dMin = distanceMax;
        foreach (var p in ouvertes.Keys)
        {
            float d = Vector3.Distance(p.position, joueur.position);
            if (d < dMin) { dMin = d; proche = p; }
        }
        if (proche != null) StartCoroutine(Basculer(proche));
    }

    IEnumerator Basculer(Transform porte)
    {
        ouvertes[porte] = !ouvertes[porte];
        Quaternion depart = porte.localRotation;
        Quaternion fin = Quaternion.Euler(0f, ouvertes[porte] ? angle : 0f, 0f);
        for (float t = 0; t < 1f; t += Time.deltaTime / duree)
        {
            porte.localRotation = Quaternion.Slerp(depart, fin, Mathf.SmoothStep(0f, 1f, t));
            yield return null;
        }
        porte.localRotation = fin;
    }
}
