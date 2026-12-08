"""Lab 11 : dataset 2D de notes, statistiques par axe, filtres, hstack/vstack."""

import numpy as np


# ---------------------------------------------------------------
# Bloc 1 : construire le dataset
# Objectif : une ligne par étudiant, une colonne par épreuve.
# ---------------------------------------------------------------
print("=== 1. Dataset ===")
noms = np.array(["Alice", "Mohamed", "Sara", "Youssef", "Lina", "Karim"])
epreuves = np.array(["Maths", "Python", "Physique"])

notes = np.array([
    [15, 17, 14],   # Alice
    [9, 12, 11],    # Mohamed
    [7, 10, 8],     # Sara
    [12, 13, 12],   # Youssef
    [19, 18, 16],   # Lina
    [10, 8, 13],    # Karim
], dtype=float)

print("shape :", notes.shape, "| ndim :", notes.ndim, "| dtype :", notes.dtype)
print(notes)


# ---------------------------------------------------------------
# Bloc 2 : statistiques globales et par axe
# Objectif : axis=0 -> une valeur par épreuve ; axis=1 -> une par étudiant.
# ---------------------------------------------------------------
print("\n=== 2. Statistiques ===")
moyenne_globale = notes.mean()
moyennes_epreuves = notes.mean(axis=0)      # shape (3,)
moyennes_etudiants = notes.mean(axis=1)     # shape (6,)

print("Moyenne globale        :", round(moyenne_globale, 2))
print("notes.mean(axis=0)     :", np.round(moyennes_epreuves, 2),
      "-> shape", moyennes_epreuves.shape)
print("notes.mean(axis=1)     :", np.round(moyennes_etudiants, 2),
      "-> shape", moyennes_etudiants.shape)
print("Min / max globaux      :", notes.min(), "/", notes.max())
print("Écart-type par épreuve :", np.round(notes.std(axis=0), 2))


# ---------------------------------------------------------------
# Bloc 3 : top performers et épreuves critiques
# Objectif : repérer les meilleurs étudiants et les épreuves les plus faibles.
# ---------------------------------------------------------------
print("\n=== 3. Top performers et épreuves critiques ===")

# Étudiants au-dessus de la moyenne globale
au_dessus = noms[moyennes_etudiants > moyenne_globale]
print("Moyenne > moyenne globale :", au_dessus)

# Classement décroissant avec argsort
ordre = np.argsort(moyennes_etudiants)[::-1]
print("Classement :")
for rang, i in enumerate(ordre, start=1):
    print(f"  {rang}. {noms[i]:<8} {moyennes_etudiants[i]:.2f}")

top3 = noms[ordre[:3]]
print("Top 3 :", top3)

# Épreuve critique = moyenne la plus basse
i_critique = np.argmin(moyennes_epreuves)
print("Épreuve la plus faible :", epreuves[i_critique],
      f"({moyennes_epreuves[i_critique]:.2f})")


# ---------------------------------------------------------------
# Bloc 4 : filtres conditionnels (critères métiers)
# Objectif : sélectionner des lignes avec des masques booléens.
# ---------------------------------------------------------------
print("\n=== 4. Filtres ===")

# Au moins une note < 10 : any(axis=1) -> un booléen par étudiant
masque_faible = (notes < 10).any(axis=1)
print("Au moins une note < 10 :", noms[masque_faible])

# Toutes les notes >= 10 : all(axis=1)
masque_valide = (notes >= 10).all(axis=1)
print("Toutes les notes >= 10 :", noms[masque_valide])

# Critère combiné : moyenne >= 12 ET aucune note < 10
masque_solide = (moyennes_etudiants >= 12) & ~masque_faible
print("Moyenne >= 12 et aucune note < 10 :", noms[masque_solide])

# Nombre d'étudiants en difficulté par épreuve
compte_faibles = (notes < 10).sum(axis=0).tolist()
print("Notes < 10 par épreuve :", dict(zip(epreuves.tolist(), compte_faibles)))

# Sous-tableau des lignes filtrées
print("Notes des étudiants en difficulté :\n", notes[masque_faible])


# ---------------------------------------------------------------
# Bloc 5 : ajouter une colonne avec np.hstack
# Objectif : enrichir le tableau avec une nouvelle épreuve fictive.
# ---------------------------------------------------------------
print("\n=== 5. hstack : nouvelle épreuve ===")
rng = np.random.default_rng(seed=42)    # graine fixe : résultats reproductibles
nouvelle_epreuve = rng.integers(8, 20, size=(notes.shape[0], 1)).astype(float)
print("nouvelle_epreuve shape :", nouvelle_epreuve.shape)   # (6, 1) obligatoire

notes2 = np.hstack([notes, nouvelle_epreuve])
epreuves2 = np.append(epreuves, "Anglais")
print("notes2 shape :", notes2.shape)
print(notes2)

# Colonne dérivée : moyenne de chaque étudiant (reshape en colonne (n, 1))
col_moyenne = notes2.mean(axis=1).reshape(-1, 1)
notes3 = np.hstack([notes2, col_moyenne])
print("Avec colonne moyenne :\n", np.round(notes3, 2))

# Oubli classique : un vecteur 1D (n,) ne s'empile pas avec hstack sur du 2D
try:
    np.hstack([notes, nouvelle_epreuve.ravel()])
except ValueError as erreur:
    print("hstack avec un vecteur 1D -> ValueError :", erreur)


# ---------------------------------------------------------------
# Bloc 6 : ajouter une ligne avec np.vstack
# Objectif : ajouter un étudiant, ou une ligne dérivée (moyennes par épreuve).
# ---------------------------------------------------------------
print("\n=== 6. vstack ===")
nouvel_etudiant = np.array([[13, 14, 15, 12]], dtype=float)   # shape (1, 4)
notes4 = np.vstack([notes2, nouvel_etudiant])
noms4 = np.append(noms, "Nadia")
print("Avec Nadia, shape :", notes4.shape)

ligne_moyennes = notes2.mean(axis=0)
tableau_final = np.vstack([notes2, ligne_moyennes])
print("Avec ligne des moyennes :\n", np.round(tableau_final, 2))

# Affichage lisible avec les en-têtes
print("\nTableau final :")
print(f"{'':<10}" + "".join(f"{e:>10}" for e in epreuves2))
for nom, ligne in zip(np.append(noms, "Moyenne"), tableau_final):
    print(f"{nom:<10}" + "".join(f"{v:>10.2f}" for v in ligne))
