import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

epochs = [10, 25, 50, 100, 200, 500]

teacher_knn = [0.6687, 0.7034, 0.7264, 0.7140, 0.7503, 0.8753]
teacher_probe = [0.7315, 0.7593, 0.7700, 0.7751, 0.7957, 0.8887]

# Résultats de notre SimCLR à 30 époques, dans l'espace h
our_epoch = 30
our_knn = 0.7800
our_probe = 0.8110

# Graphique k-NN
plt.figure(figsize=(8, 5))
plt.plot(epochs, teacher_knn, marker="o", label="SimCLR enseignant")
plt.scatter([our_epoch], [our_knn], marker="*", s=180,
            label="Notre SimCLR (30 époques)")
plt.xscale("log")
plt.xticks(epochs, [str(e) for e in epochs])
plt.xlabel("Nombre d'époques (échelle logarithmique)")
plt.ylabel("Accuracy k-NN")
plt.title("Évolution de la qualité des représentations — k-NN")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("courbe_knn_teacher.png", dpi=180)
plt.close()

# Graphique linear probe
plt.figure(figsize=(8, 5))
plt.plot(epochs, teacher_probe, marker="o", label="SimCLR enseignant")
plt.scatter([our_epoch], [our_probe], marker="*", s=180,
            label="Notre SimCLR (30 époques)")
plt.xscale("log")
plt.xticks(epochs, [str(e) for e in epochs])
plt.xlabel("Nombre d'époques (échelle logarithmique)")
plt.ylabel("Accuracy linear probe")
plt.title("Évolution de la qualité des représentations — Linear probe")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("courbe_probe_teacher.png", dpi=180)
plt.close()

print("Graphiques créés avec succès.")
