import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.datasets import fetch_openml
import time

# Charger CIFAR10
print("Chargement du dataset CIFAR10...")
# Alternative: utiliser keras/tensorflow
from tensorflow.keras.datasets import cifar10
(X_train, y_train), (X_test, y_test) = cifar10.load_data()

# Fusionner train et test pour la cross-validation
X = np.vstack([X_train, X_test])
y = np.vstack([y_train, y_test]).ravel()

# Réduire la taille pour accélérer les calculs (optionnel)
# Utiliser un sous-ensemble pour les tests rapides
sample_size = 10000  # Augmenter pour plus de précision
indices = np.random.choice(len(X), sample_size, replace=False)
X_sample = X[indices]
y_sample = y[indices]

# Aplatir les images (32x32x3 -> 3072)
X_flat = X_sample.reshape(X_sample.shape[0], -1)

# Normalisation
X_flat = X_flat.astype('float32') / 255.0

print(f"Forme des données: {X_flat.shape}")
print(f"Nombre de classes: {len(np.unique(y_sample))}")

# Tester différentes valeurs de K
k_values = range(1, 31, 2)  # K de 1 à 30 (impairs)
cv_scores_mean = []
cv_scores_std = []

print("\nÉvaluation des modèles KNN avec 5-fold cross-validation...")

for k in k_values:
    print(f"K = {k}...", end=" ")
    start_time = time.time()
    
    # Créer le classificateur KNN
    knn = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
    
    # Cross-validation avec 5 folds
    scores = cross_val_score(knn, X_flat, y_sample, cv=5, scoring='accuracy')
    
    cv_scores_mean.append(scores.mean())
    cv_scores_std.append(scores.std())
    
    elapsed = time.time() - start_time
    print(f"Accuracy: {scores.mean():.4f} (+/- {scores.std():.4f}) - {elapsed:.2f}s")

# Trouver le meilleur K
best_k_idx = np.argmax(cv_scores_mean)
best_k = list(k_values)[best_k_idx]
best_score = cv_scores_mean[best_k_idx]

print(f"\nMeilleur K: {best_k} avec une accuracy de {best_score:.4f}")

# Tracer la courbe
plt.figure(figsize=(12, 6))

# Courbe principale
plt.plot(k_values, cv_scores_mean, 'b-o', linewidth=2, markersize=6, label='Accuracy moyenne')

# Bande d'erreur (écart-type)
cv_scores_mean_arr = np.array(cv_scores_mean)
cv_scores_std_arr = np.array(cv_scores_std)
plt.fill_between(k_values, 
                 cv_scores_mean_arr - cv_scores_std_arr,
                 cv_scores_mean_arr + cv_scores_std_arr,
                 alpha=0.2, color='blue', label='Écart-type')

# Marquer le meilleur K
plt.plot(best_k, best_score, 'r*', markersize=15, 
         label=f'Meilleur K={best_k}')

plt.xlabel('Nombre de voisins (K)', fontsize=12)
plt.ylabel('Accuracy (5-fold CV)', fontsize=12)
plt.title('Performance du KNN sur CIFAR10 en fonction de K', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend(fontsize=10)
plt.xticks(k_values)
plt.ylim([0, max(cv_scores_mean) * 1.1])

plt.tight_layout()
plt.savefig('knn_cifar10_curve.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\nGraphique sauvegardé sous 'knn_cifar10_curve.png'")

# Afficher un tableau des résultats
print("\n" + "="*60)
print("Résultats détaillés:")
print("="*60)
print(f"{'K':<5} {'Accuracy':<12} {'Std Dev':<12}")
print("-"*60)
for k, mean, std in zip(k_values, cv_scores_mean, cv_scores_std):
    marker = " <-- MEILLEUR" if k == best_k else ""
    print(f"{k:<5} {mean:<12.4f} {std:<12.4f}{marker}")
print("="*60)
