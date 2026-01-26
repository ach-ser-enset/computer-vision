# Mini-Projet Computer Vision : Détection d'Objets
**Auteur** : Achraf SERHANI
**Sujet** : Détection d'objets en temps réel avec Deep Learning

---

## Table des matières
1. [Introduction](#introduction)
2. [Principes de la Détection d'Objets](#principes)
3. [Architectures Principales](#architectures)
   - [YOLO (You Only Look Once)](#yolo)
   - [SSD (Single Shot MultiBox Detector)](#ssd)
   - [Faster R-CNN](#faster-rcnn)
   - [RetinaNet](#retinanet)
   - [YOLOv5](#yolov5)
4. [Comparaison des Architectures](#comparaison)
5. [Applications Pratiques](#applications)
6. [Exemple d'Implémentation](#exemple)
7. [Conclusion](#conclusion)
8. [Références](#references)

---

## 1. Introduction {#introduction}

La **détection d'objets** est une tâche fondamentale en Computer Vision qui consiste à identifier et localiser des objets dans une image ou une vidéo. Contrairement à la classification d'images qui répond à la question "Qu'est-ce qu'il y a dans l'image ?", la détection d'objets répond à :
- **Quoi** : Quelle classe d'objet ?
- **Où** : À quelle position dans l'image ?
- **Combien** : Combien d'instances de chaque classe ?

### Fonctions attendues d'un système de détection d'objets :
1. **Localisation** : Déterminer les coordonnées des boîtes englobantes (bounding boxes)
2. **Classification** : Identifier la classe de chaque objet détecté
3. **Confiance** : Fournir un score de confiance pour chaque détection
4. **Temps réel** : Traiter les images rapidement (important pour les applications vidéo)
5. **Multi-échelles** : Détecter des objets de différentes tailles

---

## 2. Principes de la Détection d'Objets {#principes}

### 2.1 Représentation d'une détection
Une détection d'objet est représentée par :
```
Détection = {
    Classe: "voiture",
    Confiance: 0.95,
    BoundingBox: (x, y, width, height)
}
```

### 2.2 Approches principales

#### **Approche à deux étapes (Two-Stage Detectors)**
1. **Génération de régions** : Proposer des régions susceptibles de contenir des objets
2. **Classification et régression** : Classifier et affiner les boîtes englobantes

**Exemples** : R-CNN, Fast R-CNN, Faster R-CNN

**Avantages** : Haute précision  
**Inconvénients** : Plus lent

#### **Approche à une étape (One-Stage Detectors)**
Détection directe sans génération de régions préalable

**Exemples** : YOLO, SSD, RetinaNet

**Avantages** : Très rapide (temps réel)  
**Inconvénients** : Précision légèrement inférieure (s'améliore avec les nouvelles versions)

### 2.3 Métriques d'évaluation

- **IoU (Intersection over Union)** : Mesure le chevauchement entre la boîte prédite et la vraie boîte
  ```
  IoU = Aire(Intersection) / Aire(Union)
  ```

- **mAP (mean Average Precision)** : Métrique principale pour évaluer la performance
  ```
  mAP = moyenne des AP pour toutes les classes
  ```

- **FPS (Frames Per Second)** : Mesure la vitesse de traitement

---

## 3. Architectures Principales {#architectures}

### 3.1 YOLO (You Only Look Once) {#yolo}

![YOLO Concept](https://via.placeholder.com/800x300?text=YOLO+Architecture)

#### **Principe**
YOLO révolutionne la détection d'objets en la formulant comme un **problème de régression unique**. L'image est divisée en une grille S×S, et chaque cellule prédit :
- B boîtes englobantes avec leurs coordonnées (x, y, w, h)
- Un score de confiance pour chaque boîte
- C probabilités de classe

#### **Architecture**
```
Input (448×448×3)
    ↓
24 Couches Convolutionnelles (extraction de features)
    ↓
2 Couches Fully Connected
    ↓
Output Tensor (S×S×(B*5 + C))
```

**Exemple** : Pour une grille 7×7, 2 boîtes par cellule, et 20 classes :
- Output : 7×7×30 tensor

#### **Fonction de perte**
```
Loss = λ_coord × Loss_localisation + Loss_confiance + Loss_classification
```

#### **Avantages**
- ✅ **Ultra-rapide** : 45 FPS (version standard), 155 FPS (Fast YOLO)
- ✅ Raisonnement global sur l'image entière
- ✅ Apprentissage end-to-end
- ✅ Moins de fausses détections en arrière-plan

#### **Limitations**
- ❌ Difficulté avec les petits objets groupés
- ❌ Précision inférieure aux méthodes à deux étapes

---

### 3.2 SSD (Single Shot MultiBox Detector) {#ssd}

![SSD Architecture](https://via.placeholder.com/800x300?text=SSD+Multi-Scale+Detection)

#### **Principe**
SSD améliore YOLO en effectuant des **prédictions à plusieurs échelles** en utilisant plusieurs couches de feature maps de tailles différentes.

#### **Architecture**
```
Input (300×300×3)
    ↓
VGG-16 Base Network (jusqu'à Conv4_3)
    ↓
Feature Maps de différentes tailles:
    - 38×38 (détection petits objets)
    - 19×19
    - 10×10
    - 5×5
    - 3×3
    - 1×1 (détection grands objets)
    ↓
Prédictions pour chaque feature map
    ↓
NMS (Non-Maximum Suppression)
```

#### **Default Boxes (Anchor Boxes)**
SSD utilise des boîtes par défaut de différentes tailles et ratios d'aspect à chaque emplacement de la feature map.

**Exemple** :
- 4 boîtes par emplacement sur les grandes feature maps
- 6 boîtes par emplacement sur les petites feature maps

#### **Fonction de perte**
```
Loss = (Loss_conf + α × Loss_loc) / N
```
où N est le nombre de boîtes correspondantes

#### **Avantages**
- ✅ **Multi-échelles** : Meilleure détection d'objets de tailles variées
- ✅ Rapide : 59 FPS (SSD300), 22 FPS (SSD512)
- ✅ Équilibre entre vitesse et précision
- ✅ Moins de calculs que Faster R-CNN

#### **Limitations**
- ❌ Performances moyennes sur les petits objets
- ❌ Nécessite un réglage fin des hyperparamètres

---

### 3.3 Faster R-CNN {#faster-rcnn}

![Faster R-CNN](https://via.placeholder.com/800x300?text=Faster+R-CNN+Pipeline)

#### **Principe**
Faster R-CNN est une approche à **deux étapes** qui utilise un **Region Proposal Network (RPN)** pour générer des propositions de régions, puis classifie et affine ces régions.

#### **Architecture**
```
Input Image
    ↓
CNN Backbone (ResNet, VGG)
    ↓
Feature Maps
    ├─→ RPN (Region Proposal Network)
    │       ↓
    │   Region Proposals (~2000 régions)
    │       ↓
    └─→ RoI Pooling
            ↓
        FC Layers
            ↓
        Classification + Bounding Box Regression
```

#### **Region Proposal Network (RPN)**
Le RPN est un réseau entièrement convolutionnel qui prédit :
- **Objectness Score** : Probabilité qu'une région contienne un objet
- **Bounding Box Adjustments** : Raffinements des positions

**Anchor Boxes** : À chaque position de la feature map, le RPN considère k anchor boxes (typiquement 9 : 3 échelles × 3 ratios d'aspect)

#### **Pipeline détaillé**
1. **Extraction de features** : CNN backbone génère une feature map
2. **RPN** : Génère ~2000 region proposals
3. **RoI Pooling** : Convertit chaque region proposal en feature vector de taille fixe
4. **Classification** : FC layers classifient l'objet et affinent la boîte

#### **Fonction de perte**
```
Loss_total = Loss_RPN + Loss_classification + Loss_bbox_regression

Loss_RPN = Loss_cls(objectness) + λ × Loss_bbox(proposals)
```

#### **Avantages**
- ✅ **Haute précision** : mAP supérieure aux one-stage detectors
- ✅ RPN partagé avec le réseau de détection
- ✅ End-to-end training
- ✅ Excellentes performances sur COCO et PASCAL VOC

#### **Limitations**
- ❌ **Lent** : ~7 FPS (pas de temps réel)
- ❌ Complexité de l'architecture
- ❌ Coûteux en mémoire

---

### 3.4 RetinaNet {#retinanet}

![RetinaNet](https://via.placeholder.com/800x300?text=RetinaNet+with+FPN)

#### **Principe**
RetinaNet est un one-stage detector qui résout le problème du **déséquilibre de classes** grâce à la **Focal Loss**. Il utilise aussi une **Feature Pyramid Network (FPN)** pour les détections multi-échelles.

#### **Architecture**
```
Input Image
    ↓
ResNet Backbone
    ↓
FPN (Feature Pyramid Network)
    ├─→ P3 (haute résolution, petits objets)
    ├─→ P4
    ├─→ P5
    ├─→ P6
    └─→ P7 (basse résolution, grands objets)
        ↓
    Classification Subnet (4 conv layers)
    Regression Subnet (4 conv layers)
        ↓
    Predictions
```

#### **Focal Loss : Innovation majeure**

**Problème** : Dans la détection d'objets, il y a un déséquilibre massif entre :
- Examples négatifs faciles (arrière-plan) : ~99%
- Examples positifs (objets) : ~1%

**Solution** : Focal Loss réduit le poids des exemples faciles bien classifiés

```
FL(p_t) = -α_t × (1 - p_t)^γ × log(p_t)
```

où :
- p_t : probabilité prédite pour la vraie classe
- γ : facteur de modulation (typiquement 2)
- α_t : facteur de pondération

**Effet** :
- Si p_t → 1 (exemple facile) : (1-p_t)^γ → 0, donc perte ≈ 0
- Si p_t → 0 (exemple difficile) : (1-p_t)^γ → 1, donc perte élevée

#### **Feature Pyramid Network (FPN)**
Crée une pyramide de features multi-échelles avec :
- **Connexions top-down** : Informations sémantiques des couches profondes
- **Connexions latérales** : Informations de localisation des couches superficielles

#### **Avantages**
- ✅ **Précision de Faster R-CNN avec vitesse de YOLO**
- ✅ Focal Loss résout le déséquilibre de classes
- ✅ Excellentes performances sur petits objets
- ✅ État de l'art sur COCO (à sa sortie)

#### **Limitations**
- ❌ Plus lent que YOLO
- ❌ Complexité accrue par rapport à SSD

---

### 3.5 YOLOv5 {#yolov5}

![YOLOv5](https://via.placeholder.com/800x300?text=YOLOv5+Modern+Architecture)

#### **Principe**
YOLOv5 est une évolution majeure de YOLO, combinant :
- Rapidité légendaire de YOLO
- Précision des architectures modernes
- Facilité d'utilisation et de déploiement

#### **Architecture CSPDarknet53**
```
Input Image
    ↓
Focus Layer (découpage en patches)
    ↓
CSP Backbone (Cross Stage Partial)
    ├─→ CSP1
    ├─→ CSP2
    └─→ CSP3
        ↓
PANet Neck (Path Aggregation Network)
    ↓
YOLO Detection Head (3 échelles)
    ├─→ Small objects (52×52)
    ├─→ Medium objects (26×26)
    └─→ Large objects (13×13)
```

#### **Innovations clés**

**1. CSP (Cross Stage Partial) Connections**
- Réduit les calculs tout en maintenant la précision
- Améliore le gradient flow

**2. PANet (Path Aggregation Network)**
- Amélioration du FPN
- Meilleure propagation de l'information entre les échelles

**3. Mosaic Data Augmentation**
- Combine 4 images en une seule pour l'entraînement
- Améliore la détection de petits objets
- Réduit le besoin de grandes batches

**4. Auto-Learning Bounding Box Anchors**
- Calcul automatique des anchors optimales pour le dataset

**5. Focus Layer**
- Découpe l'image en patches pour réduire la résolution sans perte d'information

#### **Variantes**
| Modèle | Taille | Paramètres | Vitesse (FPS) | mAP |
|--------|--------|------------|---------------|-----|
| YOLOv5n | Nano | 1.9M | ~140 | ~28% |
| YOLOv5s | Small | 7.2M | ~120 | ~37% |
| YOLOv5m | Medium | 21.2M | ~80 | ~45% |
| YOLOv5l | Large | 46.5M | ~50 | ~49% |
| YOLOv5x | XLarge | 86.7M | ~35 | ~50% |

#### **Fonction de perte**
```
Loss_total = λ_box × Loss_bbox + λ_obj × Loss_objectness + λ_cls × Loss_classification

Loss_bbox = CIoU Loss (Complete IoU)
Loss_objectness = BCE Loss
Loss_classification = BCE Loss
```

**CIoU Loss** : Amélioration de l'IoU qui considère :
- Distance entre centres
- Ratio d'aspect
- Chevauchement

#### **Avantages**
- ✅ **Excellent équilibre vitesse/précision**
- ✅ Facilité de déploiement (PyTorch, ONNX, TensorRT, CoreML)
- ✅ Documentation et communauté excellentes
- ✅ Support natif de l'entraînement sur datasets personnalisés
- ✅ AutoAnchor, AutoBatch, AutoLearningRate
- ✅ Export facile vers mobile et edge devices

#### **Limitations**
- ❌ Débat sur la version "officielle" (controverse YOLOv5 vs YOLOv4)
- ❌ Moins de précision que les modèles state-of-the-art récents (mais beaucoup plus rapide)

---

## 4. Comparaison des Architectures {#comparaison}

### 4.1 Tableau comparatif

| Architecture | Année | Type | Vitesse (FPS) | mAP (COCO) | Cas d'usage idéal |
|-------------|-------|------|---------------|------------|-------------------|
| **YOLO** | 2016 | One-stage | 45-155 | ~63% | Temps réel, simplicité |
| **SSD** | 2016 | One-stage | 22-59 | ~76% | Équilibre vitesse/précision |
| **Faster R-CNN** | 2015 | Two-stage | ~7 | ~73% | Haute précision requise |
| **RetinaNet** | 2017 | One-stage | ~15 | ~39.1% | Petits objets, précision |
| **YOLOv5** | 2020 | One-stage | 35-140 | ~50% | Production, déploiement facile |

### 4.2 Critères de choix

#### **Choisir YOLO/YOLOv5 si :**
- Besoin de **temps réel** absolu
- Déploiement sur **edge devices** (Jetson, Raspberry Pi)
- Simplicité d'implémentation et maintenance
- Applications : Surveillance temps réel, robotique

#### **Choisir SSD si :**
- Équilibre entre vitesse et précision
- Multi-échelles importantes
- Applications : Détection sur mobile, systèmes embarqués

#### **Choisir Faster R-CNN si :**
- **Précision maximale** requise
- Temps de traitement non critique
- Dataset complexe avec objets difficiles
- Applications : Analyse médicale, contrôle qualité industriel

#### **Choisir RetinaNet si :**
- Détection de **petits objets** cruciale
- Dataset avec déséquilibre de classes
- Besoin de précision avec one-stage
- Applications : Imagerie satellite, détection de défauts

### 4.3 Évolution temporelle

```
2012: AlexNet (classification)
2014: R-CNN → Début de la détection moderne
2015: Fast R-CNN, Faster R-CNN → Two-stage peak
2016: YOLO, SSD → Révolution one-stage
2017: RetinaNet → Focal Loss innovation
2018-2019: YOLOv3, YOLOv4 → Amélioration continue
2020: YOLOv5 → Production-ready
2021-2023: YOLOX, YOLOv6, YOLOv7, YOLOv8 → État de l'art actuel
```

---

## 5. Applications Pratiques {#applications}

### 5.1 Véhicules Autonomes 🚗

#### **Contexte**
Les véhicules autonomes doivent détecter en temps réel :
- Autres véhicules
- Piétons
- Cyclistes
- Panneaux de signalisation
- Feux de circulation
- Obstacles

#### **Architecture recommandée**
- **YOLOv5/YOLOv7** pour la détection temps réel
- **Fusion avec LiDAR** pour la profondeur

#### **Pipeline**
```
Caméras multiples (360°)
    ↓
Preprocessing & Synchronisation
    ↓
YOLOv5 Detection (60+ FPS)
    ↓
Tracking (DeepSORT, ByteTrack)
    ↓
Fusion avec LiDAR & Radar
    ↓
Prise de décision
```

#### **Défis spécifiques**
- Conditions météo variées (pluie, brouillard, nuit)
- Occultations partielles
- Latence minimale (<100ms)
- Fiabilité extrême requise

#### **Exemple de système**
- **Tesla Autopilot** : Réseau multi-tâches custom
- **Waymo** : Fusion LiDAR + caméras
- **Mobileye** : SSD modifié

---

### 5.2 Surveillance Vidéo 📹

#### **Contexte**
Analyse automatique de flux vidéo pour :
- Détection d'intrusion
- Comptage de personnes
- Détection de comportements anormaux
- Analyse de trafic

#### **Architecture recommandée**
- **YOLOv5s** pour les systèmes multi-caméras
- **RetinaNet** pour la détection de petits objets

#### **Système type**
```
N caméras IP
    ↓
Serveur central (GPU)
    ↓
YOLOv5 Inference (parallel)
    ↓
Object Tracking
    ↓
Event Detection & Alerting
    ↓
Dashboard & Storage
```

#### **Optimisations**
- Détection sur keyframes uniquement
- Tracking entre les frames
- Zones d'intérêt (ROI) prioritaires
- Résolution adaptative

#### **Exemple d'application**
```python
# Pseudocode - Surveillance multi-caméras
for camera in cameras:
    frame = camera.get_frame()
    detections = yolov5.detect(frame, conf=0.5)
    
    for detection in detections:
        if detection.class == "person" and in_restricted_area(detection):
            trigger_alert(camera.id, detection)
        
    tracked_objects = tracker.update(detections)
    count_people(tracked_objects)
```

---

### 5.3 Agriculture de Précision 🌾

#### **Contexte**
Optimisation de l'agriculture grâce à :
- Détection de maladies des plantes
- Comptage de fruits/légumes
- Détection de mauvaises herbes
- Surveillance de bétail

#### **Architecture recommandée**
- **YOLOv5** pour drones
- **Faster R-CNN** pour analyse détaillée

#### **Cas d'usage : Drone agricole**
```
Drone avec caméra RGB + multispectrale
    ↓
Capture d'images haute résolution
    ↓
YOLOv5 Detection
    ├─→ Fruits mûrs vs non mûrs
    ├─→ Maladies foliaires
    └─→ Zones de stress hydrique
        ↓
Cartographie GPS
    ↓
Intervention ciblée (pesticides, irrigation)
```

#### **Avantages**
- Réduction de 30-50% des pesticides
- Optimisation de l'irrigation
- Prédiction de rendement
- Détection précoce de maladies

#### **Exemple : Détection de tomates**
```python
# Configuration YOLOv5 pour tomates
classes:
  0: 'tomate_verte'
  1: 'tomate_mure'
  2: 'tomate_malade'

# Inference sur image de drone
results = model('drone_image.jpg')
matures = results.pandas().xyxy[0][results.pandas().xyxy[0]['name'] == 'tomate_mure']
yield_estimation = len(matures) * avg_tomato_weight
```

---

### 5.4 Industrie et Maintenance 🏭

#### **Contexte**
Contrôle qualité et maintenance prédictive :
- Détection de défauts de production
- Inspection automatique
- Surveillance d'équipements
- Lecture de compteurs/jauges

#### **Architecture recommandée**
- **Faster R-CNN** pour défauts minuscules
- **RetinaNet** pour pièces petites
- **YOLOv5** pour inspection en chaîne

#### **Cas d'usage : Contrôle qualité**

**Exemple 1 : Inspection de circuits imprimés**
```
Caméra haute résolution
    ↓
Faster R-CNN fine-tuned
    ↓
Détection de:
    - Soudures défectueuses
    - Composants manquants
    - Court-circuits potentiels
    ↓
Classification: OK / NOK / À vérifier
```

**Exemple 2 : Surveillance de pipeline**
```
Robot d'inspection + caméra
    ↓
YOLOv5 Detection
    ↓
Détection de:
    - Corrosion
    - Fissures
    - Fuites
    ↓
Localisation GPS + Severity Score
    ↓
Planification maintenance
```

#### **ROI (Retour sur Investissement)**
- Réduction de 60-80% du temps d'inspection
- Détection de défauts +30% vs inspection humaine
- Réduction des coûts de rebut
- Traçabilité complète

#### **Architecture système industriel**
```python
# Pipeline de contrôle qualité
class QualityControl:
    def __init__(self):
        self.model = load_model('faster_rcnn_defects.pt')
        self.threshold = 0.85
    
    def inspect(self, product_image):
        detections = self.model(product_image)
        defects = [d for d in detections if d.conf > self.threshold]
        
        if len(defects) == 0:
            return "PASS", product_image
        else:
            return "FAIL", annotate_defects(product_image, defects)
    
    def log_result(self, product_id, result, defects):
        # Logging pour traçabilité
        db.insert({
            'product_id': product_id,
            'timestamp': now(),
            'result': result,
            'defects': defects
        })
```

---

### 5.5 Autres Applications Émergentes

#### **Santé et Médecine**
- Détection de cellules cancéreuses
- Comptage de globules rouges/blancs
- Détection d'anomalies radiologiques

#### **Retail et Commerce**
- Analyse de comportement clients
- Gestion de stocks automatique
- Checkout sans caisse (Amazon Go)

#### **Sports**
- Analyse tactique automatique
- Tracking de joueurs
- Statistiques en temps réel

#### **Environnement**
- Comptage d'animaux sauvages
- Détection de déforestation
- Surveillance de pollution

---

## 6. Exemple d'Implémentation {#exemple}

### 6.1 Installation et Setup

```bash
# Installation de YOLOv5
git clone https://github.com/ultralytics/yolov5
cd yolov5
pip install -r requirements.txt

# Installation des dépendances
pip install torch torchvision opencv-python pillow
```

### 6.2 Inférence sur une image

```python
import torch
from PIL import Image

# Charger le modèle pré-entraîné
model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)

# Inférence sur une image
img = 'https://ultralytics.com/images/zidane.jpg'
results = model(img)

# Afficher les résultats
results.print()  # Affiche les détections
results.show()   # Affiche l'image annotée
results.save()   # Sauvegarde les résultats

# Accéder aux détections
detections = results.pandas().xyxy[0]  # Pandas DataFrame
print(detections)
```

### 6.3 Inférence sur vidéo en temps réel

```python
import cv2
import torch

# Charger le modèle
model = torch.hub.load('ultralytics/yolov5', 'yolov5s')
model.conf = 0.5  # Seuil de confiance

# Ouvrir la webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Détection
    results = model(frame)
    
    # Annoter le frame
    annotated_frame = results.render()[0]
    
    # Afficher
    cv2.imshow('YOLOv5 Detection', annotated_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

### 6.4 Entraînement sur dataset personnalisé

#### **Structure du dataset**
```
dataset/
├── images/
│   ├── train/
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   └── val/
│       ├── img3.jpg
└── labels/
    ├── train/
    │   ├── img1.txt  # Format YOLO
    │   ├── img2.txt
    └── val/
        ├── img3.txt
```

#### **Format des labels (YOLO)**
```
# Chaque ligne: <class_id> <x_center> <y_center> <width> <height>
# Coordonnées normalisées [0, 1]
0 0.5 0.5 0.3 0.4
1 0.2 0.3 0.1 0.15
```

#### **Fichier de configuration (data.yaml)**
```yaml
# data.yaml
train: ../dataset/images/train
val: ../dataset/images/val

nc: 3  # Nombre de classes
names: ['voiture', 'personne', 'velo']
```

#### **Script d'entraînement**
```python
# train.py
import torch
from yolov5 import train

# Paramètres d'entraînement
train.run(
    data='data.yaml',
    epochs=100,
    batch_size=16,
    imgsz=640,
    weights='yolov5s.pt',  # Transfer learning
    device=0,  # GPU 0
    project='runs/train',
    name='exp_custom',
    exist_ok=False
)
```

#### **Commande d'entraînement**
```bash
python train.py --img 640 --batch 16 --epochs 100 --data data.yaml --weights yolov5s.pt --device 0
```

### 6.5 Évaluation du modèle

```python
# Évaluation sur le dataset de validation
from yolov5 import val

val.run(
    data='data.yaml',
    weights='runs/train/exp_custom/weights/best.pt',
    batch_size=16,
    imgsz=640,
    device=0
)
```

### 6.6 Déploiement et Export

```python
# Export vers différents formats
import torch

model = torch.hub.load('ultralytics/yolov5', 'custom', path='best.pt')

# Export ONNX (pour déploiement cross-platform)
model.export(format='onnx')

# Export TorchScript
model.export(format='torchscript')

# Export TensorFlow
model.export(format='tflite')

# Export CoreML (iOS)
model.export(format='coreml')
```

---

## 7. Conclusion {#conclusion}

### Points clés à retenir

1. **Diversité d'approches** : Two-stage (précision) vs One-stage (vitesse)

2. **Évolution rapide** : De YOLO (2016) à YOLOv8+ (2023+), améliorations continues

3. **Trade-offs** :
   - Vitesse ↔ Précision
   - Complexité ↔ Facilité de déploiement
   - Généralisation ↔ Spécialisation

4. **Applications vastes** : Automobile, santé, industrie, agriculture, surveillance

5. **Démocratisation** : Outils comme YOLOv5 rendent la détection d'objets accessible

### Tendances futures

- **Transformers** : Vision Transformers (DETR, Swin) remplacent progressivement les CNNs
- **Efficience** : Modèles plus légers pour edge computing
- **Multi-modal** : Fusion vision + LiDAR + Radar
- **Auto-ML** : Recherche d'architecture automatique (NAS)
- **3D Detection** : Passage de 2D à 3D pour robotique et AR/VR

### Recommandations pratiques

| Besoin | Modèle recommandé | Justification |
|--------|-------------------|---------------|
| Prototypage rapide | YOLOv5s | Documentation excellente, facile |
| Production temps réel | YOLOv8 / YOLOv7 | État de l'art vitesse/précision |
| Précision maximale | Cascade R-CNN / Swin-L | Méthodes two-stage + Transformers |
| Edge devices | YOLOv5n / MobileNet-SSD | Modèles légers |
| Recherche | DETR / DINO | Architectures innovantes |

---

## 8. Références {#references}

### Papers fondateurs

1. **YOLO (2016)** - Redmon et al.  
   "You Only Look Once: Unified, Real-Time Object Detection"  
   📄 [arXiv:1506.02640](https://arxiv.org/abs/1506.02640)

2. **SSD (2016)** - Liu et al.  
   "SSD: Single Shot MultiBox Detector"  
   📄 [arXiv:1512.02325](https://arxiv.org/abs/1512.02325)

3. **Faster R-CNN (2015)** - Ren et al.  
   "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks"  
   📄 [arXiv:1506.01497](https://arxiv.org/abs/1506.01497)

4. **RetinaNet (2017)** - Lin et al.  
   "Focal Loss for Dense Object Detection"  
   📄 [arXiv:1708.02002](https://arxiv.org/abs/1708.02002)

5. **YOLOv4 (2020)** - Bochkovskiy et al.  
   "YOLOv4: Optimal Speed and Accuracy of Object Detection"  
   📄 [arXiv:2004.10934](https://arxiv.org/abs/2004.10934)

### Datasets benchmark

- **COCO (Common Objects in Context)** : 330K images, 80 classes
- **PASCAL VOC** : 20 classes, benchmark classique
- **Open Images** : 9M images, 600 classes
- **Objects365** : 2M images, 365 classes

### Ressources pratiques

- 🔗 **YOLOv5 GitHub** : https://github.com/ultralytics/yolov5
- 🔗 **Detectron2 (Facebook)** : https://github.com/facebookresearch/detectron2
- 🔗 **MMDetection** : https://github.com/open-mmlab/mmdetection
- 🔗 **Papers With Code** : https://paperswithcode.com/task/object-detection

### Livres recommandés

- "Deep Learning for Computer Vision" - Rajalingappaa Shanmugamani
- "Computer Vision: Algorithms and Applications" - Richard Szeliski
- "Hands-On Computer Vision with TensorFlow 2" - Benjamin Planche

---

**Fin du document**  
*Ce document a été préparé dans le cadre du Mini-Projet Computer Vision sur la détection d'objets.*
