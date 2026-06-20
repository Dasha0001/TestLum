import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import joblib
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import cv2
import warnings

warnings.filterwarnings('ignore')

# ==================== КОНФИГУРАЦИЯ ====================
DATA_PATH = 'dataset'
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 20
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

CLASSES = ['Margarin', 'Maslo', 'MasloAndMargarin']
CLASS_TO_IDX = {cls: i for i, cls in enumerate(CLASSES)}
IDX_TO_CLASS = {i: cls for i, cls in enumerate(CLASSES)}

print(f"Используется устройство: {DEVICE}")
print(f"Классы: {CLASSES}")

# Создаем папку для моделей
os.makedirs('models', exist_ok=True)


# ==================== ЗАГРУЗКА ДАННЫХ ====================
class ImageDataset(Dataset):
    def __init__(self, data_path, transform=None):
        self.data_path = data_path
        self.transform = transform
        self.images = []
        self.labels = []

        for class_name in CLASSES:
            class_path = os.path.join(data_path, class_name)
            if not os.path.exists(class_path):
                print(f"Предупреждение: папка {class_path} не найдена")
                continue

            for img_name in os.listdir(class_path):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.images.append(os.path.join(class_path, img_name))
                    self.labels.append(CLASS_TO_IDX[class_name])

        print(f"Загружено {len(self.images)} изображений")
        if len(self.images) == 0:
            raise Exception("Нет изображений для обучения! Проверьте папку dataset/")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]

        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label


# Трансформации для CNN
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Загружаем датасет
print("Загрузка датасета...")
dataset = ImageDataset(DATA_PATH, transform=train_transform)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

# Для валидации используем val_transform
val_dataset.dataset.transform = val_transform

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"Тренировочных: {len(train_dataset)}, Валидационных: {len(val_dataset)}")


# ==================== ИЗВЛЕЧЕНИЕ ПРИЗНАКОВ ДЛЯ КЛАССИЧЕСКИХ МЕТОДОВ ====================
def extract_features(img_path):
    """Извлекает признаки из изображения для классических методов"""
    try:
        img = cv2.imread(img_path)
        if img is None:
            print(f"Ошибка: не удалось прочитать {img_path}")
            return np.zeros(32 * 3 + 4)  # возвращаем нули как заглушку

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        features = []

        # 1. Гистограммы цветов (по 32 бина на канал = 96 признаков)
        for i in range(3):
            hist = cv2.calcHist([img_rgb], [i], None, [32], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            features.extend(hist)

        # 2. Текстурные признаки
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        features.append(np.mean(gray))
        features.append(np.std(gray))

        # 3. Градиенты
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        mag, ang = cv2.cartToPolar(gx, gy)

        features.append(np.mean(mag))
        features.append(np.std(mag))

        return np.array(features)
    except Exception as e:
        print(f"Ошибка при извлечении признаков из {img_path}: {e}")
        return np.zeros(32 * 3 + 4)


print("Извлечение признаков для классических методов...")
X_train_features = []
y_train_features = []

for idx in train_dataset.indices:
    img_path = dataset.images[idx]
    label = dataset.labels[idx]
    features = extract_features(img_path)
    X_train_features.append(features)
    y_train_features.append(label)
    if idx % 10 == 0:
        print(f"  обработано {idx}/{len(train_dataset.indices)}")

X_val_features = []
y_val_features = []

for idx in val_dataset.indices:
    img_path = dataset.images[idx]
    label = dataset.labels[idx]
    features = extract_features(img_path)
    X_val_features.append(features)
    y_val_features.append(label)

X_train_features = np.array(X_train_features)
X_val_features = np.array(X_val_features)

# Нормализация признаков
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_features)
X_val_scaled = scaler.transform(X_val_features)

# Сохраняем scaler
joblib.dump(scaler, 'models/scaler.pkl')
print("Scaler сохранен")

# ==================== МЕТОД 1: СВЕРТОЧНАЯ НЕЙРОСЕТЬ (CNN) ====================
print("\n" + "=" * 50)
print("ОБУЧЕНИЕ МЕТОДА 1: Сверточная нейросеть (CNN)")
print("=" * 50)


class CNNModel(nn.Module):
    def __init__(self, num_classes=3):
        super(CNNModel, self).__init__()
        # Используем предобученный ResNet18
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


cnn_model = CNNModel().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(cnn_model.parameters(), lr=0.001)

best_accuracy = 0
for epoch in range(EPOCHS):
    # Обучение
    cnn_model.train()
    train_loss = 0
    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = cnn_model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    # Валидация
    cnn_model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = cnn_model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Эпоха {epoch + 1}/{EPOCHS}, Loss: {train_loss / len(train_loader):.4f}, Accuracy: {accuracy:.2f}%")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        torch.save(cnn_model.state_dict(), 'models/cnn_model.pth')
        print(f"  -> Модель сохранена (accuracy: {accuracy:.2f}%)")

print(f"CNN лучшая точность: {best_accuracy:.2f}%")

# ==================== МЕТОД 2: SVM ====================
print("\n" + "=" * 50)
print("ОБУЧЕНИЕ МЕТОДА 2: SVM")
print("=" * 50)

svm_model = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42)
svm_model.fit(X_train_scaled, y_train_features)
svm_accuracy = svm_model.score(X_val_scaled, y_val_features) * 100
print(f"SVM точность: {svm_accuracy:.2f}%")
joblib.dump(svm_model, 'models/svm_model.pkl')
print("SVM модель сохранена")

# ==================== МЕТОД 3: RANDOM FOREST ====================
print("\n" + "=" * 50)
print("ОБУЧЕНИЕ МЕТОДА 3: Random Forest")
print("=" * 50)

rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf_model.fit(X_train_scaled, y_train_features)
rf_accuracy = rf_model.score(X_val_scaled, y_val_features) * 100
print(f"Random Forest точность: {rf_accuracy:.2f}%")
joblib.dump(rf_model, 'models/rf_model.pkl')
print("Random Forest модель сохранена")

# ==================== МЕТОД 4: KNN ====================
print("\n" + "=" * 50)
print("ОБУЧЕНИЕ МЕТОДА 4: KNN")
print("=" * 50)

knn_model = KNeighborsClassifier(n_neighbors=5, weights='distance')
knn_model.fit(X_train_scaled, y_train_features)
knn_accuracy = knn_model.score(X_val_scaled, y_val_features) * 100
print(f"KNN точность: {knn_accuracy:.2f}%")
joblib.dump(knn_model, 'models/knn_model.pkl')
print("KNN модель сохранена")

# ==================== МЕТОД 5: ЛОГИСТИЧЕСКАЯ РЕГРЕССИЯ ====================
print("\n" + "=" * 50)
print("ОБУЧЕНИЕ МЕТОДА 5: Логистическая регрессия")
print("=" * 50)

lr_model = LogisticRegression(
    max_iter=1000,
    solver='lbfgs',
    random_state=42
)
lr_model.fit(X_train_scaled, y_train_features)
lr_accuracy = lr_model.score(X_val_scaled, y_val_features) * 100
print(f"Логистическая регрессия точность: {lr_accuracy:.2f}%")
joblib.dump(lr_model, 'models/lr_model.pkl')
print("Логистическая регрессия сохранена")

# ==================== ИТОГИ ====================
print("\n" + "=" * 50)
print("ОБУЧЕНИЕ ЗАВЕРШЕНО!")
print("=" * 50)
print(f"\nИТОГОВАЯ ТОЧНОСТЬ МЕТОДОВ:")
print(f"1. CNN: {best_accuracy:.2f}%")
print(f"2. SVM: {svm_accuracy:.2f}%")
print(f"3. Random Forest: {rf_accuracy:.2f}%")
print(f"4. KNN: {knn_accuracy:.2f}%")
print(f"5. Логистическая регрессия: {lr_accuracy:.2f}%")
print("\nМодели сохранены в папке 'models/':")
print("- cnn_model.pth")
print("- svm_model.pkl")
print("- rf_model.pkl")
print("- knn_model.pkl")
print("- lr_model.pkl")
print("- scaler.pkl")