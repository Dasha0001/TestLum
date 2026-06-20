# LumiDairy — Деплой

## Структура проекта

```
lumidairy-backend/      ← Flask API + ML модели
lumidairy-frontend/     ← HTML/CSS/JS (статика)
```

---

## Вариант A: VPS (SprintHost VPS / Timeweb / Hetzner)

### 1. Подключитесь по SSH

```bash
ssh root@IP_ВАШЕГО_СЕРВЕРА
```

### 2. Установите зависимости системы

```bash
apt update && apt install -y python3.10 python3.10-venv python3-pip nginx certbot python3-certbot-nginx
```

### 3. Создайте папки

```bash
mkdir -p /var/www/lumidairy/backend
mkdir -p /var/www/lumidairy/frontend
mkdir -p /var/log/lumidairy
chown -R www-data:www-data /var/www/lumidairy /var/log/lumidairy
```

### 4. Загрузите бэкенд

С вашего компьютера:
```bash
scp -r lumidairy-backend/* root@IP:/var/www/lumidairy/backend/
```

Или через git:
```bash
cd /var/www/lumidairy/backend
git clone https://github.com/ВАШ_РЕПО .
```

### 5. Установите Python-зависимости

```bash
cd /var/www/lumidairy/backend
python3.10 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> ⚠️ PyTorch CPU-версия весит ~700 МБ, установка займёт 5–10 минут.

### 6. Загрузите обученные модели

Скопируйте папку `models/` на сервер:
```bash
scp -r models/ root@IP:/var/www/lumidairy/backend/models/
```

Или обучите прямо на сервере (нужен датасет):
```bash
cd /var/www/lumidairy/backend
source venv/bin/activate
python train_models.py
```

### 7. Загрузите фронтенд

```bash
scp -r lumidairy-frontend/* root@IP:/var/www/lumidairy/frontend/
```

### 8. Настройте nginx

```bash
cp /var/www/lumidairy/backend/nginx.conf /etc/nginx/sites-available/lumidairy
ln -s /etc/nginx/sites-available/lumidairy /etc/nginx/sites-enabled/
nginx -t && systemctl reload nginx
```

### 9. Получите SSL-сертификат (Let's Encrypt)

```bash
certbot --nginx -d lumidairy.ru -d www.lumidairy.ru
```

### 10. Настройте автозапуск бэкенда

```bash
cp /var/www/lumidairy/backend/lumidairy.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable lumidairy
systemctl start lumidairy
systemctl status lumidairy
```

### 11. Проверка

```bash
# Бэкенд живой?
curl http://localhost:5001/api/health

# Через nginx
curl https://lumidairy.ru/api/health
```

---

## Вариант B: Render.com (бесплатно, бэкенд)

1. Зарегистрируйтесь на [render.com](https://render.com)
2. New → Web Service → Connect GitHub (загрузите `lumidairy-backend`)
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --timeout 120`
5. Environment variables:
   - `ALLOWED_ORIGINS` = `https://lumidairy.ru,https://www.lumidairy.ru`
6. После деплоя вы получите URL вида `https://lumidairy-api.onrender.com`
7. В `lumidairy-frontend/script.js` замените строку:
   ```js
   : "https://lumidairy.ru"
   ```
   на:
   ```js
   : "https://lumidairy-api.onrender.com"
   ```
8. Фронтенд загрузите на SprintHost shared в папку `public_html/`

> ⚠️ Бесплатный Render засыпает после 15 мин простоя → первый запрос будет ждать ~30 сек.

---

## Управление сервисом (VPS)

```bash
systemctl status lumidairy    # состояние
systemctl restart lumidairy   # перезапуск
journalctl -u lumidairy -f    # логи в реальном времени
tail -f /var/log/lumidairy/error.log
```

---

## Структура файлов на сервере

```
/var/www/lumidairy/
├── backend/
│   ├── app.py
│   ├── train_models.py
│   ├── requirements.txt
│   ├── Procfile
│   ├── nginx.conf
│   ├── lumidairy.service
│   ├── venv/          ← создаётся на сервере
│   ├── models/        ← загружаете отдельно
│   │   ├── cnn_model.pth
│   │   ├── svm_model.pkl
│   │   ├── rf_model.pkl
│   │   ├── knn_model.pkl
│   │   ├── lr_model.pkl
│   │   └── scaler.pkl
│   └── uploads/       ← создаётся автоматически
└── frontend/
    ├── index.html
    ├── results.html
    ├── styles.css
    ├── script.js
    └── assets/
        ├── logo.svg
        ├── butter.svg
        └── ...
```

---

## DNS (SprintHost)

В панели управления доменом `lumidairy.ru` добавьте A-запись:

| Тип | Имя | Значение       |
|-----|-----|----------------|
| A   | @   | IP_ВАШЕГО_VPS  |
| A   | www | IP_ВАШЕГО_VPS  |

Изменения DNS применяются за 1–24 часа.
