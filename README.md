# Telco Müşteri Kaybı (Churn) Tahmini — Lojistik Regresyon

**Huawei Student Developers | Veri Bilimi & Makine Öğrenmesi Bootcamp — Final Projesi**

IBM Telco Customer Churn veri seti (7.043 müşteri, 21 sütun) üzerinde uçtan uca bir
makine öğrenmesi akışı: veri temizleme, keşifsel analiz, öznitelik üretme, model
karşılaştırması ve ticari kaygılara göre karar eşiği optimizasyonu.

📖 **Medium yazısı:** [linki buraya ekle]

---

## Sonuçlar

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Lojistik Regresyon** | **0.807** | 0.659 | **0.564** | **0.608** | 0.842 |
| Random Forest | 0.802 | **0.670** | 0.500 | 0.573 | **0.843** |
| KNN (k=15) | 0.775 | 0.581 | 0.545 | 0.563 | 0.815 |

5-katlı çapraz doğrulama (Lojistik Regresyon): **ROC-AUC 0.8452 ± 0.0145**

Karar eşiği 0.50 → 0.269 çekildiğinde kaçırılan müşteri sayısı **163'ten 80'e** düşüyor
(recall 0.564 → 0.786).

## Öne çıkan bulgular

- Aylık sözleşmede churn **%42.7**, 2 yıllık sözleşmede **%2.8**
- İlk 6 ayındaki müşterilerde churn **%52.9**, 49+ ay olanlarda **%9.5**
- Fiber optik müşterilerinde churn **%41.9**, DSL'de %19.0
- Elektronik çekle ödeyenlerde **%45.3**, otomatik kredi kartında %15.2

## Kurulum ve çalıştırma

```bash
pip install -r requirements.txt
python telco_churn_analizi.py
```

Script tüm analizi çalıştırır ve 9 grafiği `gorseller/` klasörüne PNG olarak kaydeder.
Yazıda kullanılan tüm sayılar `sonuclar.json` dosyasına da yazılır.

## Metodolojik notlar

- `TotalCharges` sütunundaki 11 boş string tespit edildi; hepsinin `tenure` değeri 0
  olduğu için (yeni müşteriler) silinmek yerine 0 ile dolduruldu.
- `train_test_split` içinde `stratify=y` kullanıldı; churn oranı iki kümede de %26.54.
- `StandardScaler` yalnızca train setine `fit` edildi → veri sızıntısı yok.
- One-Hot Encoding'de `drop_first=True` ile kukla değişken tuzağından kaçınıldı.

## Dosya yapısı

```
├── telco_churn_analizi.py   # tüm akış
├── telco_churn.csv          # veri seti (7043 satır)
├── gorseller/               # üretilen 9 grafik
├── sonuclar.json            # tüm metrikler
├── requirements.txt
└── README.md
```

## Veri seti

IBM Telco Customer Churn — https://www.kaggle.com/datasets/blastchar/telco-customer-churn
