"""
Telco Müşteri Kaybı (Churn) Tahmini — Lojistik Regresyon
Huawei Student Developers | Veri Bilimi & Makine Öğrenmesi Bootcamp Final Projesi

Bu script analizi uçtan uca çalıştırır ve Medium yazısında kullanılacak
grafikleri /gorseller klasörüne PNG olarak kaydeder.
"""

import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RS = 42
os.makedirs("gorseller", exist_ok=True)

# Grafik teması
LACIVERT, TURUNCU, GRI = "#1f3a5f", "#e8743b", "#8a94a6"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
    "figure.facecolor": "white", "axes.facecolor": "white",
})

sonuc = {}   # yazıda kullanılacak tüm sayılar burada toplanır


def kaydet(ad):
    plt.tight_layout()
    plt.savefig(f"gorseller/{ad}.png", bbox_inches="tight")
    plt.close()
    print(f"   [görsel] gorseller/{ad}.png")


# =========================================================================== #
# 1. VERİYİ YÜKLE VE TANI
# =========================================================================== #
print("\n" + "=" * 68 + "\n1) VERİ SETİNİ TANIMA\n" + "=" * 68)

df = pd.read_csv("telco_churn.csv")
print(f"Boyut: {df.shape[0]} satır x {df.shape[1]} sütun")
sonuc["satir"], sonuc["sutun"] = df.shape

churn_orani = (df["Churn"] == "Yes").mean()
sonuc["churn_orani"] = round(churn_orani * 100, 2)
sonuc["ayrilan"] = int((df["Churn"] == "Yes").sum())
sonuc["kalan"] = int((df["Churn"] == "No").sum())
print(f"Churn oranı: %{churn_orani*100:.2f}  "
      f"({sonuc['ayrilan']} ayrılan / {sonuc['kalan']} kalan)")

# --- Görsel 1: hedef değişken dağılımı ---
fig, ax = plt.subplots(figsize=(7, 4.2))
sayilar = [sonuc["kalan"], sonuc["ayrilan"]]
bars = ax.bar(["Kalan (No)", "Ayrılan (Yes)"], sayilar,
              color=[LACIVERT, TURUNCU], width=0.55)
for b, s in zip(bars, sayilar):
    ax.text(b.get_x() + b.get_width()/2, s + 90,
            f"{s}\n(%{s/len(df)*100:.1f})", ha="center", fontweight="bold")
ax.set_ylabel("Müşteri sayısı")
ax.set_title("Hedef Değişken Dağılımı: Müşteri Kaybı", fontweight="bold", pad=14)
ax.set_ylim(0, 6100)
kaydet("01_hedef_dagilim")


# =========================================================================== #
# 2. VERİ ÖN İŞLEME
# =========================================================================== #
print("\n" + "=" * 68 + "\n2) VERİ ÖN İŞLEME\n" + "=" * 68)

bos_tc = (df["TotalCharges"].astype(str).str.strip() == "").sum()
sonuc["bos_totalcharges"] = int(bos_tc)
print(f"TotalCharges içinde boş string: {bos_tc}")

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
yeni_musteri = df[df["TotalCharges"].isna()]["tenure"].unique()
print(f"Bu kayıtların tenure değerleri: {yeni_musteri}  -> hepsi yeni müşteri")
df["TotalCharges"] = df["TotalCharges"].fillna(0)

df = df.drop(columns=["customerID"])
df["Churn"] = (df["Churn"] == "Yes").astype(int)
print(f"Ön işleme sonrası eksik değer: {int(df.isnull().sum().sum())}")


# =========================================================================== #
# 3. KEŞİFSEL VERİ ANALİZİ
# =========================================================================== #
print("\n" + "=" * 68 + "\n3) KEŞİFSEL VERİ ANALİZİ\n" + "=" * 68)

# --- Görsel 2: kategorik kırılımlarda churn oranı (2x2) ---
ETIKET = {
    "Contract": {"Month-to-month": "Aylık", "One year": "1 Yıllık", "Two year": "2 Yıllık"},
    "InternetService": {"Fiber optic": "Fiber", "DSL": "DSL", "No": "İnternet\nyok"},
    "PaymentMethod": {"Electronic check": "Elektronik\nçek", "Mailed check": "Posta\nçeki",
                      "Bank transfer (automatic)": "Banka havalesi\n(otomatik)",
                      "Credit card (automatic)": "Kredi kartı\n(otomatik)"},
    "TechSupport": {"Yes": "Destek\nvar", "No": "Destek\nyok",
                    "No internet service": "İnternet\nyok"},
}

kirilimlar = [("Contract", "Sözleşme Tipi"), ("InternetService", "İnternet Servisi"),
              ("PaymentMethod", "Ödeme Yöntemi"), ("TechSupport", "Teknik Destek")]
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for (kol, baslik), ax in zip(kirilimlar, axes.ravel()):
    oran = df.groupby(kol)["Churn"].mean().sort_values() * 100
    etiket = [ETIKET[kol].get(e, e) for e in oran.index]
    renkler = [TURUNCU if v == oran.max() else LACIVERT for v in oran.values]
    b = ax.bar(etiket, oran.values, color=renkler, width=0.6)
    for bb, v in zip(b, oran.values):
        ax.text(bb.get_x()+bb.get_width()/2, v+1, f"%{v:.1f}",
                ha="center", fontsize=9, fontweight="bold")
    ax.axhline(churn_orani*100, color=GRI, ls=":", lw=1.5)
    ax.set_title(baslik, fontweight="bold")
    ax.set_ylabel("Churn oranı (%)")
    ax.set_ylim(0, max(oran.values)*1.28)
    ax.tick_params(axis="x", labelsize=9)
fig.suptitle("Kategorik Değişkenlere Göre Müşteri Kaybı Oranı",
             fontweight="bold", fontsize=14, y=1.00)
fig.text(0.99, -0.01, "Noktalı çizgi: genel ortalama (%26.5)",
         ha="right", fontsize=9, color=GRI)
kaydet("02_kategorik_churn")

for kol, _ in kirilimlar:
    o = (df.groupby(kol)["Churn"].mean()*100).round(1)
    print(f"\n{kol}:\n{o.to_string()}")
    sonuc[f"oran_{kol}"] = o.to_dict()

# --- Görsel 3: tenure ve MonthlyCharges dağılımı ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
for ax, kol, baslik, birim in [
        (axes[0], "tenure", "Müşteri Yaşı (tenure)", "ay"),
        (axes[1], "MonthlyCharges", "Aylık Ücret", "$")]:
    ax.hist(df[df.Churn == 0][kol], bins=30, alpha=0.75, label="Kalan",
            color=LACIVERT, edgecolor="white", linewidth=0.4)
    ax.hist(df[df.Churn == 1][kol], bins=30, alpha=0.8, label="Ayrılan",
            color=TURUNCU, edgecolor="white", linewidth=0.4)
    ax.set_xlabel(f"{baslik} ({birim})")
    ax.set_ylabel("Müşteri sayısı")
    ax.set_title(baslik, fontweight="bold")
    ax.legend(frameon=False)
fig.suptitle("Sayısal Değişkenlerin Churn'e Göre Dağılımı",
             fontweight="bold", fontsize=13, y=1.02)
kaydet("03_sayisal_dagilim")

sonuc["tenure_ayrilan_medyan"] = float(df[df.Churn == 1]["tenure"].median())
sonuc["tenure_kalan_medyan"] = float(df[df.Churn == 0]["tenure"].median())
sonuc["ucret_ayrilan_ort"] = round(float(df[df.Churn == 1]["MonthlyCharges"].mean()), 2)
sonuc["ucret_kalan_ort"] = round(float(df[df.Churn == 0]["MonthlyCharges"].mean()), 2)
print(f"\ntenure medyan  -> ayrılan: {sonuc['tenure_ayrilan_medyan']:.0f} ay | "
      f"kalan: {sonuc['tenure_kalan_medyan']:.0f} ay")
print(f"aylık ücret ort -> ayrılan: ${sonuc['ucret_ayrilan_ort']} | "
      f"kalan: ${sonuc['ucret_kalan_ort']}")

# --- Görsel 4: tenure grubuna göre churn eğrisi ---
df["tenure_grubu"] = pd.cut(df["tenure"], bins=[-1, 6, 12, 24, 48, 72],
                            labels=["0-6 ay", "7-12 ay", "13-24 ay",
                                    "25-48 ay", "49-72 ay"])
egri = df.groupby("tenure_grubu", observed=True)["Churn"].mean() * 100
fig, ax = plt.subplots(figsize=(8, 4.3))
ax.plot(egri.index.astype(str), egri.values, marker="o", ms=9,
        lw=2.5, color=TURUNCU)
for x, v in zip(range(len(egri)), egri.values):
    ax.text(x, v + 2.2, f"%{v:.1f}", ha="center", fontweight="bold")
ax.axhline(churn_orani*100, color=GRI, ls=":", lw=1.5)
ax.set_ylabel("Churn oranı (%)")
ax.set_xlabel("Müşterinin şirkette geçirdiği süre")
ax.set_title("Müşteri Yaşı Arttıkça Kayıp Oranı Nasıl Değişiyor?",
             fontweight="bold", pad=12)
ax.set_ylim(0, max(egri.values)*1.22)
kaydet("04_tenure_egrisi")
sonuc["tenure_egrisi"] = {str(k): round(float(v), 1) for k, v in egri.items()}
print(f"\ntenure grubu churn oranı:\n{egri.round(1).to_string()}")


# =========================================================================== #
# 4. ÖZNİTELİK ÜRETME
# =========================================================================== #
print("\n" + "=" * 68 + "\n4) ÖZNİTELİK ÜRETME\n" + "=" * 68)

servisler = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
             "TechSupport", "StreamingTV", "StreamingMovies"]
df["toplam_servis"] = (df[servisler] == "Yes").sum(axis=1)
df["otomatik_odeme"] = df["PaymentMethod"].str.contains("automatic").astype(int)
df["ort_aylik_harcama"] = (df["TotalCharges"] / df["tenure"].replace(0, 1)).round(2)
df["ucret_sapmasi"] = (df["MonthlyCharges"] - df["ort_aylik_harcama"]).round(2)

print("Üretilen öznitelikler: toplam_servis, otomatik_odeme, "
      "ort_aylik_harcama, ucret_sapmasi")

servis_oran = (df.groupby("toplam_servis")["Churn"].mean()*100).round(1)
print(f"\ntoplam_servis -> churn oranı:\n{servis_oran.to_string()}")
sonuc["servis_oran"] = servis_oran.to_dict()
sonuc["otomatik_odeme_oran"] = (df.groupby("otomatik_odeme")["Churn"]
                                .mean()*100).round(1).to_dict()

# --- Görsel 5: servis sayısı ---
fig, ax = plt.subplots(figsize=(8, 4.2))
renkler = [TURUNCU if v == servis_oran.max() else LACIVERT for v in servis_oran.values]
b = ax.bar(servis_oran.index.astype(str), servis_oran.values, color=renkler, width=0.6)
for bb, v in zip(b, servis_oran.values):
    ax.text(bb.get_x()+bb.get_width()/2, v+1, f"%{v:.1f}",
            ha="center", fontweight="bold", fontsize=9)
ax.set_xlabel("Müşterinin aldığı ek servis sayısı (0-6)")
ax.set_ylabel("Churn oranı (%)")
ax.set_title("Ek Servis Sayısı Arttıkça Müşteri Kaybı Azalıyor",
             fontweight="bold", pad=12)
ax.set_ylim(0, max(servis_oran.values)*1.2)
kaydet("05_servis_sayisi")


# =========================================================================== #
# 5. KODLAMA VE BÖLME
# =========================================================================== #
print("\n" + "=" * 68 + "\n5) KODLAMA, BÖLME VE ÖLÇEKLEME\n" + "=" * 68)

df = df.drop(columns=["tenure_grubu"])
X = pd.get_dummies(df.drop(columns=["Churn"]), drop_first=True, dtype=int)
y = df["Churn"]
sonuc["oznitelik_sayisi"] = int(X.shape[1])
print(f"One-Hot Encoding sonrası öznitelik sayısı: {X.shape[1]}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RS)
sonuc["train_n"], sonuc["test_n"] = len(X_train), len(X_test)
print(f"Train: {len(X_train)} | Test: {len(X_test)}")
print(f"Churn oranı -> train %{y_train.mean()*100:.2f} | test %{y_test.mean()*100:.2f}")

sayisal = ["tenure", "MonthlyCharges", "TotalCharges", "toplam_servis",
           "ort_aylik_harcama", "ucret_sapmasi"]
scaler = StandardScaler()
X_train_s, X_test_s = X_train.copy(), X_test.copy()
X_train_s[sayisal] = scaler.fit_transform(X_train[sayisal])
X_test_s[sayisal] = scaler.transform(X_test[sayisal])
print("StandardScaler yalnızca train'e fit edildi (veri sızıntısı yok).")


# =========================================================================== #
# 6. MODELLER
# =========================================================================== #
print("\n" + "=" * 68 + "\n6) MODEL EĞİTİMİ VE KARŞILAŞTIRMA\n" + "=" * 68)

modeller = {
    "Lojistik Regresyon": LogisticRegression(max_iter=2000, random_state=RS),
    "KNN (k=15)": KNeighborsClassifier(n_neighbors=15),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8,
                                            random_state=RS, n_jobs=-1),
}

satirlar = []
for ad, m in modeller.items():
    m.fit(X_train_s, y_train)
    p = m.predict(X_test_s)
    pr = m.predict_proba(X_test_s)[:, 1]
    satirlar.append({"Model": ad,
                     "Accuracy": accuracy_score(y_test, p),
                     "Precision": precision_score(y_test, p),
                     "Recall": recall_score(y_test, p),
                     "F1": f1_score(y_test, p),
                     "ROC-AUC": roc_auc_score(y_test, pr)})

tablo = pd.DataFrame(satirlar).sort_values("ROC-AUC", ascending=False)
print(tablo.round(4).to_string(index=False))
sonuc["tablo"] = tablo.round(4).to_dict("records")

lr = modeller["Lojistik Regresyon"]
cv = cross_val_score(LogisticRegression(max_iter=2000, random_state=RS),
                     X_train_s, y_train, cv=5, scoring="roc_auc")
sonuc["cv_mean"], sonuc["cv_std"] = round(cv.mean(), 4), round(cv.std(), 4)
print(f"\n5-katlı CV ROC-AUC (Lojistik Regresyon): "
      f"{cv.mean():.4f} (+/- {cv.std():.4f})")

# --- Görsel 6: model karşılaştırma ---
fig, ax = plt.subplots(figsize=(9.5, 4.6))
metrikler = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
x = np.arange(len(metrikler)); w = 0.26
paleti = [LACIVERT, GRI, TURUNCU]
for i, (_, r) in enumerate(tablo.iterrows()):
    vals = [r[m] for m in metrikler]
    bb = ax.bar(x + (i-1)*w, vals, w, label=r["Model"], color=paleti[i])
    for b2, v in zip(bb, vals):
        ax.text(b2.get_x()+b2.get_width()/2, v+0.012, f"{v:.2f}",
                ha="center", fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(metrikler)
ax.set_ylim(0, 1.02); ax.set_ylabel("Skor")
ax.set_title("Test Setinde Model Karşılaştırması", fontweight="bold", pad=12)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.10))
kaydet("06_model_karsilastirma")


# =========================================================================== #
# 7. LOJİSTİK REGRESYON DETAY
# =========================================================================== #
print("\n" + "=" * 68 + "\n7) SEÇİLEN MODEL: LOJİSTİK REGRESYON\n" + "=" * 68)

y_pred = lr.predict(X_test_s)
y_prob = lr.predict_proba(X_test_s)[:, 1]
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
sonuc.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
              "acc": round(accuracy_score(y_test, y_pred), 4),
              "prec": round(precision_score(y_test, y_pred), 4),
              "rec": round(recall_score(y_test, y_pred), 4),
              "f1": round(f1_score(y_test, y_pred), 4),
              "auc": round(roc_auc_score(y_test, y_prob), 4)})
print(f"Confusion Matrix -> TN {tn} | FP {fp} | FN {fn} | TP {tp}")
print(f"Accuracy {sonuc['acc']} | Precision {sonuc['prec']} | "
      f"Recall {sonuc['rec']} | F1 {sonuc['f1']} | ROC-AUC {sonuc['auc']}")

# --- Görsel 7: confusion matrix + ROC ---
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
a1.imshow(cm, cmap="Blues"); a1.grid(False)
etiketler = [["TN\n(doğru: kalır)", "FP\n(yanlış alarm)"],
             ["FN\n(kaçırılan)", "TP\n(doğru: ayrılır)"]]
for i in range(2):
    for j in range(2):
        a1.text(j, i, f"{cm[i,j]}\n{etiketler[i][j]}", ha="center", va="center",
                fontweight="bold", fontsize=11,
                color="white" if cm[i, j] > cm.max()/2 else LACIVERT)
a1.set_xticks([0, 1]); a1.set_xticklabels(["Tahmin: Kalır", "Tahmin: Ayrılır"])
a1.set_yticks([0, 1]); a1.set_yticklabels(["Gerçek: Kalır", "Gerçek: Ayrılır"])
a1.set_title("Confusion Matrix", fontweight="bold", pad=12)

fpr, tpr, _ = roc_curve(y_test, y_prob)
a2.plot(fpr, tpr, color=TURUNCU, lw=2.5,
        label=f"Lojistik Regresyon (AUC = {sonuc['auc']:.3f})")
a2.plot([0, 1], [0, 1], ls="--", color=GRI, lw=1.5, label="Rastgele tahmin")
a2.fill_between(fpr, tpr, alpha=0.10, color=TURUNCU)
a2.set_xlabel("False Positive Rate"); a2.set_ylabel("True Positive Rate")
a2.set_title("ROC Eğrisi", fontweight="bold", pad=12)
a2.legend(frameon=False, loc="lower right")
kaydet("07_cm_roc")

# --- Görsel 8: katsayılar ---
kats = pd.Series(lr.coef_[0], index=X.columns).sort_values()
sec = pd.concat([kats.head(8), kats.tail(8)])
TR_AD = {
    "InternetService_Fiber optic": "Fiber internet", "TotalCharges": "Toplam harcama",
    "MultipleLines_Yes": "Çoklu hat", "PaperlessBilling_Yes": "Kağıtsız fatura",
    "toplam_servis": "Ek servis sayısı", "StreamingTV_Yes": "TV yayını",
    "StreamingMovies_Yes": "Film yayını", "SeniorCitizen": "65 yaş üstü",
    "MonthlyCharges": "Aylık ücret", "otomatik_odeme": "Otomatik ödeme",
    "PhoneService_Yes": "Telefon hizmeti", "TechSupport_Yes": "Teknik destek",
    "OnlineSecurity_Yes": "Online güvenlik", "Contract_One year": "1 yıllık sözleşme",
    "tenure": "Müşteri yaşı (tenure)", "Contract_Two year": "2 yıllık sözleşme",
    "ort_aylik_harcama": "Ort. aylık harcama", "ucret_sapmasi": "Ücret sapması",
    "Dependents_Yes": "Bakmakla yükümlü", "Partner_Yes": "Partner var",
}
fig, ax = plt.subplots(figsize=(9.5, 6))
ax.barh(range(len(sec)), sec.values,
        color=[LACIVERT if v < 0 else TURUNCU for v in sec.values])
ax.set_yticks(range(len(sec)))
ax.set_yticklabels([TR_AD.get(s, s.replace("_", " ")) for s in sec.index], fontsize=10)
ax.axvline(0, color="black", lw=0.9)
ax.set_xlabel("Lojistik regresyon katsayısı")
ax.set_title("Müşteri Kaybını En Çok Etkileyen Değişkenler",
             fontweight="bold", pad=12)
fig.text(0.99, -0.02, "Turuncu: kaybı artırır  |  Lacivert: kaybı azaltır",
         ha="right", fontsize=9, color=GRI)
kaydet("08_katsayilar")
sonuc["en_riskli"] = kats.tail(5).round(3).to_dict()
sonuc["en_koruyucu"] = kats.head(5).round(3).to_dict()
print(f"\nKaybı en çok ARTIRAN 5 değişken:\n{kats.tail(5).round(3).to_string()}")
print(f"\nKaybı en çok AZALTAN 5 değişken:\n{kats.head(5).round(3).to_string()}")

# --- Görsel 9: eşik optimizasyonu ---
prec, rec, esik = precision_recall_curve(y_test, y_prob)
f1s = 2 * prec * rec / (prec + rec + 1e-9)
en_iyi = int(np.argmax(f1s[:-1]))
sonuc["en_iyi_esik"] = round(float(esik[en_iyi]), 3)
sonuc["esik_f1"] = round(float(f1s[en_iyi]), 4)
sonuc["esik_prec"] = round(float(prec[en_iyi]), 4)
sonuc["esik_rec"] = round(float(rec[en_iyi]), 4)

y_pred_esik = (y_prob >= esik[en_iyi]).astype(int)
cm2 = confusion_matrix(y_test, y_pred_esik)
sonuc["esik_fn"] = int(cm2[1, 0]); sonuc["esik_fp"] = int(cm2[0, 1])
sonuc["esik_acc"] = round(accuracy_score(y_test, y_pred_esik), 4)

fig, ax = plt.subplots(figsize=(9, 4.6))
ax.plot(esik, prec[:-1], label="Precision", color=LACIVERT, lw=2)
ax.plot(esik, rec[:-1], label="Recall", color=TURUNCU, lw=2)
ax.plot(esik, f1s[:-1], label="F1", color="#2e9e6b", lw=2, ls="--")
ax.axvline(0.5, color=GRI, ls=":", lw=1.5)
ax.text(0.51, 0.05, "varsayılan eşik 0.50", fontsize=9, color=GRI)
ax.axvline(esik[en_iyi], color="#2e9e6b", ls=":", lw=1.5)
ax.text(esik[en_iyi]+0.01, 0.95, f"en iyi F1: {esik[en_iyi]:.2f}",
        fontsize=9, color="#2e9e6b", fontweight="bold")
ax.set_xlabel("Karar eşiği"); ax.set_ylabel("Skor")
ax.set_title("Karar Eşiği Değiştikçe Precision ve Recall Nasıl Değişiyor?",
             fontweight="bold", pad=12)
ax.legend(frameon=False); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
kaydet("09_esik")
print(f"\nEn iyi F1 eşiği: {sonuc['en_iyi_esik']} -> "
      f"F1 {sonuc['esik_f1']} | Precision {sonuc['esik_prec']} | "
      f"Recall {sonuc['esik_rec']} | FN {sonuc['esik_fn']} (önce {fn})")

with open("sonuclar.json", "w", encoding="utf-8") as f:
    json.dump(sonuc, f, ensure_ascii=False, indent=2, default=str)
print("\n>> Tüm sayılar sonuclar.json dosyasına yazıldı.")
print("=" * 68 + "\nTAMAMLANDI\n" + "=" * 68)
