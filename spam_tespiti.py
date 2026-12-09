import urllib.request
import ssl
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

# 1. VERİ SETİNİ YÜKLEME (İnternetten gerçek SMS veri setini çeker, hata olursa yedek veri setini kullanır)
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
mesajlar = []
etiketler = []

try:
    context = ssl._create_unverified_context()
    with urllib.request.urlopen(url, context=context, timeout=10) as response:
        lines = response.read().decode('utf-8').splitlines()
        for line in lines:
            parts = line.split('\t', 1)
            if len(parts) == 2:
                etiketler.append(1 if parts[0].strip() == 'spam' else 0)
                mesajlar.append(parts[1].strip())
    print(f"Başarılı: İnternetten {len(mesajlar)} adet gerçek SMS verisi çekildi.")
except Exception as e:
    print("İnternet bağlantısı veya sertifika uyarısı nedeniyle dahili yedek veri seti kullanılıyor...")
    yedek_veri = [
        (1, "Tebrikler! 5000 TL bonus kazandiniz, hemen tiklayin."),
        (0, "Yarin saat 14:00'te kutuphanede bulusalim mi?"),
        (1, "Ucretsiz tatil firsatini kacirmayin, son gun!"),
        (0, "Ders notlarini aksam sana mail olarak atacagim."),
        (1, "Kredi borcunuzu yapilandirmak icin linke tiklayiniz."),
        (0, "Annem aksam yemegine gec kalacagini soyledi."),
        (1, "Sadece bugune ozel %80 indirim kuponu hesabinizda!"),
        (0, "Toplanti odasi 3. kata alinmis, bilgin olsun."),
        (1, "Acil! Hesabiniz askiya alindi, sifrenizi guncelleyin."),
        (0, "Hafta sonu sinemaya gitmeyi dusunuyor musun?"),
        (1, "Hemen ara ve ucretsiz hediye cekini kap, sinirli stok!"),
        (0, "Odev teslim tarihi cuma gunu saat 17:00 olarak guncellendi."),
        (1, "Faturanizda fazla odeme tespit edildi, iade icin tiklayin."),
        (0, "Aksam yemekte ne yapalim, makarna iyi olur mu?"),
        (1, "Ozel VIP uyelik daveti! Ilk ay tamamen bedava."),
        (0, "Kargonuz subeye ulasti, gun icinde teslim edilecek."),
        (1, "100.000 TL cekilis hakki kazandiniz, onaylamak icin yazin."),
        (0, "Hocanin paylastigi slaytları gruba attim, bakabilirsin."),
        (1, "Banka hesabinizda supheli islem! Hemen giris yapin."),
        (0, "Yarin sabahki derse beraber gecelim mi?")
    ]
    etiketler = [x[0] for x in yedek_veri]
    mesajlar = [x[1] for x in yedek_veri]

print("-" * 50)

# 2. VERİYİ EĞİTİM (%80) VE TEST (%20) OLARAK AYIRMA
X_train, X_test, y_train, y_test = train_test_split(
    mesajlar, etiketler, test_size=0.2, random_state=42, stratify=etiketler
)

# 3. METİN VEKTÖRLEŞTİRME (TF-IDF)
vectorizer = TfidfVectorizer(lowercase=True)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 4. MODEL EĞİTİMİ (Multinomial Naive Bayes)
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# 5. TAHMİN VE METRİKLERİN HESAPLANMASI
y_pred = model.predict(X_test_tfidf)
dogruluk = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"Model Doğruluk (Accuracy) Oranı: %{dogruluk * 100:.2f}\n")
print("Hata Matrisi (Sayısal):")
print(cm)
print("\nDetaylı Sınıflandırma Raporu:")
print(classification_report(y_test, y_pred, target_names=['Normal (Ham)', 'Spam'], zero_division=0))

# 6. CANLI ÖRNEK TESTİ
test_cumleleri = [
    "Congratulations! You won a free iPhone. Click here to claim now!",
    "Hey, are we still meeting at the library today?"
]
test_vektor = vectorizer.transform(test_cumleleri)
tahminler = model.predict(test_vektor)

print("-" * 50)
print("Canlı Test Sonuçları:")
for cumle, tahmin in zip(test_cumleleri, tahminler):
    durum = "SPAM" if tahmin == 1 else "NORMAL"
    print(f"[{durum}] -> {cumle}")

# 7. HATA MATRİSİNİ GÖRSEL OLARAK ÇİZME VE KAYDETME
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Normal (Ham)', 'Spam'])
disp.plot(cmap='Blues', values_format='d')
plt.title(f'Spam Tespiti Hata Matrisi (Doğruluk: %{dogruluk*100:.2f})')
plt.tight_layout()
plt.savefig('hata_matrisi.png', dpi=300)
plt.show()
