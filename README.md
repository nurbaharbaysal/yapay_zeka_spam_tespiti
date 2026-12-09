# Yapay Zeka Destekli Spam Tespiti

Bu projede Python ve `scikit-learn` kütüphanesi kullanılarak SMS/e-posta metinlerini **Spam (İstenmeyen)** veya **Normal (Ham)** olarak sınıflandıran makine öğrenmesi tabanlı bir sistem geliştirilmiştir.

## Yöntem ve Uygulama Adımları
1. **Veri Seti:** 5.572 adet gerçek SMS mesajından oluşan açık veri seti kullanılmıştır (`ham: 0`, `spam: 1`).
2. **Metin Vektörleştirme (TF-IDF):** Ham metinler `TfidfVectorizer` ile sayısal öznitelik vektörlerine dönüştürülmüştür.
3. **Veri Bölünmesi:** Veri seti **%80 Eğitim** ve **%20 Test** (1.115 mesaj) olarak ayrılmıştır.
4. **Model Eğitimi:** Metin sınıflandırma problemlerinde yüksek hız ve kararlılık sağlayan **Multinomial Naive Bayes (`MultinomialNB`)** algoritması kullanılmıştır.
5. **Değerlendirme:** Test verisi üzerinde doğruluk oranı ve hata matrisi hesaplanmıştır.

## Somut Çıktılar ve Bulgular
* **Doğruluk (Accuracy) Oranı:** **%96.23**
* **Hata Matrisi Sonuçları (1.115 Test Verisi):**
  * **Doğru Negatif (TN):** 966 (Normal mesajlar doğru tespit edildi)
  * **Yanlış Pozitif (FP):** 0 (Hiçbir normal mesaj yanlışlıkla spam olarak işaretlenmedi)
  * **Yanlış Negatif (FN):** 42 (Spam mesajlar normal olarak sınıflandırıldı)
  * **Doğru Pozitif (TP):** 107 (Spam mesajlar başarıyla yakalandı)

![Hata Matrisi](hata_matrisi.png)

## Sonuç ve Değerlendirme

### 1. Bulguların Beklenen Davranışla Karşılaştırılması
* **Beklenen Davranış:** TF-IDF öznitelik çıkarımı ve Multinomial Naive Bayes sınıflandırıcısı ile eğitilen modelin, belirgin anahtar kelimeler ("free", "win", "claim", "bonus" vb.) içeren istenmeyen mesajları yüksek oranda tespit etmesi; buna karşılık günlük normal mesajları yanlışlıkla spam olarak etiketlememesi (Yanlış Pozitif / FP oranının minimumda kalması) beklenmiştir.
* **Elde Edilen Bulgular:** Toplam 5.572 mesajlık veri setinin %20'sini oluşturan **1.115 test verisi** üzerinde yapılan değerlendirmede model **%96.23 doğruluk (accuracy)** oranına ulaşmıştır. Hata matrisi incelendiğinde:
  * **966** normal mesaj doğru şekilde "Normal" olarak sınıflandırılmıştır (Doğru Negatif - TN).
  * **0** normal mesaj yanlışlıkla "Spam" olarak işaretlenmiştir (Yanlış Pozitif - FP). Bu sonuç, modelin güvenli iletişimleri hiç engellemediğini ve bu açıdan beklenen davranışı tam olarak karşıladığını göstermektedir.
  * **107** spam mesaj başarıyla yakalanırken (Doğru Pozitif - TP), **42** adet spam mesaj "Normal" olarak sınıflandırılmıştır (Yanlış Negatif - FN). Bu durum, standart spam kalıplarının dışına çıkan ve belirgin anahtar kelime barındırmayan mesajların kelime frekansı tabanlı model tarafından gözden kaçırılabildiğini ortaya koymaktadır.

### 2. Sınırlılıklar
1. **Bağlam ve Kelime Sırası Eksikliği:** Kullanılan TF-IDF ve Naive Bayes yaklaşımı metni bir "kelime torbası" (Bag-of-Words) olarak ele alır. Kelimelerin cümle içindeki sıralamasını, dilbilgisel yapısını ve anlamsal bağlamını dikkate almadığı için dolaylı anlatım veya ironi içeren spam mesajları ayırt etmekte zorlanır.
2. **Gizlenmiş İfadelere Karşı Hassasiyet:** Spam göndericilerinin filtreleri aşmak için kullandığı kasıtlı yazım bozulmaları (örneğin *"free"* yerine *"fr33"* veya *"kazandınız"* yerine *"k@zandınız"* yazılması) model tarafından eğitim setinde görülmeyen tamamen farklı kelimeler olarak algılanır ve tespit başarımını düşürür.
3. **Veri Seti Dengesizliği ve Dil Bağımlılığı:** Kullanılan veri setinde normal mesajların sayısı spam mesajlara göre belirgin biçimde fazladır (dengesiz sınıf dağılımı). Ayrıca Türkçe gibi eklemeli dillerde kök bulma (stemming/lemmatization) ön işlemi uygulanmadığında aynı kelimenin farklı ek almış halleri ayrı öznitelikler gibi işlenerek modelin genelleme kapasitesini sınırlar.

### 3. Çıkarımlar
1. **Tek Başına Doğruluk (Accuracy) Metriğinin Yetersizliği:** Dengesiz veri setlerinde yüksek doğruluk oranı yanıltıcı olabilir. Spam tespit sistemlerinde önemli bir e-postayı yanlışlıkla spam kutusuna atmak (Yanlış Pozitif), bir spam mesajı kaçırmaktan (Yanlış Negatif) çok daha yüksek maliyetlidir; bu nedenle model başarımı mutlaka **Hata Matrisi**, **Kesinlik (Precision)** ve **Duyarlılık (Recall)** metrikleriyle birlikte değerlendirilmelidir.
2. **Hız ve Karmaşıklık Dengesi (Model Seçimi):** Multinomial Naive Bayes gibi klasik makine öğrenmesi algoritmaları düşük donanım kaynağıyla milisaniyeler içinde eğitim ve tahmin yapabilme avantajı sunar; ancak gizlenmiş metinleri ve bağlamsal ilişkileri yakalayabilmek için kelime gömme (Word Embeddings) veya Transformer tabanlı derin öğrenme modellerine (örneğin BERT) geçilmesi gerekmektedir.
3. **Veri Ön İşlemenin Doğrudan Etkisi:** Metin sınıflandırma problemlerinde modelin başarısı yalnızca seçilen algoritmaya değil, öncesinde uygulanan temizleme, normalizasyon ve dengeli veri hazırlama adımlarının kalitesine doğrudan bağlıdır.
