# BBC News Classification

Hocanın verdiği BBC haber veri seti üzerinde yaptığım dönem projesi. Ödevin amacı, eldeki 1.490 haberi 5 kategoriye (`business`, `entertainment`, `politics`, `sport`, `tech`) ayırırken hem geleneksel makine öğrenmesi hem de güncel derin öğrenme yöntemlerini deneyip aralarındaki farkı görmekti.

## Veri ve Ön İşleme

Veri setinde eksik değer yoktu ve kategori dağılımları oldukça dengeliydi. Metinler genelde 200-600 kelime civarında. Klasik modele sokmadan önce metinleri küçük harfe çevirip noktalama işaretlerini ve gereksiz boşlukları temizledim.

## Denediğim Yöntemler ve Sonuçlar

Veriyi `%80` eğitim, `%20` test olacak şekilde böldüm ve iki farklı model eğittim:

* **Geleneksel Yöntem (TF-IDF + Logistic Regression):** En önemli 5.000 kelime ve İngilizce stop-words filtresiyle TF-IDF uyguladım. Model saniyeler içinde eğitildi ve test setinde **%96.64** doğruluk verdi. Özellikle `sport` kategorisinde 0.99 F1-skoruna ulaştı.
* **Derin Öğrenme (DistilBERT):** `distilbert-base-uncased` modelini `max_length=256` ile 2 epoch eğittim. Test doğruluğu **%96.98** çıktı, `politics` sınıfında 1.00 precision yakaladı.

## Kısaca Ne Gördüm?

Haber metinleri gibi belli kelimelerin öne çıktığı bir veri setinde TF-IDF + Logistic Regression ikilisi bile %96'nın üzerine çok rahat çıkabiliyor. DistilBERT doğruluğu bir tık yukarı taşısa da eğitim süresi ve kaynak tüketimi çok daha fazla. Yani her problemde doğrudan ağır modellere gitmek yerine önce basit ve hızlı yöntemleri denemek mantıklıymış.

## Kullanılan Kütüphaneler

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, PyTorch, Hugging Face `transformers`
