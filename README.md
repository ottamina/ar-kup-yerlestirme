# AR Küp Yerleştirme Uygulaması

Bu proje, bilgisayar kamerası üzerinden alınan gerçek zamanlı video akışı üzerinde el hareketleriyle sanal izometrik küpler yerleştirilmesine ve yönetilmesine olanak tanıyan bir artırılmış gerçeklik (AR) uygulamasıdır. Yapay zeka destekli bir "vibe coding" çalışması ve bir hafta sonu projesi olarak geliştirilmiştir.

Uygulama, kullanıcının el hareketlerini tespit etmek için bilgisayarlı görü modelleri kullanır ve tespit edilen hareketlere göre ekrana dinamik 3D görünümlü izometrik küpler çizer.

## Özellikler

* **El Hareketi ile Küp Ekleme:** Başparmak ve işaret parmağının birleştirilmesi (pinch hareketi) ile ekranda belirlenen konuma anlık olarak küp yerleştirilir.
* **Hizalama ve Yapışma (Snap) Desteği:** Yeni yerleştirilecek küp mevcut bir küpe yaklaştırıldığında otomatik olarak hizalanır ve komşu yüzeylere kilitlenir.
* **Renk Paleti Değiştirme:** Başparmak ve orta parmağın birleştirilmesiyle yerleştirilecek küplerin renk paleti (Teal, Kırmızı, Turuncu, Mor, Yeşil, Pembe) anlık olarak değiştirilebilir.
* **Hayalet Küp Göstergesi:** Küpün yerleştirilmeden önce nereye oturacağını ve hangi renkte olacağını gösteren yarı saydam bir önizleme küpü ekranda belirir.
* **Geri Alma ve Temizleme:** Son eklenen küpü geri alma veya ekrandaki tüm küpleri tek seferde silme kontrolleri mevcuttur.

## Kullanılan Kütüphaneler ve Rolleri

Projede kullanılan ana kütüphaneler ve üstlendikleri işlevler aşağıda açıklanmıştır:

### 1. OpenCV (opencv-python)
OpenCV, görüntü işleme ve bilgisayarlı görü alanında popüler bir kütüphanedir. Bu projede aşağıdaki amaçlarla kullanılmıştır:
* **Kamera Erişimi:** Bilgisayarın varsayılan kamerasından (webcam) gerçek zamanlı video akışının alınması.
* **Görüntü Manipülasyonu:** Kamera görüntüsünün yatay olarak aynalanması (flip) ve renk uzayı dönüşümleri (BGR'den RGB'ye).
* **Görselleştirme ve Çizim:** İzometrik küplerin yüzlerinin çokgenler (polygons) şeklinde çizilmesi, el eklem noktalarının gösterilmesi, kılavuz çizgilerinin çizilmesi ve ekrandaki bilgi panellerinin (GUI) oluşturulması.
* **Klavye Kontrolleri:** Kullanıcının klavyeden girdiği girdi komutlarının ('q', 'z', 'c') yakalanması.

### 2. MediaPipe (mediapipe)
MediaPipe, Google tarafından geliştirilen, cihaz üzerinde çalışan yapay zeka ve makine öğrenimi tabanlı bir multimedya işleme kütüphanesidir. Projedeki temel rolü şudur:
* **El Eklem Noktası Tespiti (Hand Landmarker):** Kamera görüntüsündeki eli tespit ederek 21 adet 3 boyutlu eklem koordinatını (landmarks) gerçek zamanlı ve düşük gecikmeyle çıkarır.
* **Hareket Algılama:** Başparmak, işaret parmağı ve orta parmak uçlarının (4, 8 ve 12 numaralı eklem noktaları) koordinatlarını takip ederek el hareketlerini (kıstırma/pinch) hesaplar.

### 3. NumPy (numpy)
NumPy, Python'da bilimsel hesaplamalar ve matris işlemleri için kullanılan temel kütüphanedir.
* Çokgen çizimlerinde (OpenCV'nin `fillPoly` fonksiyonu için) köşe koordinatlarının matris biçiminde depolanması ve biçimlendirilmesi amacıyla kullanılmıştır.

## Kontroller

Uygulama çalışırken kamera karşısında elinizi göstererek aşağıdaki komutları uygulayabilirsiniz:

* **Küp Yerleştirme:** Başparmak ve işaret parmağınızı birleştirin.
* **Renk Değiştirme:** Başparmak ve orta parmağınızı birleştirin.
* **Geri Alma (Undo):** Klavyeden `z` tuşuna basarak son yerleştirdiğiniz küpü silebilirsiniz.
* **Tümünü Silme (Clear):** Klavyeden `c` tuşuna basarak yerleştirilen tüm küpleri temizleyebilirsiniz.
* **Çıkış (Exit):** Klavyeden `q` tuşuna basarak uygulamayı kapatabilirsiniz.

## Kurulum ve Çalıştırma

### Gereksinimler

* Python 3.8 veya üzeri sürüm
* Bilgisayara bağlı bir web kamerası

### Adımlar

1. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install -r requirements.txt
   ```

2. Proje dizininde `hand_landmarker.task` model dosyasının bulunduğundan emin olun. (Bulunmuyorsa Google MediaPipe Hand Landmarker model dosyasını indirip bu dizine yerleştirin).

3. Uygulamayı çalıştırın:
   ```bash
   python hand_gesture.py
   ```

---
Bu çalışma yapay zeka destekli bir vibe coding ve hafta sonu projesidir.
