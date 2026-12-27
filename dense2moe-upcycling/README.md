# Dense → MoE: Küçük Bir Dil Modelinde Sparse Upcycling

**Kolektif Öğrenme 2026/1, Proje 6:** Dense bir modeli MoE (Mixture of Experts) modeline dönüştürmek ve dense hali ile başarı karşılaştırması yapmak.

Bu çalışmada Qwen2.5-0.5B-Instruct modelinin her katmanındaki FFN bloğu 4 uzmana kopyalandı ve önüne bir router eklendi (*sparse upcycling*). Dense ve MoE modeller çoktan seçmeli soru-cevap görevlerinde aynı koşullarda eğitilip karşılaştırıldı. Deneylerde LoRA ve tam eğitim, tek alanlı ve çok alanlı veri, farklı uzman sayıları, top-k değerleri, yük dengeleme katsayıları ve epoch sayıları denendi. Ana karşılaştırmalar 3 farklı seed ile tekrarlandı ve eşleştirilmiş McNemar testiyle değerlendirildi.

## Ana bulgular

1. **Dönüşüm modelin davranışını koruyor.** Dönüşümden hemen sonra MoE modeli 1.221 test sorusunun hiçbirinde dense modelden farklı tahmin yapmadı (ikisi de %54,30).
2. **Eğitim her koşumda başarıyı artırdı:** zero-shot %54,30'dan yaklaşık %68–70'e.
3. **Bu ölçekte MoE, dense'e göre anlamlı bir kazanç sağlamadı.** En iyi MoE ayarı dense'in 0,38 puan önünde ama fark anlamlı değil (McNemar p = 0,45). Buna karşılık MoE yaklaşık 3 kat eğitim süresi ve 2,4 kat bellek gerektirdi. Tam eğitimde ve çok alanlı veride dense hafif ama tutarlı biçimde önde.
4. **Yük dengeleme kaybı yönlendirmeyi belirgin şekilde dengeliyor.** Katsayı 0 → 0,01 → 0,1 için katman başına en büyük uzman payı 0,63 → 0,50 → 0,36 (dengeli dağılım = 0,25).
5. **Görev veri açısından sınırlı.** Daha fazla kapasite (LoRA r64, 8 uzman, tam eğitim) ve daha uzun eğitim (3–4 epoch) başarıyı artırmıyor, aşırı öğrenmeye yol açıyor.
6. **Router veri setlerine göre uzmanlaşmıyor.** Çok alanlı deneyde üç veri setinin uzman kullanım dağılımları neredeyse aynı (Jensen–Shannon ıraksaması ≤ 0,022).

### Sonuç tablosu

| Veri | Model | Yöntem | Test doğruluğu (%), 3 seed |
|---|---|---|---|
| CommonsenseQA | Dense (zero-shot) | – | 54,30 |
| CommonsenseQA | Dense | LoRA r16 | 68,74 ± 1,02 |
| CommonsenseQA | MoE 4 uzman, top-2, aux 0,1 | LoRA r16 | 69,12 ± 1,19 |
| CommonsenseQA | Dense | Tam eğitim | 67,46 ± 0,80 |
| CommonsenseQA | MoE 4 uzman, top-2, aux 0,1 | Tam eğitim | 65,19 ± 2,92 |
| Çok alanlı (CSQA + ARC-Easy + OBQA) | Dense | LoRA r16 | 74,27 ± 0,25 |
| Çok alanlı (CSQA + ARC-Easy + OBQA) | MoE 4 uzman, top-2, aux 0,1 | LoRA r16 | 73,71 ± 0,32 |

Bütün tablolar `sonuclar/tablolar/` klasöründe, figürler `sonuclar/figurler/` klasöründe.

![Ana karşılaştırma](sonuclar/figurler/fig1_ana_karsilastirma.png)

## Yöntem

| | |
|---|---|
| **Taban model** | `Qwen/Qwen2.5-0.5B-Instruct` (494 M parametre, 24 katman) |
| **Dönüşüm** | Her katmanda FFN → 4 uzman (birebir kopya) + router (`nn.Linear(896, 4)`), top-k yönlendirme, ağırlıklar toplamı 1'e normalize |
| **MoE boyutu** | 1.435 M toplam, 808 M token başına aktif parametre (4 uzman, top-2) |
| **Yük dengeleme** | Switch Transformer kaybı, `E · Σ fᵢ·Pᵢ` |
| **Eğitim** | LoRA (r=16, sadece FFN katmanları, router tam eğitilir) veya tam eğitim (lr 1e-5, router lr 2e-4); 2 epoch, batch 16, bf16 |
| **Görev formatı** | Soru ve şıklar sohbet şablonuyla veriliyor; model yalnızca cevap harfini üretiyor, kayıp sadece bu token üzerinde |
| **Değerlendirme** | Şık harflerinin logit'leri arasından argmax; şık karıştırma testi; tahmin dağılımı; eşleştirilmiş McNemar testi |
| **Veri** | CommonsenseQA (eğitim 9.241 / dev 500 / test 1.221). Çok alanlı deneyde + ARC-Easy + OpenBookQA (eğitim 16.449 / test 4.097) |

Resmi CommonsenseQA test setinin cevapları yayınlanmadığı için resmi doğrulama seti test olarak kullanıldı; hiperparametre seçimi için eğitim setinden ayrı bir 500 soruluk dev seti ayrıldı.

**Şık sırası kontrolü:** Model sadece harf ürettiği için "şık sırasını ezberleyebilir mi?" sorusu her adımda test edildi. Eğitimde şıkların sırası her epoch'ta rastgele karıştırıldı; değerlendirmede şıklar karıştırıldığında doğruluk değişmedi. Zero-shot modeldeki B harfi yanlılığı (%32,7) eğitimden sonra kayboldu (`fig6_tahmin_dagilimi`).

## Depo yapısı

```
├── src/                    Kodun son hali
│   ├── ortak.py            Veri yükleme, prompt, değerlendirme, eğitim döngüsü
│   ├── moe.py              UpcycledMoE modülü, upcycle(), yük dengeleme, yönlendirme istatistikleri
│   ├── deney.py            Tek koşum (kur → dönüştür → eğit → değerlendir → kaydet), McNemar testi
│   └── rapor_cikti.py      Rapor tabloları ve figürleri
├── notebooks/              Colab notebook'ları (adım adım, her biri kendi içinde çalışır)
│   ├── adim1_veri_ve_zeroshot.ipynb       Veri, baz çizgileri, zero-shot, şık sırası kontrolleri
│   ├── adim2_dense_lora.ipynb             Dense LoRA eğitimi
│   ├── adim3_moe_lora.ipynb               MoE dönüşümü, eşdeğerlik testi, MoE LoRA eğitimi
│   ├── adim4_deneyler.ipynb               Seed tekrarları, aux katsayısı, uzman sayısı/top-k, dense r64
│   ├── adim5_seed_epoch_tam_egitim.ipynb  aux 0,1 seed doğrulaması, epoch deneyi, tam eğitim
│   ├── adim6_cok_alanli.ipynb             Çok alanlı veri ile ön kayıtlı son deney
│   └── adim7_rapor_tablolari.ipynb        Rapor tabloları ve figürleri
├── sonuclar/
│   ├── tablolar/           CSV (noktalı virgülle ayrılmış) ve LaTeX tablolar
│   ├── figurler/           PDF ve PNG figürler
│   └── ham/                Koşumların ham sonuç dosyaları (JSON)
└── requirements.txt
```

Notebook'lar kendi içinde çalışacak şekilde yazıldı: her biri o adımda kullanılan `ortak.py` / `moe.py` / `deney.py` sürümünü `%%writefile` ile oluşturuyor. Kod adımlar boyunca geriye dönük uyumlu biçimde genişletildi; `src/` klasöründeki dosyalar en son sürüm.

## Çalıştırma

Bütün deneyler Google Colab'da çalıştırıldı. Notebook'ları sırayla çalıştırmak yeterli; sonuçlar Google Drive'da `MyDrive/dense2moe/` altına kaydediliyor.

| Notebook | GPU | Yaklaşık süre |
|---|---|---|
| adim1 | L4 / T4 | 5 dk |
| adim2 | L4 | 5 dk |
| adim3 | L4 | 15 dk |
| adim4 (15 koşum) | L4 | 2,5 saat |
| adim5 (14 koşum) | A100 80 GB veya G4 (tam eğitim ~29 GB) | 1,5 saat |
| adim6 (6 koşum) | L4 | 1,5 saat |
| adim7 | CPU | birkaç dakika |

Deney notebook'ları (adim4–6) kesintiye dayanıklı: tamamlanan her koşum Drive'a yazılıyor ve tekrar çalıştırıldığında atlanıyor.

Yerelde çalıştırmak için:
```bash
pip install -r requirements.txt
```

**Yeniden üretilebilirlik:** Veri bölmeleri sabit seed (42) ile yapılıyor. Koşumlar `seed ∈ {0, 1, 2}` ile tekrarlandı; seed LoRA ve router başlangıç ağırlıklarını ve veri karıştırma sırasını belirliyor. GPU hesaplamalarındaki küçük deterministik olmayan farklar nedeniyle sonuçlar birkaç onda bir puan değişebilir.

## Kısıtlar

- Tek bir taban model (0,5B) ve küçük ölçekli veri (~10–16 bin soru) kullanıldı. Upcycling'in fayda gösterdiği çalışmalar çok daha büyük modeller ve milyarlarca token'lık eğitimler içeriyor.
- MoE katmanı uzmanları sırayla çalıştıran basit bir PyTorch uygulaması; süre ölçümleri optimize edilmiş MoE çekirdeklerini yansıtmıyor.
- Koşumlar farklı GPU'larda (L4, A100) yapıldı; süre karşılaştırmaları yalnızca aynı GPU'daki koşumlar arasında anlamlı.
- Dense LoRA r64 için öğrenme oranı ayrıca ayarlanmadı; r64'ün r16'dan zayıf kalması bundan kaynaklanıyor olabilir.

## Kaynaklar

- Jacobs, R. A., Jordan, M. I., Nowlan, S. J., Hinton, G. E. (1991). Adaptive Mixtures of Local Experts. *Neural Computation*.
- Shazeer, N. ve ark. (2017). Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. *ICLR*.
- Lepikhin, D. ve ark. (2021). GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding. *ICLR*.
- Fedus, W., Zoph, B., Shazeer, N. (2022). Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. *JMLR*.
- Komatsuzaki, A. ve ark. (2023). Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints. *ICLR*.
- Jiang, A. Q. ve ark. (2024). Mixtral of Experts. *arXiv:2401.04088*.
- Hu, E. J. ve ark. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR*.
- Qwen Team (2024). Qwen2.5 Technical Report. *arXiv:2412.15115*.
- Talmor, A. ve ark. (2019). CommonsenseQA: A Question Answering Challenge Targeting Commonsense Knowledge. *NAACL*.
- Clark, P. ve ark. (2018). Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge. *arXiv:1803.05457*.
- Mihaylov, T. ve ark. (2018). Can a Suit of Armor Conduct Electricity? A New Dataset for Open Book Question Answering. *EMNLP*.
- McNemar, Q. (1947). Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages. *Psychometrika*.

## Yapay zekâ kullanımı

Bu projenin kod yazımında ve deney tasarımında bir yapay zekâ asistanından (Claude) yardım alındı. Kodlar her adımda önce küçük bir modelle test edildi, sonuçlar istatistiksel testlerle kontrol edildi. Ayrıntılar ders kapsamında teslim edilen YZ kullanım raporunda ve analizinde yer alıyor.
