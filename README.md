# ctxonce-lab

**Convolution địa chỉ-theo-nội-dung (content-addressed) trên một cohort
chuỗi gần giống nhau, exact tuyệt đối**: gán nhãn mỗi activation bằng
đúng nội dung đầu vào trong receptive field của nó, tính mỗi nhãn phân
biệt một lần cho mỗi lớp, và đo xem cách đó thật sự tiết kiệm bao nhiêu
— theo cỡ cohort, hình học biến thể, kiến trúc mạng và các baseline
cửa sổ — bằng số học `Fraction` và oracle dense độc lập.

Lấy cảm hứng từ *Computing Each Sequence Context Once: Content-Addressed
Convolution for Cohort-Scale Genomic Sequence Models* (Yang, Liu, Jiang,
Chen, Yin, Shi, Jin, arXiv:2612.37554, nộp 22/12/2026) — ContextOnce gán
nhãn nguyên cho mỗi activation theo nội dung sequence trong receptive
field, tính mỗi nhãn một lần mỗi lớp, exact như dense; tác giả báo cáo
ChromBPNet trên 6.404 haplotype nhanh 15,6 lần whole-window
deduplication đã biên dịch. **Lab này chỉ đọc abstract**, không tái lập
hệ thống/số liệu của tác giả; mô hình, quy tắc gán nhãn, mô hình chi
phí và baseline dưới đây do lab tự định nghĩa tường minh.

## Mô hình của lab

- Cohort: các chuỗi trên bảng chữ cái 4 ký tự (kiểu DNA), sinh từ một
  reference cộng SNV/indel. Mạng convolution valid (không padding):
  mỗi lớp có kernel `k`, dilation `d`, `cin → cout` kênh; trọng số
  `Fraction`, kích hoạt ReLU — mọi activation là vector `Fraction`
  exact. Kiến trúc mặc định `(5,1,8), (5,2,8), (3,4,8)`, receptive
  span 20.
- **Nhãn** của activation ở lớp `l+1` vị trí `p` là bộ nhãn của các vị
  trí con nó đọc (đệ quy; nhãn lớp 0 là ký tự). Hai activation trùng
  nhãn ⟺ nội dung đầu vào trong receptive field của chúng giống hệt
  nhau — kiểm chứng hai chiều với oracle lấy chuỗi con literal — nên
  giá trị của chúng bằng nhau với *mọi* lựa chọn trọng số. Sơ đồ
  content-addressed tính mỗi nhãn phân biệt một lần mỗi lớp trên toàn
  cohort, gather giá trị con theo nhãn.
- Baseline: whole-window deduplication (cửa sổ chỉ dùng lại khi trùng
  toàn bộ) và reuse so với reference (cửa sổ miễn phí nếu bằng cửa sổ
  reference cùng offset). Bộ dự đoán kích thước plan chỉ từ vị trí biến
  thể, giả định mọi context của reference đều phân biệt và mọi context
  chứa biến thể đều mới. Mô hình chi phí split-by-tap: tách tích ma
  trận theo từng tap chỉ nhân các nhãn con phân biệt thật sự nuôi tap
  đó, cộng chi phí cộng dồn `D·k·cout`.

## Phát hiện chính (số liệu từ `benchmarks/bench.py`, seed cố định)

- **Exact tuyệt đối, không phải xấp xỉ**: chênh lệch lớn nhất so với
  oracle dense bằng đúng 0 (`Fraction`) trên mọi cohort/kiến trúc đã
  kiểm, kể cả chuỗi không liên quan và haplotype có indel. L=200, 50
  haplotype × 3 SNV: nhãn phân biệt/tổng theo lớp 576/9.996,
  1.788/9.588, 2.542/9.180; tổng multiply-add giảm 5,58 lần.
- **Lợi ích tăng theo cỡ cohort nhưng bão hòa theo lớp nông**: lớp đỉnh
  L=500, 2 SNV/haplotype, tỉ lệ tổng/phân biệt 1,84 lần (H=1) → 11,45
  (H=100) → 15,04 (H=400), trong khi nhãn phân biệt mỗi haplotype giảm
  261 → 31,9. Lớp 1 bị chặn cứng bởi không gian nhãn: nhãn là 5-mer
  nên tối đa 4⁵ = 1.024 nhãn phân biệt bất kể cohort — H=400 × 5 SNV
  chạm 1.023/198.896, tức lớp nông gần như miễn phí ở quy mô cohort,
  còn lớp sâu (context dài 21) vẫn tăng gần tuyến tính.
- **Hình học biến thể quyết định, không phải số biến thể**: 100
  haplotype × 2 SNV ở vị trí riêng cho 4.235 nhãn đỉnh phân biệt, cùng
  2 vị trí chung cho mọi haplotype chỉ còn 606, 100 bản sao của một
  haplotype là 522 (bản sao thêm không tốn gì). Một haplotype 10 SNV
  cụm lại tốn 510 nhãn đỉnh so với 690 khi rải đều — receptive field
  chồng nhau thì chia sẻ. Một SNV đơn độc cộng đúng `span + 1` nhãn
  đỉnh mới (span 12 → 13, span 20 → 21, span 60 → 61) bất kể kernel/
  dilation/depth tạo ra span đó thế nào; ngoại lệ duy nhất là lớp nông
  bão hòa, nơi 5-mer của chính reference đã trùng nhau.
- **Indel không phá chia sẻ**: chèn 3 base tốn 502 nhãn đỉnh, ngang 3
  SNV cùng chỗ (503) — nhãn theo nội dung nên context hạ nguồn vẫn
  khớp context reference ở offset đã dịch; không cần alignment đúng
  như abstract khẳng định, và lab đo được cơ chế. Ngược lại reverse
  complement chia sẻ đúng 0 ở lớp sâu (960/960) và chuỗi không liên
  quan cũng 0: chia sẻ là của nội dung thật, không phải của vị trí.
- **Baseline cửa sổ thua xa**: cùng cohort ở trên, whole-window dedup
  cửa sổ 64 chỉ giảm 1,50 lần và reuse-so-reference 1,45 lần, so với
  5,58 lần của content-addressed theo lớp — một SNV làm hỏng mọi cửa
  sổ chứa nó ở bề rộng cửa sổ đầy đủ, trong khi nhãn theo lớp chỉ hỏng
  đúng `span + 1` context mỗi lớp.
- **Dự đoán kích thước plan từ vị trí biến thể luôn ước lượng thừa**:
  reference ngẫu nhiên dự đoán [914, 1.921, 2.729] so thực tế
  [576, 1.788, 2.542] (va chạm nhãn lớp nông + context biến thể trùng
  context sẵn có); reference tuần hoàn chu kỳ 2 dự đoán
  [383, 627, 830] so thực tế [33, 95, 167] — giả định "mọi context
  reference phân biệt" sụp trên sequence lặp/low-complexity, đúng nơi
  genome thật có nhiều repeat.
- **Split-by-tap thắng khi nhãn con ít hơn nhãn cha, thua khi không**:
  cohort liên quan split rẻ hơn unsplit 4,04/2,54/1,27 lần theo lớp;
  chuỗi không liên quan lớp đỉnh split *đắt hơn* (0,89 lần) vì mọi
  nhãn con đều phân biệt và chi phí cộng dồn thành thuần overhead —
  quy tắc chọn theo lớp có điểm giao thật, đo được từ tỉ lệ nhãn
  con/nhãn cha.
- Census nhị phân tuần hoàn: reference `0101…` dài 16 cộng toàn bộ 16
  mutant một điểm cho chỉ 8 nhãn lớp 1 và 16 nhãn lớp 2 trên
  238/170 activation — sequence lặp nén gần như toàn bộ cohort.

## Chạy

```bash
python3 -m unittest discover -s tests   # 20 test
python3 -m benchmarks.bench             # 8 bảng số liệu
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## English summary

Exact small-scale study of content-addressed convolution over a cohort
of near-identical sequences, inspired by ContextOnce
(arXiv:2612.37554, abstract only). Each activation is labelled by the
exact input content of its receptive field (recursively, by child
labels) and each distinct label is evaluated once per layer with
Fraction arithmetic. Findings: the scheme is bit-exact vs a dense
oracle (max diff 0); top-layer saving grows with cohort size
(1.84x at H=1 to 15.04x at H=400) while shallow layers saturate at
their label-space cap (4^5 = 1024); variant geometry dominates variant
count (shared positions 606 vs private 4,235 distinct top labels; one
SNV adds exactly span+1 labels); a 3-base insertion costs the same as
3 SNVs (502 vs 503) because content labels are shift-invariant, while
reverse complement shares nothing; whole-window deduplication only
saves 1.50x vs 5.58x layer-wise; predicting plan size from variant
positions alone always overestimates, catastrophically on periodic
references; split-by-tap wins only when child labels are fewer than
parent labels.

## Giấy phép

MIT — xem `LICENSE`.
