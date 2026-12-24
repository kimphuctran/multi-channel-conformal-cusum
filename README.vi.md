# Biểu đồ CUSUM conformal ba kênh với mẫu tham chiếu cố định

[English](README.md) · [Français](README.fr.md) · [Nederlands](README.nl.md) · **Tiếng Việt**

Kim Phuc Tran · **Đang chỉnh sửa theo phản biện**

*A Fixed Multi-Channel Conformal Residual Cumulative Sum Chart for Robust Monitoring of Machine-Learning Residuals*

Sai số dự báo có thể dịch lên, dịch xuống hoặc phân tán hơn dù trung bình không đổi. Biểu đồ tích lũy bằng chứng từ ba dạng điểm số dựa trên phần dư dương, phần dư âm và trị tuyệt đối của phần dư so với một mẫu tham chiếu cố định. Một giới hạn kiểm soát chung được hiệu chuẩn cho giá trị lớn nhất trong ba kênh.

## Ví dụ nhỏ

Chạy từ thư mục gốc trên Linux với Python 3.12 và g++ hỗ trợ C++17 cùng OpenMP. Lần đầu chạy, chương trình sẽ biên dịch các mô-đun tính toán tại máy.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python example.py
```

Ví dụ in thời gian trung bình đến khi báo động của năm biểu đồ với quá trình Student t ổn định và khi có dịch chuyển dương. Mỗi điều kiện có 1.000 quỹ đạo hiệu chuẩn và 2.000 quỹ đạo đánh giá nên ước lượng dao động nhiều hơn trong nghiên cứu đầy đủ.

## Kiểm tra mã tính toán

```bash
python test_engine.py
python vovk_comparison/test_engine.py
```

Các phép kiểm tra bao gồm điểm số, trường hợp đồng hạng, thời điểm dừng, hiệu chuẩn và giới hạn an toàn. Bộ thứ hai kiểm tra phép so sánh với cách cập nhật thứ hạng tuần tự.

## Chạy toàn bộ nghiên cứu

Chạy đúng thứ tự để dùng lại các ngưỡng đã hiệu chuẩn. Mỗi kịch bản dùng 200.000 quỹ đạo hiệu chuẩn và 200.000 quỹ đạo đánh giá, đòi hỏi nhiều thời gian xử lý trên CPU.

```bash
python rerun_200k.py --workers 2 --threads 4
python benchmark/prepare_data.py
CHART_THREADS=4 python benchmark/run_benchmark.py
python audit_200k.py --threads 4
python vovk_comparison/run_comparison.py --threads 4
python vovk_comparison/audit_results.py
```

Chương trình tải và kiểm tra dữ liệu của Brooks, Pope và Marcolini. Khi ngoại tuyến, đặt `airfoil_self_noise.dat` trong `benchmark/data/`. Thí nghiệm lấy mẫu lại phần dư của mô hình rừng ngẫu nhiên trên tập kiểm tra, không giả định các phép đo ban đầu có thứ tự thời gian.

[Airfoil Self-Noise · UCI](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise)

- `results/simulation_results.csv`
- `benchmark/results.csv`
- `vovk_comparison/results/results.csv`

So sánh gồm hai CUSUM conformal Simple Jumper và ba biến thể CAO. Dùng cùng trình biên dịch và thư viện chuẩn nếu cần đối chiếu từng lần lấy mẫu. Chỉ dùng `--resume` với cùng cấu hình và phiên bản mã nguồn.
