# Trực quan hóa điểm thi và độ bất định của dự đoán

Phân tích bộ dữ liệu Student Performance Factors bằng **Split Conformal Prediction** với **Ridge Regression** làm mô hình dự đoán điểm. Notebook khám phá mối liên hệ giữa điểm thi với giờ học, chuyên cần và tài nguyên học tập, sau đó so sánh khoảng dự đoán Fixed và Adaptive trên tập kiểm tra.

Trên 1.322 bản ghi kiểm tra, Fixed và Adaptive cùng bao phủ 1.177 điểm thi (89,03%). Độ rộng trung bình lần lượt là 1,38 và 1,50 điểm. Xem [bảng bao phủ và độ rộng](results/test_interval_metrics.csv) và [kết quả theo nhóm](results/test_subgroups.csv).

## Chạy lại

Dùng Python 3.13. Mở terminal tại thư mục repo.

**Windows PowerShell**

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py
~~~

**macOS hoặc Linux**

~~~sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py
~~~

Lệnh chạy notebook trong kernel mới, lưu output và tái tạo bảng kết quả cùng hình. Để thử một bản ghi khác, đổi **DEMO_POSITION** trong ô demo của notebook.

## Tệp dự án

| Tệp | Nội dung |
|---|---|
| [Student_Performance.ipynb](Student_Performance.ipynb) | Kiểm tra dữ liệu, EDA, quy trình Split Conformal, kiểm định và demo |
| [analysis.py](analysis.py) | Hàm phân tích, huấn luyện, hiệu chỉnh khoảng và vẽ biểu đồ |
| [data/](data/) | CSV đầu vào |
| [results/](results/) | Các bảng profiling, CV, kết quả test và kiểm tra độ nhạy |
| [figures/](figures/) | Biểu đồ PNG từ notebook |

## Nguồn

- Lai Ng., *Student Performance Factors*. [Kaggle](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors)
- J. Lei và cộng sự, *Distribution-Free Predictive Inference for Regression*. [Bài báo](https://doi.org/10.1080/01621459.2017.1307116)

ChatGPT (OpenAI) hỗ trợ soạn mã phân tích, thiết kế biểu đồ và soạn thảo nội dung.
