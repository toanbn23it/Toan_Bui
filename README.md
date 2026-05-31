# Hệ thống dự đoán rủi ro và tối ưu hóa chuỗi cung ứng nông sản

Dự án Machine Learning dùng dữ liệu vận hành chuỗi cung ứng nông sản để dự đoán mức rủi ro của từng lô hàng (`Low`, `Medium`, `High`) và đề xuất hành động tối ưu hóa như giảm lưu kho, giảm trễ vận chuyển, kiểm soát độ ẩm và ưu tiên logistics.

## Chức năng chính

- Nạp dữ liệu CSV từ `data/raw/agri_supplychain_resilience.csv` hoặc fallback sang `agri_supplychain_resilience.csv`.
- Làm sạch dữ liệu, tạo thêm feature về lợi nhuận, hao hụt, áp lực lưu kho, downtime và hiệu quả vận hành.
- Tạo nhãn rủi ro nghiệp vụ `risk_level` từ `risk_score`, sau đó huấn luyện pipeline gồm tiền xử lý dữ liệu, Random Forest, Logistic Regression và XGBoost nếu thư viện có sẵn.
- Lưu model tại `models/ensemble_model.pkl` và metrics tại `models/metrics.json`.
- Giao diện Streamlit để xem dashboard và dự đoán rủi ro cho một lô mới.

## Cấu trúc

```text
AgriSupplyChainProject/
├── app/                         # Streamlit dashboard và trang dự đoán
├── configs/config.yaml          # Cấu hình dữ liệu, feature, model
├── data/raw/                    # Dữ liệu gốc
├── data/processed/              # Dữ liệu đã xử lý
├── models/                      # Model và metrics sinh ra sau training
├── notebooks/                   # Notebook phân tích theo từng bước
├── src/                         # Mã nguồn ML pipeline
├── main.py                      # Train model nhanh
└── requirements.txt
```

## Cài đặt

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train model

```bash
python main.py
```

Hoặc:

```bash
python -m src.models.train
```

## Chạy giao diện

```bash
streamlit run app/streamlit_app.py
```

## Dữ liệu đầu vào

Các cột chính gồm:

- Thông tin lô: `batch_id`, `crop_type`, `region`, `season`, `quality_grade`, `supply_chain_stage`
- Vận hành: `transport_delay_hours`, `equipment_downtime_hours`, `storage_duration_days`
- Điều kiện bảo quản: `moisture_content_%`, `avg_temperature_celsius`, `climate_risk_level`
- Kinh tế: `input_cost_per_kg`, `final_market_price_per_kg`
- Nhãn có sẵn trong file mẫu: `model_predicted_risk`
- Nhãn dùng để train trong dự án: `risk_level`, được tính từ các yếu tố như hao hụt, trễ vận chuyển, downtime, lưu kho, độ ẩm, nhiệt độ, rủi ro khí hậu và resilience.

Ghi chú: cột `model_predicted_risk` trong file mẫu là nhãn đã được dự đoán sẵn và gần như không có quan hệ ổn định với các feature, nên accuracy khi train trực tiếp trên cột này chỉ quanh mức baseline. Project chuyển sang `risk_level` để mô phỏng nhãn nghiệp vụ có thể giải thích được.

## Hướng phát triển

- Thêm tối ưu tuyến vận chuyển theo chi phí và thời gian.
- Kết nối dữ liệu thời tiết theo vùng.
- Thêm cảnh báo realtime cho lô có rủi ro cao.
- So sánh thêm LightGBM, CatBoost và mô hình time-series nếu có dữ liệu theo thời gian.
