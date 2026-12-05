# MyTravelHelper

Trợ lý du lịch dùng model Hugging Face miễn phí chạy local (transformers, torch CPU) và giao diện Streamlit.

## Chức năng
- Phân tích cảm xúc review du lịch, kể cả theo khía cạnh (giá, dịch vụ, phòng, đồ ăn, vị trí, vệ sinh)
- Phân loại ý định và trích xuất thực thể từ yêu cầu người dùng
- Phát hiện chủ đề trong review
- Phân tích hàng loạt review từ file CSV

## Cài đặt và chạy
```bash
pip install -r requirements.txt
streamlit run app.py
```
Model được tải tự động vào cache Hugging Face ở lần chạy đầu.

## Cấu trúc
- `nlp_models.py` — tải model và các hàm phân tích
- `app.py` — giao diện Streamlit
- `MyTravelHelper.ipynb` — notebook trình bày quá trình xây dựng
- `requirements.txt` — thư viện cần cài
