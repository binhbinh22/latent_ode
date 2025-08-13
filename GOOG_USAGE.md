# GOOG Stock Price Prediction với Latent ODE

## Tổng quan

Dự án này được thiết lập để chạy task extrapolation trên dữ liệu cổ phiếu GOOG sử dụng model Latent ODE:
- **Dữ liệu**: GOOG stock prices (1257 điểm dữ liệu từ 2012-2017)
- **Task**: Extrapolation - sử dụng 20 ngày lịch sử để dự đoán 20 ngày tương lai
- **Chia dữ liệu**: Train 70%, Test 30%
- **Model**: Latent ODE với ODE-RNN encoder

## Cấu trúc Files

### Files chính đã tạo/sửa đổi:
1. **`lib/parse_datasets.py`** - Thêm data loader cho GOOG dataset
2. **`run_goog.py`** - Script đơn giản để chạy training
3. **`evaluate_goog.py`** - Script đánh giá model và tính metrics
4. **`train_and_evaluate_goog.py`** - Script hoàn chỉnh train + evaluate
5. **`create_sample_results.py`** - Tạo file CSV mẫu

### Files kết quả:
- **`kq.csv`** - File kết quả chính chứa metrics và tham số model
- **`kq_sample.csv`** - File mẫu với dữ liệu demo
- **`kq_template.csv`** - Template trống với headers

## Cách sử dụng

### 1. Chuẩn bị môi trường
```bash
# Cài đặt dependencies cần thiết
pip install torchdiffeq pandas scikit-learn

# Đảm bảo file GOOG.csv có mặt trong thư mục gốc
```

### 2. Chạy Training và Evaluation hoàn chỉnh
```bash
# Chạy với cấu hình mặc định
python3 train_and_evaluate_goog.py

# Chạy với tham số tùy chỉnh
python3 train_and_evaluate_goog.py \
    --timepoints 40 \
    --niters 200 \
    --n-samples 500 \
    --batch-size 32 \
    --lr 0.001 \
    --latents 10 \
    --rec-dims 20 \
    --output-csv kq.csv
```

### 3. Chỉ chạy Training
```bash
python3 run_goog.py
```

### 4. Chỉ chạy Evaluation (với model đã train)
```bash
python3 train_and_evaluate_goog.py \
    --skip-training \
    --model-path path/to/checkpoint.ckpt \
    --output-csv kq.csv
```

### 5. Chạy Evaluation với random weights
```bash
python3 evaluate_goog.py --output kq.csv
```

## Format File Kết quả (kq.csv)

File `kq.csv` chứa các cột sau:

| Cột | Mô tả |
|-----|-------|
| `symbol` | Mã cổ phiếu (GOOG) |
| `seq_len` | Số ngày lịch sử (20) |
| `pred_len` | Số ngày dự đoán (20) |
| `MSE` | Mean Squared Error |
| `MAE` | Mean Absolute Error |
| `latent_dims` | Kích thước không gian latent |
| `rec_dims` | Kích thước recognition network |
| `gen_layers` | Số layer trong generator ODE |
| `rec_layers` | Số layer trong recognition ODE |
| `units` | Số units per layer trong ODE func |
| `gru_units` | Số units trong GRU networks |
| `learning_rate` | Learning rate |
| `batch_size` | Batch size |
| `n_iterations` | Số iterations training |
| `noise_weight` | Trọng số noise |
| `timestamp` | Thời gian chạy |

## Ví dụ kết quả

```csv
symbol,seq_len,pred_len,MSE,MAE,latent_dims,rec_dims,gen_layers,rec_layers,units,gru_units,learning_rate,batch_size,n_iterations,noise_weight,timestamp
GOOG,20,20,156.789,8.234,10,20,2,2,50,50,0.001,32,200,0.01,2025-08-13 13:17:34
```

## Tham số Model chính

### Cấu hình mặc định:
- **Sequence length**: 20 ngày lịch sử
- **Prediction length**: 20 ngày tương lai  
- **Latent dimensions**: 10
- **Recognition dimensions**: 20
- **Generator layers**: 2
- **Recognition layers**: 2
- **Units per layer**: 50
- **GRU units**: 50
- **Learning rate**: 0.001
- **Batch size**: 32
- **Training iterations**: 200

### Điều chỉnh hiệu suất:
- Tăng `latents`, `rec_dims` để model phức tạp hơn
- Tăng `gen_layers`, `rec_layers` để network sâu hơn
- Giảm `learning_rate` nếu training không ổn định
- Tăng `niters` để train lâu hơn
- Điều chỉnh `batch_size` phù hợp với GPU memory

## Xử lý lỗi thường gặp

1. **ModuleNotFoundError: torchdiffeq**
   ```bash
   pip install torchdiffeq
   ```

2. **CUDA device mismatch**
   - Đã được fix trong `parse_datasets.py`
   - Đảm bảo tất cả tensors được move to device

3. **Out of memory**
   - Giảm batch size: `--batch-size 16`
   - Giảm số samples: `--n-samples 200`

## Mở rộng

Để thêm datasets khác:
1. Thêm case mới trong `parse_datasets.py`
2. Đảm bảo format dữ liệu tương tự GOOG
3. Cập nhật tham số `symbol` trong evaluation scripts

## Kết quả mong đợi

- **MSE**: Thường trong khoảng 100-200 (tùy thuộc cấu hình)
- **MAE**: Thường trong khoảng 5-15 USD
- **Training time**: 5-30 phút (tùy thuộc iterations và hardware)

File `kq.csv` sẽ được tạo/append sau mỗi lần chạy evaluation, cho phép so sánh các cấu hình khác nhau. 