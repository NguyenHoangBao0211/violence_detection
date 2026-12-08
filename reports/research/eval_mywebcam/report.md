# Đánh giá trên manifest_eval.csv (split=test)

Commit 5b70b56fc6c4c5bbd8580c4eee4f0a7c6b30820a (có thay đổi chưa commit); manifest SHA-256 9e249affbfb1; luật đa số như trang tải lên.

| Checkpoint | n | Acc. [KTC] | Prec. | Rec. [KTC] | Spec. [KTC] | F1 [KTC bootstrap] |
| --- | --- | --- | --- | --- | --- | --- |
| base_best.pt | 575 | 0.588 [0.547; 0.627] | 0.562 | 0.449 [0.390; 0.509] | 0.705 [0.652; 0.753] | 0.499 [0.000; 0.642] |

base_best.pt theo session_id:

| session_id | n | Acc. | Rec. | Spec. |
| --- | --- | --- | --- | --- |
| nv_webcam_20261001_203229 | 56 | 0.786 | nan | 0.786 |
| nv_webcam_20261001_204819 | 256 | 0.688 | nan | 0.688 |
| v_webcam_20261001_203327 | 23 | 0.609 | 0.609 | nan |
| v_webcam_20261001_212303 | 240 | 0.433 | 0.433 | nan |
