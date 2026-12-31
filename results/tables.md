# Tables

Written by `python -m indiclora.report` from the stored answers.

## Test

| System | Macro-F1 | Accuracy | Gain of LoRA 8,000 | Gain of LoRA all rows | Gain of LoRA all + chat rows | Same, accuracy | Hindi acc. | Telugu acc. |
|---|---|---|---|---|---|---|---|---|
| Majority label | 0.2 [0.2, 0.3] | 7.0 [6.1, 8.0] | +74.3 [+72.4, +76.6] | +78.9 [+76.8, +81.3] | +80.4 [+78.4, +82.6] | +76.2 [+74.7, +77.7] | 7.0 | 7.0 |
| Zero-shot, best prompt | 18.9 [17.7, 20.0] | 23.7 [22.4, 25.0] | +55.7 [+53.8, +57.8] | +60.2 [+58.3, +62.6] | +61.7 [+59.7, +63.9] | +59.6 [+58.1, +61.1] | 31.2 | 16.1 |
| 8 fixed examples | 20.0 [18.8, 21.2] | 22.9 [21.6, 24.1] | +54.6 [+52.6, +56.7] | +59.1 [+57.0, +61.5] | +60.6 [+58.5, +62.8] | +60.4 [+58.9, +61.9] | 28.5 | 17.2 |
| 8 nearest examples | 70.6 [68.5, 72.9] | 74.2 [72.9, 75.6] | +4.0 [+2.3, +5.7] | +8.5 [+6.8, +10.4] | +10.1 [+8.3, +11.8] | +9.0 [+7.9, +10.2] | 77.7 | 70.7 |
| TF-IDF + LR, 8,000 rows | 71.5 [69.8, 73.5] | 76.7 [75.6, 77.9] | +3.1 [+1.5, +4.7] | +7.6 [+6.0, +9.3] | +9.2 [+7.4, +10.8] | +6.5 [+5.6, +7.5] | 77.1 | 76.4 |
| e5 + LR, 8,000 rows | 75.0 [73.1, 77.3] | 78.9 [77.8, 80.1] | -0.4 [-1.8, +1.0] | +4.1 [+2.8, +5.5] | +5.6 [+4.0, +7.2] | +4.3 [+3.4, +5.3] | 80.7 | 77.1 |
| TF-IDF + LR, all rows | 78.0 [76.0, 80.0] | 81.3 [80.1, 82.5] | -3.4 [-5.1, -1.7] | +1.1 [-0.5, +3.1] | +2.6 [+1.0, +4.4] | +1.9 [+1.0, +2.9] | 81.7 | 81.0 |
| e5 + LR, all rows | 78.9 [76.8, 81.4] | 81.5 [80.3, 82.7] | -4.4 [-6.1, -2.7] | +0.2 [-1.3, +1.7] | +1.7 [+0.2, +3.0] | +1.7 [+0.7, +2.7] | 83.3 | 79.8 |
| **LoRA, 8,000 rows** | 74.6 [72.7, 76.8] | 78.7 [77.5, 79.9] |  | +4.5 [+3.3, +5.9] | +6.0 [+4.7, +7.4] | +4.6 [+3.9, +5.3] | 80.4 | 77.1 |
| **LoRA, all rows** | 79.1 [77.1, 81.5] | 83.0 [81.8, 84.2] | -4.5 [-5.9, -3.3] |  | +1.5 [+0.2, +2.7] | +0.3 [-0.5, +1.0] | 84.4 | 81.6 |
| **LoRA, all rows + chat rows** | 80.6 [78.6, 82.8] | 83.3 [82.1, 84.4] | -6.0 [-7.4, -4.7] | -1.5 [-2.7, -0.2] |  |  | 84.2 | 82.3 |
| LoRA, all rows, 3 seeds (GPU) | 79.1 [77.2, 81.3] | 82.9 [81.7, 83.9] | -4.5 [-5.5, -3.6] | +0.0 [-0.8, +0.9] | +1.5 [+0.4, +2.7] | +0.4 [-0.2, +1.0] | 84.0 | 81.7 |
| LoRA on Qwen3-1.7B, all rows (GPU) | 82.7 [80.7, 85.3] | 85.9 [84.8, 87.0] | -8.1 [-9.7, -6.8] | -3.6 [-4.8, -2.5] | -2.1 [-3.5, -0.9] | -2.7 [-3.4, -1.9] | 86.9 | 84.9 |

## Test, GPU runs with all rows

| GPU run | Compared with | Gain, macro-F1 | Gain, accuracy |
|---|---|---|---|
| LoRA, 3 seeds | 8 nearest examples | +8.5 [+6.8, +10.4] | +8.6 [+7.5, +9.7] |
| LoRA, 3 seeds | TF-IDF + LR | +1.1 [-0.3, +2.7] | +1.5 [+0.7, +2.3] |
| LoRA, 3 seeds | e5 + LR | +0.1 [-1.3, +1.5] | +1.3 [+0.4, +2.2] |
| LoRA, 3 seeds | LoRA, laptop seed | -0.0 [-0.9, +0.8] | -0.2 [-0.7, +0.4] |
| LoRA, 3 seeds | LoRA + chat rows | -1.5 [-2.7, -0.4] | -0.4 [-1.0, +0.2] |
| LoRA on Qwen3-1.7B | 8 nearest examples | +12.2 [+10.5, +14.1] | +11.7 [+10.6, +12.8] |
| LoRA on Qwen3-1.7B | TF-IDF + LR | +4.7 [+3.2, +6.7] | +4.6 [+3.7, +5.5] |
| LoRA on Qwen3-1.7B | e5 + LR | +3.8 [+2.4, +5.2] | +4.4 [+3.4, +5.3] |
| LoRA on Qwen3-1.7B | LoRA, laptop seed | +3.6 [+2.5, +4.8] | +2.9 [+2.1, +3.7] |
| LoRA on Qwen3-1.7B | LoRA + chat rows | +2.1 [+0.9, +3.5] | +2.7 [+1.9, +3.4] |
| LoRA on Qwen3-1.7B | LoRA, 3 seeds | +3.6 [+2.6, +4.8] | +3.1 [+2.4, +3.8] |

## Test, 500 training rows

| 500 training rows | Macro-F1 | Accuracy | LoRA gain, macro-F1 | LoRA gain, accuracy |
|---|---|---|---|---|
| TF-IDF + LR | 34.8 [33.8, 35.9] | 46.5 [45.2, 47.7] | +17.4 [+16.3, +18.8] | +13.3 [+12.3, +14.3] |
| e5 + LR | 47.8 [46.5, 49.4] | 61.9 [60.6, 63.1] | +4.5 [+3.2, +5.7] | -2.1 [-3.2, -1.0] |
| **LoRA** | 52.2 [50.8, 54.0] | 59.8 [58.5, 61.0] |  |  |

| 500 training rows, average F1 | e5 + LR | LoRA |
|---|---|---|
| 20 labels with 2 to 50 test rows | 25.3 | 38.1 |
| 20 labels with 52 to 86 test rows | 55.2 | 55.9 |
| 19 labels with 102 to 418 test rows | 63.7 | 63.4 |

## Prompts (tune split)

| Prompt | Macro-F1 |
|---|---|
| zero-described+cal | 15.0 [12.6, 16.6] |
| zero-described | 13.8 [12.1, 15.7] |
| zero-indic+cal | 17.8 [16.2, 20.0] |
| zero-indic | 12.0 [10.1, 13.8] |
| zero-plain+cal | 16.7 [14.8, 18.8] |
| zero-plain | 11.5 [9.9, 13.3] |
| few-fixed+cal | 17.4 [15.8, 19.4] |
| few-fixed | 18.4 [16.5, 20.7] |
| few-nearest | 67.7 [64.7, 71.6] |

## Learning curve (tune split, macro-F1)

| Training rows | TF-IDF + LR | e5 + LR | LoRA |
|---|---|---|---|
| 500 | 34.1 [32.6, 36.6] | 45.9 [43.8, 48.8] | 52.4 [50.3, 55.7] |
| 2,000 | 56.5 [54.3, 59.9] | 64.4 [61.7, 67.7] | 64.6 [61.3, 68.7] |
| 8,000 | 73.2 [70.4, 76.5] | 73.8 [70.6, 77.2] | 75.1 [72.4, 78.7] |
| 21,616 | 80.5 [77.6, 83.9] | 78.1 [74.9, 81.1] | 79.9 [77.5, 84.0] |

## LoRA settings (tune split, 2,000 rows)

| Rank | Projections | Learning rate | Trained weights | Macro-F1 | Training time |
|---|---|---|---|---|---|
| 4 | query, value | 0.0002 | 0.6M | 43.6 [41.0, 47.4] | 4 min |
| 16 | query, value | 0.0005 | 2.3M | 60.2 [57.1, 64.8] | 5 min |
| 16 | query, value | 0.001 | 2.3M | 59.4 [56.4, 63.3] | 4 min |
| 16 | query, value | 0.0002 | 2.3M | 51.7 [49.1, 56.0] | 6 min |
| 64 | query, value | 0.0002 | 9.2M | 58.9 [56.2, 63.3] | 5 min |
| 16 | all seven | 0.0005 | 10.1M | 64.6 [61.3, 68.7] | 5 min |

## LoRA with all rows, per label, worst first (test)

| Label | Test rows | F1 |
|---|---|---|
| general_greet | 2 | 0.0 |
| iot_hue_lighton | 6 | 26.7 |
| music_settings | 12 | 34.8 |
| audio_volume_up | 26 | 52.6 |
| general_quirky | 338 | 54.2 |
| music_dislikeness | 8 | 61.5 |
| email_addcontact | 24 | 64.2 |
| play_audiobook | 82 | 67.1 |
| email_querycontact | 52 | 72.6 |
| iot_hue_lightdim | 42 | 73.3 |
| recommendation_movies | 40 | 74.1 |
| music_likeness | 72 | 76.4 |
| qa_factoid | 282 | 76.6 |
| recommendation_events | 86 | 76.6 |
| calendar_query | 252 | 77.0 |
| transport_query | 102 | 77.7 |
| iot_hue_lightup | 54 | 77.7 |
| social_query | 50 | 77.9 |
| audio_volume_other | 12 | 78.3 |
| iot_hue_lightchange | 72 | 78.3 |
| datetime_convert | 30 | 78.6 |
| recommendation_locations | 62 | 79.1 |
| takeaway_order | 44 | 79.5 |
| takeaway_query | 70 | 79.7 |
| iot_wemo_on | 20 | 80.0 |
| transport_traffic | 30 | 80.0 |
| music_query | 70 | 81.2 |
| audio_volume_mute | 64 | 81.7 |
| play_game | 70 | 81.8 |
| lists_query | 102 | 82.8 |
| qa_maths | 50 | 83.0 |
| iot_wemo_off | 36 | 84.0 |
| play_music | 352 | 84.7 |
| qa_stock | 52 | 85.0 |
| alarm_set | 82 | 85.5 |
| news_query | 248 | 86.0 |
| lists_createoradd | 78 | 86.1 |
| play_radio | 144 | 86.2 |
| cooking_recipe | 144 | 86.6 |
| qa_definition | 114 | 86.8 |
| lists_remove | 104 | 86.9 |
| play_podcasts | 126 | 88.3 |
| qa_currency | 78 | 88.8 |
| iot_cleaning | 52 | 89.3 |
| datetime_query | 176 | 89.5 |
| calendar_set | 418 | 89.6 |
| iot_hue_lightoff | 86 | 89.7 |
| alarm_query | 68 | 90.1 |
| social_post | 162 | 90.7 |
| audio_volume_down | 22 | 90.9 |
| email_sendemail | 228 | 91.7 |
| weather_query | 312 | 91.9 |
| calendar_remove | 134 | 92.0 |
| iot_coffee | 72 | 92.3 |
| email_query | 238 | 92.8 |
| alarm_remove | 42 | 92.9 |
| general_joke | 38 | 93.2 |
| transport_ticket | 70 | 93.6 |
| transport_taxi | 46 | 96.7 |

## General ability

| Model | Reading en | hi | te | Average change | Text loss en | hi | te |
|---|---|---|---|---|---|---|---|
| base-1.7b | 54.0 | 32.5 | 28.0 |  | 3.74 | 1.42 | 1.04 |
| base | 46.0 | 34.0 | 29.0 |  | 4.04 | 1.71 | 1.32 |
| lora_bad | 30.5 | 21.5 | 20.5 | -12.2 [-20.2, -4.2] | 4.39 | 4.15 | 4.97 |
| lora_full-s0 | 26.5 | 22.0 | 25.0 | -11.8 [-18.8, -4.7] | 5.18 | 8.21 | 8.47 |
| lora_gpu-1.7b | 26.5 | 26.0 | 26.5 | -11.8 [-14.8, -8.8] | 4.22 | 7.37 | 7.53 |
| lora_gpu-s0 | 26.0 | 23.0 | 23.0 | -12.3 [-19.3, -5.5] | 5.18 | 10.60 | 10.39 |
| lora_gpu-s1 | 25.0 | 26.5 | 27.5 | -10.0 [-17.8, -2.2] | 4.99 | 8.12 | 8.70 |
| lora_gpu-s2 | 30.5 | 22.0 | 23.5 | -11.0 [-19.2, -2.8] | 4.96 | 10.81 | 10.97 |
| lora_main-s0 | 25.5 | 26.0 | 27.0 | -10.2 [-17.5, -3.0] | 4.38 | 5.39 | 6.49 |
| lora_main-s1 | 23.0 | 20.5 | 22.5 | -14.3 [-21.0, -7.7] | 4.30 | 5.63 | 5.55 |
| lora_main-s2 | 27.5 | 22.0 | 22.0 | -12.5 [-19.5, -5.5] | 4.40 | 4.91 | 4.91 |
| lora_n500-s0 | 38.0 | 27.5 | 26.0 | -5.8 [-11.3, -0.3] | 4.26 | 3.14 | 3.31 |
| lora_pilot-replay300 | 57.5 | 37.0 | 30.0 | +5.2 [-1.7, +12.2] | 4.29 | 1.95 | 1.47 |
| lora_release | 44.0 | 22.5 | 26.5 | -5.3 [-11.8, +1.3] | 5.05 | 2.13 | 1.43 |
