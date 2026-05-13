
1. data/shakespeare_char/prepare.py         获取数据集, 和tokenizer保存为meta.pkl, 数据集保存.
2. bench.py 只是测试代码运行速度. 忽略.
3.model.py 模型定义. 包含模型的前向传播, 反向传播, 优化器等.
4. sample.py 运行一个训好的.
5. train.py 训一个大模型.
6. train_mini.py 训一个小模型,使用shakespeare_char数据集和对应的配套参数.适合普通显卡.需要4G显存.

## 训练日志:
tokens per iteration will be: 16,384
found vocab_size = 65 (inside data/shakespeare_char/meta.pkl)
Initializing a new model from scratch
number of parameters: 10.65M
/home/bm/zhangbo/nanoGPT-master/train_mini.py:266: FutureWarning: `torch.cuda.amp.GradScaler(args...)` is deprecated. Please use `torch.amp.GradScaler('cuda', args...)` instead.
  scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))
num decayed parameter tensors: 26, with 10,740,096 parameters
num non-decayed parameter tensors: 13, with 4,992 parameters
using fused AdamW: True
compiling the model... (takes a ~minute)
step 0: train loss 4.2876, val loss 4.2824
iter 0: loss 4.2654, time 25437.42ms, mfu -100.00%
iter 10: loss 3.1538, time 21.20ms, mfu 17.57%
iter 20: loss 2.7505, time 19.90ms, mfu 17.69%
iter 30: loss 2.6053, time 17.88ms, mfu 18.00%
iter 40: loss 2.5442, time 23.90ms, mfu 17.76%
iter 50: loss 2.5352, time 15.80ms, mfu 18.34%
iter 60: loss 2.5246, time 20.90ms, mfu 18.29%
iter 70: loss 2.5018, time 20.80ms, mfu 18.26%
iter 80: loss 2.5011, time 21.41ms, mfu 18.17%
iter 90: loss 2.4714, time 24.69ms, mfu 17.86%
iter 100: loss 2.4611, time 22.32ms, mfu 17.75%
iter 110: loss 2.4429, time 24.57ms, mfu 17.49%
iter 120: loss 2.4178, time 17.59ms, mfu 17.86%
iter 130: loss 2.4151, time 20.95ms, mfu 17.85%
iter 140: loss 2.4027, time 15.95ms, mfu 18.40%
iter 150: loss 2.3763, time 21.37ms, mfu 18.31%
iter 160: loss 2.3817, time 21.66ms, mfu 18.19%
iter 170: loss 2.3491, time 16.97ms, mfu 18.57%
iter 180: loss 2.3168, time 15.98ms, mfu 19.05%
iter 190: loss 2.2689, time 20.13ms, mfu 18.99%
iter 200: loss 2.2267, time 19.87ms, mfu 18.97%
iter 210: loss 2.1829, time 19.45ms, mfu 18.99%
iter 220: loss 2.1209, time 20.11ms, mfu 18.94%
iter 230: loss 2.0948, time 19.70ms, mfu 18.94%
iter 240: loss 2.0410, time 15.82ms, mfu 19.40%
step 250: train loss 1.9686, val loss 2.0768
saving checkpoint to out-shakespeare-char
iter 250: loss 2.0336, time 3667.72ms, mfu 17.47%
iter 260: loss 1.9738, time 23.04ms, mfu 17.34%
iter 270: loss 1.9866, time 20.32ms, mfu 17.44%
iter 280: loss 1.9740, time 19.15ms, mfu 17.64%
iter 290: loss 1.9318, time 21.19ms, mfu 17.64%
iter 300: loss 1.9006, time 19.67ms, mfu 17.77%
iter 310: loss 1.8943, time 18.74ms, mfu 17.98%
iter 320: loss 1.8476, time 18.69ms, mfu 18.17%
iter 330: loss 1.8298, time 20.32ms, mfu 18.19%
iter 340: loss 1.8016, time 19.13ms, mfu 18.32%
iter 350: loss 1.8075, time 22.12ms, mfu 18.17%
iter 360: loss 1.7677, time 15.03ms, mfu 18.83%
iter 370: loss 1.7641, time 14.85ms, mfu 19.46%
iter 380: loss 1.7458, time 19.67ms, mfu 19.41%
iter 390: loss 1.7275, time 21.27ms, mfu 19.22%
iter 400: loss 1.7371, time 19.53ms, mfu 19.21%
iter 410: loss 1.7038, time 19.54ms, mfu 19.19%
iter 420: loss 1.6844, time 25.37ms, mfu 18.74%
iter 430: loss 1.6634, time 20.88ms, mfu 18.65%
iter 440: loss 1.6713, time 19.90ms, mfu 18.66%
iter 450: loss 1.6680, time 20.34ms, mfu 18.62%
iter 460: loss 1.6364, time 20.05ms, mfu 18.62%
iter 470: loss 1.6364, time 19.80ms, mfu 18.64%
iter 480: loss 1.6890, time 19.48ms, mfu 18.69%
iter 490: loss 1.6026, time 20.25ms, mfu 18.66%
step 500: train loss 1.5268, val loss 1.7193
saving checkpoint to out-shakespeare-char
iter 500: loss 1.5940, time 3810.69ms, mfu 16.80%
iter 510: loss 1.5711, time 19.76ms, mfu 17.01%
iter 520: loss 1.5682, time 19.92ms, mfu 17.18%
iter 530: loss 1.5581, time 19.82ms, mfu 17.34%
iter 540: loss 1.5828, time 20.47ms, mfu 17.43%
iter 550: loss 1.5770, time 19.96ms, mfu 17.55%
iter 560: loss 1.5488, time 20.23ms, mfu 17.64%
iter 570: loss 1.5347, time 19.90ms, mfu 17.75%
iter 580: loss 1.5182, time 19.10ms, mfu 17.92%
iter 590: loss 1.4864, time 18.92ms, mfu 18.10%
iter 600: loss 1.5225, time 19.27ms, mfu 18.22%
iter 610: loss 1.5289, time 19.75ms, mfu 18.29%
iter 620: loss 1.4843, time 19.07ms, mfu 18.41%
iter 630: loss 1.5146, time 20.77ms, mfu 18.37%
iter 640: loss 1.4744, time 20.76ms, mfu 18.32%
iter 650: loss 1.4955, time 19.45ms, mfu 18.41%
iter 660: loss 1.4896, time 23.36ms, mfu 18.16%
iter 670: loss 1.4524, time 20.37ms, mfu 18.18%
iter 680: loss 1.4477, time 19.83ms, mfu 18.24%
iter 690: loss 1.4397, time 19.45ms, mfu 18.33%
iter 700: loss 1.4257, time 20.63ms, mfu 18.30%
iter 710: loss 1.4594, time 21.21ms, mfu 18.23%
iter 720: loss 1.4841, time 20.01ms, mfu 18.27%
iter 730: loss 1.4411, time 19.41ms, mfu 18.36%
iter 740: loss 1.4443, time 23.17ms, mfu 18.13%
step 750: train loss 1.3586, val loss 1.5837
saving checkpoint to out-shakespeare-char
iter 750: loss 1.4551, time 3845.66ms, mfu 16.33%
iter 760: loss 1.4270, time 19.32ms, mfu 16.62%
iter 770: loss 1.3515, time 20.58ms, mfu 16.77%
iter 780: loss 1.4080, time 23.38ms, mfu 16.69%
iter 790: loss 1.4139, time 19.51ms, mfu 16.93%
iter 800: loss 1.4232, time 19.17ms, mfu 17.18%
iter 810: loss 1.4236, time 20.52ms, mfu 17.28%
iter 820: loss 1.3742, time 18.78ms, mfu 17.53%
iter 830: loss 1.3895, time 20.39ms, mfu 17.61%
iter 840: loss 1.3721, time 19.79ms, mfu 17.73%
iter 850: loss 1.3715, time 17.15ms, mfu 18.13%
iter 860: loss 1.3763, time 21.34ms, mfu 18.06%
iter 870: loss 1.4058, time 21.01ms, mfu 18.03%
iter 880: loss 1.3910, time 22.51ms, mfu 17.88%
iter 890: loss 1.3669, time 20.06ms, mfu 17.95%
iter 900: loss 1.3500, time 20.58ms, mfu 17.97%
iter 910: loss 1.3507, time 20.31ms, mfu 18.00%
iter 920: loss 1.3898, time 20.07ms, mfu 18.06%
iter 930: loss 1.3641, time 22.53ms, mfu 17.91%
iter 940: loss 1.3432, time 23.52ms, mfu 17.70%
iter 950: loss 1.3439, time 21.22ms, mfu 17.69%
iter 960: loss 1.3592, time 19.72ms, mfu 17.81%
iter 970: loss 1.3465, time 13.70ms, mfu 18.75%
iter 980: loss 1.3496, time 19.92ms, mfu 18.74%
iter 990: loss 1.3607, time 20.48ms, mfu 18.69%
step 1000: train loss 1.2693, val loss 1.5184
saving checkpoint to out-shakespeare-char
iter 1000: loss 1.3270, time 3844.58ms, mfu 16.83%
iter 1010: loss 1.3605, time 20.24ms, mfu 16.99%
iter 1020: loss 1.3363, time 14.26ms, mfu 17.90%
iter 1030: loss 1.3309, time 20.11ms, mfu 17.96%
iter 1040: loss 1.3297, time 20.15ms, mfu 18.02%
iter 1050: loss 1.3234, time 20.33ms, mfu 18.05%
iter 1060: loss 1.3538, time 19.87ms, mfu 18.12%
iter 1070: loss 1.3302, time 19.89ms, mfu 18.18%
iter 1080: loss 1.3005, time 20.25ms, mfu 18.20%
iter 1090: loss 1.3104, time 20.13ms, mfu 18.23%
iter 1100: loss 1.2970, time 20.72ms, mfu 18.21%
iter 1110: loss 1.2971, time 19.22ms, mfu 18.33%
iter 1120: loss 1.2927, time 18.80ms, mfu 18.48%
iter 1130: loss 1.3232, time 19.57ms, mfu 18.53%
iter 1140: loss 1.2828, time 20.47ms, mfu 18.50%
iter 1150: loss 1.3154, time 20.24ms, mfu 18.49%
iter 1160: loss 1.3129, time 20.10ms, mfu 18.49%
iter 1170: loss 1.2881, time 20.30ms, mfu 18.48%
iter 1180: loss 1.3010, time 19.85ms, mfu 18.51%
iter 1190: loss 1.2909, time 19.97ms, mfu 18.52%
iter 1200: loss 1.2832, time 20.50ms, mfu 18.49%
iter 1210: loss 1.2849, time 19.53ms, mfu 18.55%
iter 1220: loss 1.2995, time 24.60ms, mfu 18.21%
iter 1230: loss 1.2662, time 19.93ms, mfu 18.26%
iter 1240: loss 1.2960, time 20.60ms, mfu 18.24%
step 1250: train loss 1.2050, val loss 1.5068
saving checkpoint to out-shakespeare-char
iter 1250: loss 1.2882, time 3956.71ms, mfu 16.43%
iter 1260: loss 1.2990, time 20.27ms, mfu 16.62%
iter 1270: loss 1.2704, time 19.83ms, mfu 16.84%
iter 1280: loss 1.2591, time 19.94ms, mfu 17.02%
iter 1290: loss 1.2595, time 19.80ms, mfu 17.20%
iter 1300: loss 1.2726, time 19.38ms, mfu 17.40%
iter 1310: loss 1.2246, time 20.66ms, mfu 17.47%
iter 1320: loss 1.2713, time 20.37ms, mfu 17.55%
iter 1330: loss 1.2884, time 19.75ms, mfu 17.68%
iter 1340: loss 1.2727, time 20.78ms, mfu 17.71%
iter 1350: loss 1.2817, time 19.57ms, mfu 17.84%
iter 1360: loss 1.2512, time 19.56ms, mfu 17.96%
iter 1370: loss 1.2482, time 20.10ms, mfu 18.02%
iter 1380: loss 1.2250, time 19.24ms, mfu 18.15%
iter 1390: loss 1.2341, time 19.29ms, mfu 18.27%
iter 1400: loss 1.2685, time 22.05ms, mfu 18.13%
iter 1410: loss 1.2407, time 19.88ms, mfu 18.19%
iter 1420: loss 1.2499, time 19.97ms, mfu 18.24%
iter 1430: loss 1.2536, time 21.50ms, mfu 18.15%
iter 1440: loss 1.2372, time 19.07ms, mfu 18.29%
iter 1450: loss 1.2235, time 22.08ms, mfu 18.15%
iter 1460: loss 1.2500, time 20.32ms, mfu 18.17%
iter 1470: loss 1.2384, time 20.00ms, mfu 18.21%
iter 1480: loss 1.2221, time 19.85ms, mfu 18.27%
iter 1490: loss 1.2228, time 18.44ms, mfu 18.46%
step 1500: train loss 1.1516, val loss 1.4834
saving checkpoint to out-shakespeare-char
iter 1500: loss 1.2166, time 3956.33ms, mfu 16.63%
iter 1510: loss 1.2243, time 20.38ms, mfu 16.79%
iter 1520: loss 1.2063, time 20.61ms, mfu 16.92%
iter 1530: loss 1.2144, time 22.87ms, mfu 16.86%
iter 1540: loss 1.2025, time 20.44ms, mfu 16.99%
iter 1550: loss 1.2359, time 19.47ms, mfu 17.21%
iter 1560: loss 1.1985, time 21.07ms, mfu 17.26%
iter 1570: loss 1.2194, time 19.99ms, mfu 17.39%
iter 1580: loss 1.2207, time 19.89ms, mfu 17.53%
iter 1590: loss 1.2022, time 19.78ms, mfu 17.66%
iter 1600: loss 1.1955, time 19.99ms, mfu 17.76%
iter 1610: loss 1.2002, time 19.75ms, mfu 17.87%
iter 1620: loss 1.2051, time 20.98ms, mfu 17.86%
iter 1630: loss 1.1996, time 21.04ms, mfu 17.84%
iter 1640: loss 1.1778, time 20.11ms, mfu 17.91%
iter 1650: loss 1.1863, time 20.23ms, mfu 17.96%
iter 1660: loss 1.2189, time 29.30ms, mfu 17.44%
iter 1670: loss 1.1913, time 20.45ms, mfu 17.52%
iter 1680: loss 1.2128, time 20.02ms, mfu 17.63%
iter 1690: loss 1.2119, time 19.69ms, mfu 17.76%
iter 1700: loss 1.1785, time 19.43ms, mfu 17.90%
iter 1710: loss 1.1782, time 19.35ms, mfu 18.03%
iter 1720: loss 1.1873, time 22.66ms, mfu 17.87%
iter 1730: loss 1.1721, time 20.13ms, mfu 17.94%
iter 1740: loss 1.1941, time 16.24ms, mfu 18.44%
step 1750: train loss 1.1051, val loss 1.4712
saving checkpoint to out-shakespeare-char
iter 1750: loss 1.1664, time 3960.65ms, mfu 16.60%
iter 1760: loss 1.2080, time 14.04ms, mfu 17.60%
iter 1770: loss 1.1864, time 14.96ms, mfu 18.33%
iter 1780: loss 1.1665, time 14.26ms, mfu 19.11%
iter 1790: loss 1.1646, time 15.11ms, mfu 19.67%
iter 1800: loss 1.1641, time 19.12ms, mfu 19.65%
iter 1810: loss 1.1920, time 26.13ms, mfu 19.11%
iter 1820: loss 1.1794, time 20.16ms, mfu 19.05%
iter 1830: loss 1.1556, time 20.28ms, mfu 18.98%
iter 1840: loss 1.1563, time 14.87ms, mfu 19.59%
iter 1850: loss 1.1519, time 20.91ms, mfu 19.41%
iter 1860: loss 1.1665, time 20.99ms, mfu 19.24%
iter 1870: loss 1.1664, time 19.66ms, mfu 19.22%
iter 1880: loss 1.1652, time 19.73ms, mfu 19.18%
iter 1890: loss 1.1673, time 19.86ms, mfu 19.14%
iter 1900: loss 1.1427, time 20.38ms, mfu 19.05%
iter 1910: loss 1.1703, time 19.91ms, mfu 19.02%
iter 1920: loss 1.1539, time 20.20ms, mfu 18.96%
iter 1930: loss 1.1714, time 19.47ms, mfu 18.98%
iter 1940: loss 1.1639, time 20.90ms, mfu 18.86%
iter 1950: loss 1.1646, time 14.61ms, mfu 19.53%
iter 1960: loss 1.1484, time 19.76ms, mfu 19.46%
iter 1970: loss 1.1260, time 19.84ms, mfu 19.39%
iter 1980: loss 1.1441, time 22.81ms, mfu 19.09%
iter 1990: loss 1.1213, time 19.80ms, mfu 19.06%
step 2000: train loss 1.0548, val loss 1.4819
iter 2000: loss 1.1346, time 3580.36ms, mfu 17.17%
iter 2010: loss 1.1540, time 20.29ms, mfu 17.28%
iter 2020: loss 1.1512, time 19.03ms, mfu 17.52%
iter 2030: loss 1.1525, time 20.67ms, mfu 17.57%
iter 2040: loss 1.1109, time 14.31ms, mfu 18.41%
iter 2050: loss 1.1516, time 18.35ms, mfu 18.60%
iter 2060: loss 1.1255, time 29.04ms, mfu 18.03%
iter 2070: loss 1.1327, time 22.08ms, mfu 17.91%
iter 2080: loss 1.1169, time 19.94ms, mfu 17.99%
iter 2090: loss 1.1306, time 23.19ms, mfu 17.80%
iter 2100: loss 1.1072, time 21.45ms, mfu 17.75%
iter 2110: loss 1.1256, time 20.26ms, mfu 17.82%
iter 2120: loss 1.1113, time 20.06ms, mfu 17.89%
iter 2130: loss 1.1272, time 19.20ms, mfu 18.04%
iter 2140: loss 1.1001, time 19.07ms, mfu 18.19%
iter 2150: loss 1.1414, time 19.40ms, mfu 18.30%
iter 2160: loss 1.1255, time 19.41ms, mfu 18.39%
iter 2170: loss 1.1344, time 19.96ms, mfu 18.41%
iter 2180: loss 1.1051, time 13.64ms, mfu 19.30%
iter 2190: loss 1.1107, time 21.10ms, mfu 19.14%
iter 2200: loss 1.1363, time 19.16ms, mfu 19.17%
iter 2210: loss 1.1031, time 19.94ms, mfu 19.12%
iter 2220: loss 1.1229, time 19.86ms, mfu 19.09%
iter 2230: loss 1.1127, time 21.44ms, mfu 18.92%
iter 2240: loss 1.0907, time 20.19ms, mfu 18.87%
step 2250: train loss 1.0086, val loss 1.4783
iter 2250: loss 1.1077, time 3565.97ms, mfu 16.99%
iter 2260: loss 1.1125, time 19.76ms, mfu 17.18%
iter 2270: loss 1.1042, time 20.89ms, mfu 17.25%
iter 2280: loss 1.0962, time 22.43ms, mfu 17.18%
iter 2290: loss 1.1017, time 19.83ms, mfu 17.34%
iter 2300: loss 1.1195, time 20.10ms, mfu 17.46%
iter 2310: loss 1.0847, time 19.27ms, mfu 17.65%
iter 2320: loss 1.1209, time 19.96ms, mfu 17.75%
iter 2330: loss 1.0659, time 19.96ms, mfu 17.84%
iter 2340: loss 1.1036, time 20.65ms, mfu 17.86%
iter 2350: loss 1.0726, time 19.86ms, mfu 17.95%
iter 2360: loss 1.0915, time 18.80ms, mfu 18.14%
iter 2370: loss 1.1165, time 20.30ms, mfu 18.16%
iter 2380: loss 1.0868, time 20.21ms, mfu 18.19%
iter 2390: loss 1.0733, time 20.56ms, mfu 18.18%
iter 2400: loss 1.0914, time 25.83ms, mfu 17.81%
iter 2410: loss 1.1055, time 18.46ms, mfu 18.04%
iter 2420: loss 1.0901, time 21.17ms, mfu 18.00%
iter 2430: loss 1.0853, time 14.37ms, mfu 18.79%
iter 2440: loss 1.0552, time 13.43ms, mfu 19.69%
iter 2450: loss 1.0858, time 13.36ms, mfu 20.51%
iter 2460: loss 1.0681, time 14.40ms, mfu 21.04%
iter 2470: loss 1.0730, time 13.98ms, mfu 21.61%
iter 2480: loss 1.0791, time 13.71ms, mfu 22.16%
iter 2490: loss 1.0832, time 13.97ms, mfu 22.61%
step 2500: train loss 0.9593, val loss 1.4933
iter 2500: loss 1.0847, time 3586.45ms, mfu 20.36%
iter 2510: loss 1.1148, time 13.56ms, mfu 21.08%
iter 2520: loss 1.1068, time 13.54ms, mfu 21.72%
iter 2530: loss 1.0565, time 13.50ms, mfu 22.31%
iter 2540: loss 1.0725, time 13.30ms, mfu 22.88%
iter 2550: loss 1.0688, time 13.63ms, mfu 23.32%
iter 2560: loss 1.0642, time 13.94ms, mfu 23.67%
iter 2570: loss 1.0567, time 13.42ms, mfu 24.08%
iter 2580: loss 1.0660, time 13.74ms, mfu 24.38%
iter 2590: loss 1.0152, time 21.77ms, mfu 23.65%
iter 2600: loss 1.0688, time 13.67ms, mfu 24.01%
iter 2610: loss 1.0780, time 14.90ms, mfu 24.11%
iter 2620: loss 1.0634, time 13.80ms, mfu 24.40%
iter 2630: loss 1.0652, time 13.36ms, mfu 24.75%
iter 2640: loss 1.0601, time 13.52ms, mfu 25.03%
iter 2650: loss 1.0524, time 13.55ms, mfu 25.28%
iter 2660: loss 1.0549, time 14.57ms, mfu 25.31%
iter 2670: loss 1.0472, time 13.69ms, mfu 25.50%
iter 2680: loss 1.0324, time 13.57ms, mfu 25.70%
iter 2690: loss 1.0586, time 13.72ms, mfu 25.84%
iter 2700: loss 1.0362, time 13.62ms, mfu 25.99%
iter 2710: loss 1.0466, time 13.31ms, mfu 26.20%
iter 2720: loss 1.0054, time 13.36ms, mfu 26.36%
iter 2730: loss 1.0596, time 13.40ms, mfu 26.51%
iter 2740: loss 1.0371, time 13.98ms, mfu 26.52%
step 2750: train loss 0.9137, val loss 1.5081
iter 2750: loss 1.0645, time 3474.84ms, mfu 23.88%
iter 2760: loss 1.0306, time 12.23ms, mfu 24.54%
iter 2770: loss 1.0192, time 11.79ms, mfu 25.25%
iter 2780: loss 0.9962, time 12.88ms, mfu 25.62%
iter 2790: loss 1.0235, time 23.57ms, mfu 24.64%
iter 2800: loss 1.0063, time 12.01ms, mfu 25.27%
iter 2810: loss 1.0370, time 12.06ms, mfu 25.84%
iter 2820: loss 1.0513, time 12.33ms, mfu 26.27%
iter 2830: loss 1.0201, time 12.86ms, mfu 26.55%
iter 2840: loss 1.0189, time 13.32ms, mfu 26.69%
iter 2850: loss 1.0538, time 12.92ms, mfu 26.90%
iter 2860: loss 1.0439, time 12.50ms, mfu 27.19%
iter 2870: loss 1.0073, time 13.22ms, mfu 27.29%
iter 2880: loss 1.0221, time 12.57ms, mfu 27.53%
iter 2890: loss 1.0482, time 14.73ms, mfu 27.31%
iter 2900: loss 1.0333, time 12.57ms, mfu 27.54%
iter 2910: loss 0.9905, time 12.35ms, mfu 27.80%
iter 2920: loss 0.9894, time 12.26ms, mfu 28.06%
iter 2930: loss 1.0035, time 14.07ms, mfu 27.90%
iter 2940: loss 1.0090, time 13.46ms, mfu 27.88%
iter 2950: loss 1.0033, time 18.44ms, mfu 27.11%
iter 2960: loss 0.9960, time 12.18ms, mfu 27.46%
iter 2970: loss 1.0075, time 12.07ms, mfu 27.80%
iter 2980: loss 0.9964, time 11.80ms, mfu 28.18%
iter 2990: loss 1.0187, time 11.92ms, mfu 28.49%
step 3000: train loss 0.8695, val loss 1.5276
iter 3000: loss 0.9840, time 3344.89ms, mfu 25.65%
iter 3010: loss 0.9939, time 12.42ms, mfu 26.08%
iter 3020: loss 0.9824, time 12.06ms, mfu 26.56%
iter 3030: loss 0.9890, time 12.35ms, mfu 26.93%
iter 3040: loss 1.0114, time 12.19ms, mfu 27.29%
iter 3050: loss 0.9900, time 13.72ms, mfu 27.28%
iter 3060: loss 1.0156, time 12.15ms, mfu 27.62%
iter 3070: loss 0.9819, time 12.21ms, mfu 27.91%
iter 3080: loss 0.9716, time 11.91ms, mfu 28.24%
iter 3090: loss 0.9860, time 12.23ms, mfu 28.47%
iter 3100: loss 0.9997, time 12.49ms, mfu 28.60%
iter 3110: loss 0.9790, time 12.92ms, mfu 28.63%
iter 3120: loss 0.9852, time 12.94ms, mfu 28.64%
iter 3130: loss 0.9611, time 13.69ms, mfu 28.50%
iter 3140: loss 0.9825, time 13.69ms, mfu 28.37%
iter 3150: loss 1.0015, time 13.58ms, mfu 28.28%
iter 3160: loss 0.9878, time 13.44ms, mfu 28.22%
iter 3170: loss 1.0026, time 13.54ms, mfu 28.15%
iter 3180: loss 0.9471, time 13.45ms, mfu 28.11%
iter 3190: loss 0.9920, time 13.49ms, mfu 28.06%
iter 3200: loss 0.9721, time 14.19ms, mfu 27.88%
iter 3210: loss 0.9981, time 20.99ms, mfu 26.87%
iter 3220: loss 0.9777, time 21.21ms, mfu 25.94%
iter 3230: loss 0.9557, time 20.83ms, mfu 25.13%
iter 3240: loss 0.9773, time 20.10ms, mfu 24.47%
step 3250: train loss 0.8271, val loss 1.5486
iter 3250: loss 0.9799, time 3582.90ms, mfu 22.04%
iter 3260: loss 0.9610, time 20.50ms, mfu 21.65%
iter 3270: loss 0.9433, time 22.02ms, mfu 21.18%
iter 3280: loss 0.9479, time 19.72ms, mfu 20.95%
iter 3290: loss 0.9376, time 20.96ms, mfu 20.63%
iter 3300: loss 0.9813, time 18.32ms, mfu 20.60%
iter 3310: loss 0.9663, time 24.54ms, mfu 20.06%
iter 3320: loss 0.9502, time 18.77ms, mfu 20.04%
iter 3330: loss 0.9626, time 20.04ms, mfu 19.90%
iter 3340: loss 0.9652, time 20.82ms, mfu 19.70%
iter 3350: loss 0.9550, time 20.49ms, mfu 19.55%
iter 3360: loss 0.9331, time 19.76ms, mfu 19.48%
iter 3370: loss 0.9331, time 19.69ms, mfu 19.42%
iter 3380: loss 0.9384, time 20.05ms, mfu 19.34%
iter 3390: loss 0.9414, time 13.47ms, mfu 20.17%
iter 3400: loss 0.9739, time 14.03ms, mfu 20.81%
iter 3410: loss 0.9533, time 13.37ms, mfu 21.52%
iter 3420: loss 0.9406, time 13.44ms, mfu 22.14%
iter 3430: loss 0.9517, time 13.73ms, mfu 22.64%
iter 3440: loss 0.9567, time 13.43ms, mfu 23.15%
iter 3450: loss 0.9393, time 13.61ms, mfu 23.57%
iter 3460: loss 0.9601, time 13.85ms, mfu 23.91%
iter 3470: loss 0.9507, time 13.76ms, mfu 24.22%
iter 3480: loss 0.9491, time 13.36ms, mfu 24.59%
iter 3490: loss 0.9640, time 18.29ms, mfu 24.17%
step 3500: train loss 0.7796, val loss 1.5795
iter 3500: loss 0.9252, time 3620.93ms, mfu 21.76%
iter 3510: loss 0.9241, time 19.48ms, mfu 21.50%
iter 3520: loss 0.9404, time 16.23ms, mfu 21.64%
iter 3530: loss 0.9351, time 20.19ms, mfu 21.33%
iter 3540: loss 0.9227, time 19.15ms, mfu 21.14%
iter 3550: loss 0.9070, time 14.92ms, mfu 21.52%
iter 3560: loss 0.9397, time 20.42ms, mfu 21.19%
iter 3570: loss 0.9276, time 23.20ms, mfu 20.68%
iter 3580: loss 0.9584, time 20.93ms, mfu 20.39%
iter 3590: loss 0.9175, time 20.33ms, mfu 20.19%
iter 3600: loss 0.9152, time 19.92ms, mfu 20.04%
iter 3610: loss 0.9307, time 19.28ms, mfu 19.97%
iter 3620: loss 0.8967, time 20.40ms, mfu 19.80%
iter 3630: loss 0.9158, time 18.45ms, mfu 19.84%
iter 3640: loss 0.9318, time 19.25ms, mfu 19.79%
iter 3650: loss 0.9204, time 19.90ms, mfu 19.68%
iter 3660: loss 0.9097, time 18.88ms, mfu 19.69%
iter 3670: loss 0.9040, time 14.24ms, mfu 20.34%
iter 3680: loss 0.9195, time 13.75ms, mfu 21.01%
iter 3690: loss 0.9098, time 20.56ms, mfu 20.72%
iter 3700: loss 0.8762, time 20.42ms, mfu 20.48%
iter 3710: loss 0.9072, time 19.81ms, mfu 20.31%
iter 3720: loss 0.8751, time 20.06ms, mfu 20.14%
iter 3730: loss 0.9362, time 20.10ms, mfu 19.98%
iter 3740: loss 0.9090, time 18.96ms, mfu 19.94%
step 3750: train loss 0.7432, val loss 1.6040
iter 3750: loss 0.9084, time 3566.73ms, mfu 17.96%
iter 3760: loss 0.8980, time 18.87ms, mfu 18.14%
iter 3770: loss 0.9208, time 19.99ms, mfu 18.19%
iter 3780: loss 0.9301, time 19.86ms, mfu 18.25%
iter 3790: loss 0.9303, time 19.65ms, mfu 18.32%
iter 3800: loss 0.8969, time 20.59ms, mfu 18.30%
iter 3810: loss 0.8953, time 19.23ms, mfu 18.40%
iter 3820: loss 0.8894, time 13.95ms, mfu 19.24%
iter 3830: loss 0.9095, time 13.59ms, mfu 20.06%
iter 3840: loss 0.8738, time 13.44ms, mfu 20.82%
iter 3850: loss 0.8877, time 13.30ms, mfu 21.54%
iter 3860: loss 0.8738, time 13.65ms, mfu 22.12%
iter 3870: loss 0.8759, time 13.37ms, mfu 22.69%
iter 3880: loss 0.8965, time 13.92ms, mfu 23.10%
iter 3890: loss 0.9075, time 13.85ms, mfu 23.48%
iter 3900: loss 0.8729, time 19.97ms, mfu 23.00%
iter 3910: loss 0.9124, time 19.65ms, mfu 22.60%
iter 3920: loss 0.8783, time 20.18ms, mfu 22.18%
iter 3930: loss 0.8926, time 14.66ms, mfu 22.51%
iter 3940: loss 0.8878, time 14.80ms, mfu 22.77%
iter 3950: loss 0.8891, time 15.03ms, mfu 22.98%
iter 3960: loss 0.9047, time 20.36ms, mfu 22.51%
iter 3970: loss 0.9132, time 19.80ms, mfu 22.14%
iter 3980: loss 0.8915, time 20.13ms, mfu 21.78%
iter 3990: loss 0.8808, time 20.55ms, mfu 21.41%
step 4000: train loss 0.7093, val loss 1.6262
iter 4000: loss 0.8706, time 3610.10ms, mfu 19.28%
iter 4010: loss 0.8932, time 20.75ms, mfu 19.15%
iter 4020: loss 0.8866, time 20.11ms, mfu 19.09%
iter 4030: loss 0.8735, time 20.98ms, mfu 18.95%
iter 4040: loss 0.8742, time 22.41ms, mfu 18.72%
iter 4050: loss 0.9093, time 16.02ms, mfu 19.18%
iter 4060: loss 0.8427, time 20.56ms, mfu 19.07%
iter 4070: loss 0.8727, time 20.62ms, mfu 18.97%
iter 4080: loss 0.8675, time 20.33ms, mfu 18.91%
iter 4090: loss 0.8623, time 18.64ms, mfu 19.01%
iter 4100: loss 0.8505, time 20.92ms, mfu 18.89%
iter 4110: loss 0.8838, time 18.67ms, mfu 19.00%
iter 4120: loss 0.8956, time 20.41ms, mfu 18.93%
iter 4130: loss 0.8630, time 20.11ms, mfu 18.89%
iter 4140: loss 0.8937, time 19.50ms, mfu 18.91%
iter 4150: loss 0.8660, time 19.78ms, mfu 18.90%
iter 4160: loss 0.8775, time 21.38ms, mfu 18.75%
iter 4170: loss 0.8513, time 20.07ms, mfu 18.74%
iter 4180: loss 0.8663, time 19.31ms, mfu 18.79%
iter 4190: loss 0.8867, time 20.33ms, mfu 18.75%
iter 4200: loss 0.8636, time 21.77ms, mfu 18.58%
iter 4210: loss 0.8806, time 20.34ms, mfu 18.56%
iter 4220: loss 0.9013, time 18.52ms, mfu 18.71%
iter 4230: loss 0.8656, time 19.85ms, mfu 18.72%
iter 4240: loss 0.8410, time 20.54ms, mfu 18.66%
step 4250: train loss 0.6830, val loss 1.6505
iter 4250: loss 0.8676, time 3598.95ms, mfu 16.81%
iter 4260: loss 0.8726, time 21.17ms, mfu 16.89%
iter 4270: loss 0.8492, time 17.98ms, mfu 17.27%
iter 4280: loss 0.8536, time 20.24ms, mfu 17.38%
iter 4290: loss 0.8560, time 19.57ms, mfu 17.55%
iter 4300: loss 0.8493, time 22.08ms, mfu 17.48%
iter 4310: loss 0.8698, time 20.08ms, mfu 17.59%
iter 4320: loss 0.8544, time 20.14ms, mfu 17.68%
iter 4330: loss 0.8465, time 20.07ms, mfu 17.77%
iter 4340: loss 0.8688, time 22.36ms, mfu 17.66%
iter 4350: loss 0.8613, time 17.94ms, mfu 17.97%
iter 4360: loss 0.8507, time 20.47ms, mfu 17.99%
iter 4370: loss 0.8584, time 21.31ms, mfu 17.94%
iter 4380: loss 0.8537, time 20.54ms, mfu 17.96%
iter 4390: loss 0.8579, time 20.43ms, mfu 17.99%
iter 4400: loss 0.8543, time 19.23ms, mfu 18.13%
iter 4410: loss 0.8635, time 16.33ms, mfu 18.60%
iter 4420: loss 0.8571, time 20.05ms, mfu 18.60%
iter 4430: loss 0.8453, time 26.08ms, mfu 18.17%
iter 4440: loss 0.8508, time 22.33ms, mfu 18.02%
iter 4450: loss 0.8514, time 22.40ms, mfu 17.88%
iter 4460: loss 0.8289, time 22.27ms, mfu 17.77%
iter 4470: loss 0.8370, time 20.31ms, mfu 17.82%
iter 4480: loss 0.8392, time 21.23ms, mfu 17.80%
iter 4490: loss 0.8558, time 20.89ms, mfu 17.80%
step 4500: train loss 0.6549, val loss 1.6794
iter 4500: loss 0.8270, time 3555.13ms, mfu 16.03%
iter 4510: loss 0.8693, time 22.56ms, mfu 16.08%
iter 4520: loss 0.8269, time 20.30ms, mfu 16.31%
iter 4530: loss 0.8380, time 24.72ms, mfu 16.18%
iter 4540: loss 0.8126, time 17.79ms, mfu 16.66%
iter 4550: loss 0.8100, time 24.51ms, mfu 16.51%
iter 4560: loss 0.8553, time 20.16ms, mfu 16.71%
iter 4570: loss 0.8587, time 17.61ms, mfu 17.16%
iter 4580: loss 0.8415, time 20.16ms, mfu 17.29%
iter 4590: loss 0.8516, time 17.65ms, mfu 17.67%
iter 4600: loss 0.8276, time 20.33ms, mfu 17.74%
iter 4610: loss 0.8589, time 20.20ms, mfu 17.81%
iter 4620: loss 0.8548, time 21.28ms, mfu 17.78%
iter 4630: loss 0.8338, time 15.95ms, mfu 18.34%
iter 4640: loss 0.8386, time 20.38ms, mfu 18.33%
iter 4650: loss 0.8378, time 18.86ms, mfu 18.47%
iter 4660: loss 0.8308, time 20.23ms, mfu 18.47%
iter 4670: loss 0.8339, time 21.10ms, mfu 18.39%
iter 4680: loss 0.8434, time 20.16ms, mfu 18.40%
iter 4690: loss 0.8371, time 20.55ms, mfu 18.37%
iter 4700: loss 0.8121, time 15.11ms, mfu 19.00%
iter 4710: loss 0.8241, time 22.17ms, mfu 18.78%
iter 4720: loss 0.8345, time 15.43ms, mfu 19.32%
iter 4730: loss 0.8184, time 16.83ms, mfu 19.60%
iter 4740: loss 0.8259, time 20.59ms, mfu 19.45%
step 4750: train loss 0.6394, val loss 1.6798
iter 4750: loss 0.8235, time 3629.74ms, mfu 17.52%
iter 4760: loss 0.8223, time 19.53ms, mfu 17.67%
iter 4770: loss 0.8375, time 18.21ms, mfu 17.95%
iter 4780: loss 0.8233, time 20.07ms, mfu 18.01%
iter 4790: loss 0.8014, time 19.86ms, mfu 18.09%
iter 4800: loss 0.8452, time 20.26ms, mfu 18.12%
iter 4810: loss 0.8101, time 22.67ms, mfu 17.95%
iter 4820: loss 0.8309, time 18.79ms, mfu 18.14%
iter 4830: loss 0.8419, time 20.63ms, mfu 18.13%
iter 4840: loss 0.8503, time 23.83ms, mfu 17.88%
iter 4850: loss 0.8278, time 19.57ms, mfu 18.00%
iter 4860: loss 0.8341, time 19.55ms, mfu 18.10%
iter 4870: loss 0.8333, time 20.39ms, mfu 18.12%
iter 4880: loss 0.8284, time 15.63ms, mfu 18.69%
iter 4890: loss 0.8104, time 19.33ms, mfu 18.75%
iter 4900: loss 0.8272, time 19.89ms, mfu 18.75%
iter 4910: loss 0.8163, time 23.24ms, mfu 18.48%
iter 4920: loss 0.8195, time 20.38ms, mfu 18.46%
iter 4930: loss 0.8105, time 26.37ms, mfu 18.03%
iter 4940: loss 0.8395, time 19.54ms, mfu 18.13%
iter 4950: loss 0.8145, time 19.15ms, mfu 18.26%
iter 4960: loss 0.8214, time 20.24ms, mfu 18.28%
iter 4970: loss 0.8195, time 21.67ms, mfu 18.17%
iter 4980: loss 0.8263, time 19.89ms, mfu 18.23%
iter 4990: loss 0.8307, time 20.19ms, mfu 18.25%
step 5000: train loss 0.6245, val loss 1.6988
iter 5000: loss 0.8600, time 3624.09ms, mfu 16.43%



7. 推理sample.py
What is the answer to life, the universe, and everything?

ELBOW:
What's a wizard with the toffice of that we will beg in easy?

CAMILLO:
Give me the people 
---------------
What is the answer to life, the universe, and everything?

GLOUCESTER:
What news? what? he could you speak is here, my lord.

GLOUCESTER:
What is the might?

---------------
What is the answer to life, the universe, and everything?

NORTHUMBERLAND:
The enemies the Earl of Westmoreland,--
Well, known, the rest traitor of fitting f
---------------
What is the answer to life, the universe, and everything?
More, for Edward king Henry's books, young Edward Warwick,
Having but kill'd not replant from me.


---------------
What is the answer to life, the universe, and everything?
On my soul, I will find them have no more earth.

NORFOLK:
Yes, my lord, good son, let me go.

KING
---------------
What is the answer to life, the universe, and everything?

DUKE VINCENTIO:
The morn of your ears are undoned to moved: if it be
yours in mine own sister of s
---------------
What is the answer to life, the universe, and everything?

MONTAGUE:
Thy brother gives not me, let me needful time
Nor bear thee from the way so length. O ne
---------------
What is the answer to life, the universe, and everything?

CLIFFORD:
What is your son?

GLOUCESTER:

KING EDWARD IV:
Nay, master, to men so therefore eyes ma
---------------
What is the answer to life, the universe, and everything?

ROMEO:
These enemy is her blood well be thought here! O, be gone!

JULIET:
The glorious leisure of
---------------















# nanoGPT

![nanoGPT](assets/nanogpt.jpg)


---

**Update Nov 2025** nanoGPT has a new and improved cousin called [nanochat](https://github.com/karpathy/nanochat). It is very likely you meant to use/find nanochat instead. nanoGPT (this repo) is now very old and deprecated but I will leave it up for posterity.

---

The simplest, fastest repository for training/finetuning medium-sized GPTs. It is a rewrite of [minGPT](https://github.com/karpathy/minGPT) that prioritizes teeth over education. Still under active development, but currently the file `train.py` reproduces GPT-2 (124M) on OpenWebText, running on a single 8XA100 40GB node in about 4 days of training. The code itself is plain and readable: `train.py` is a ~300-line boilerplate training loop and `model.py` a ~300-line GPT model definition, which can optionally load the GPT-2 weights from OpenAI. That's it.

![repro124m](assets/gpt2_124M_loss.png)

Because the code is so simple, it is very easy to hack to your needs, train new models from scratch, or finetune pretrained checkpoints (e.g. biggest one currently available as a starting point would be the GPT-2 1.3B model from OpenAI).

## install

```
pip install torch numpy transformers datasets tiktoken wandb tqdm
```

Dependencies:

- [pytorch](https://pytorch.org) <3
- [numpy](https://numpy.org/install/) <3
-  `transformers` for huggingface transformers <3 (to load GPT-2 checkpoints)
-  `datasets` for huggingface datasets <3 (if you want to download + preprocess OpenWebText)
-  `tiktoken` for OpenAI's fast BPE code <3
-  `wandb` for optional logging <3
-  `tqdm` for progress bars <3

## quick start

If you are not a deep learning professional and you just want to feel the magic and get your feet wet, the fastest way to get started is to train a character-level GPT on the works of Shakespeare. First, we download it as a single (1MB) file and turn it from raw text into one large stream of integers:

```sh
python data/shakespeare_char/prepare.py
```

This creates a `train.bin` and `val.bin` in that data directory. Now it is time to train your GPT. The size of it very much depends on the computational resources of your system:

**I have a GPU**. Great, we can quickly train a baby GPT with the settings provided in the [config/train_shakespeare_char.py](config/train_shakespeare_char.py) config file:

```sh
python train.py config/train_shakespeare_char.py
```

If you peek inside it, you'll see that we're training a GPT with a context size of up to 256 characters, 384 feature channels, and it is a 6-layer Transformer with 6 heads in each layer. On one A100 GPU this training run takes about 3 minutes and the best validation loss is 1.4697. Based on the configuration, the model checkpoints are being written into the `--out_dir` directory `out-shakespeare-char`. So once the training finishes we can sample from the best model by pointing the sampling script at this directory:

```sh
python sample.py --out_dir=out-shakespeare-char
```

This generates a few samples, for example:

```
ANGELO:
And cowards it be strawn to my bed,
And thrust the gates of my threats,
Because he that ale away, and hang'd
An one with him.

DUKE VINCENTIO:
I thank your eyes against it.

DUKE VINCENTIO:
Then will answer him to save the malm:
And what have you tyrannous shall do this?

DUKE VINCENTIO:
If you have done evils of all disposition
To end his power, the day of thrust for a common men
That I leave, to fight with over-liking
Hasting in a roseman.
```

lol  `¯\_(ツ)_/¯`. Not bad for a character-level model after 3 minutes of training on a GPU. Better results are quite likely obtainable by instead finetuning a pretrained GPT-2 model on this dataset (see finetuning section later).

**I only have a macbook** (or other cheap computer). No worries, we can still train a GPT but we want to dial things down a notch. I recommend getting the bleeding edge PyTorch nightly ([select it here](https://pytorch.org/get-started/locally/) when installing) as it is currently quite likely to make your code more efficient. But even without it, a simple train run could look as follows:

```sh
python train.py config/train_shakespeare_char.py --device=cpu --compile=False --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0
```

Here, since we are running on CPU instead of GPU we must set both `--device=cpu` and also turn off PyTorch 2.0 compile with `--compile=False`. Then when we evaluate we get a bit more noisy but faster estimate (`--eval_iters=20`, down from 200), our context size is only 64 characters instead of 256, and the batch size only 12 examples per iteration, not 64. We'll also use a much smaller Transformer (4 layers, 4 heads, 128 embedding size), and decrease the number of iterations to 2000 (and correspondingly usually decay the learning rate to around max_iters with `--lr_decay_iters`). Because our network is so small we also ease down on regularization (`--dropout=0.0`). This still runs in about ~3 minutes, but gets us a loss of only 1.88 and therefore also worse samples, but it's still good fun:

```sh
python sample.py --out_dir=out-shakespeare-char --device=cpu
```
Generates samples like this:

```
GLEORKEN VINGHARD III:
Whell's the couse, the came light gacks,
And the for mought you in Aut fries the not high shee
bot thou the sought bechive in that to doth groan you,
No relving thee post mose the wear
```

Not bad for ~3 minutes on a CPU, for a hint of the right character gestalt. If you're willing to wait longer, feel free to tune the hyperparameters, increase the size of the network, the context length (`--block_size`), the length of training, etc.

Finally, on Apple Silicon Macbooks and with a recent PyTorch version make sure to add `--device=mps` (short for "Metal Performance Shaders"); PyTorch then uses the on-chip GPU that can *significantly* accelerate training (2-3X) and allow you to use larger networks. See [Issue 28](https://github.com/karpathy/nanoGPT/issues/28) for more.

## reproducing GPT-2

A more serious deep learning professional may be more interested in reproducing GPT-2 results. So here we go - we first tokenize the dataset, in this case the [OpenWebText](https://openwebtext2.readthedocs.io/en/latest/), an open reproduction of OpenAI's (private) WebText:

```sh
python data/openwebtext/prepare.py
```

This downloads and tokenizes the [OpenWebText](https://huggingface.co/datasets/openwebtext) dataset. It will create a `train.bin` and `val.bin` which holds the GPT2 BPE token ids in one sequence, stored as raw uint16 bytes. Then we're ready to kick off training. To reproduce GPT-2 (124M) you'll want at least an 8X A100 40GB node and run:

```sh
torchrun --standalone --nproc_per_node=8 train.py config/train_gpt2.py
```

This will run for about 4 days using PyTorch Distributed Data Parallel (DDP) and go down to loss of ~2.85. Now, a GPT-2 model just evaluated on OWT gets a val loss of about 3.11, but if you finetune it it will come down to ~2.85 territory (due to an apparent domain gap), making the two models ~match.

If you're in a cluster environment and you are blessed with multiple GPU nodes you can make GPU go brrrr e.g. across 2 nodes like:

```sh
# Run on the first (master) node with example IP 123.456.123.456:
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=123.456.123.456 --master_port=1234 train.py
# Run on the worker node:
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 --master_addr=123.456.123.456 --master_port=1234 train.py
```

It is a good idea to benchmark your interconnect (e.g. iperf3). In particular, if you don't have Infiniband then also prepend `NCCL_IB_DISABLE=1` to the above launches. Your multinode training will work, but most likely _crawl_. By default checkpoints are periodically written to the `--out_dir`. We can sample from the model by simply `python sample.py`.

Finally, to train on a single GPU simply run the `python train.py` script. Have a look at all of its args, the script tries to be very readable, hackable and transparent. You'll most likely want to tune a number of those variables depending on your needs.

## baselines

OpenAI GPT-2 checkpoints allow us to get some baselines in place for openwebtext. We can get the numbers as follows:

```sh
$ python train.py config/eval_gpt2.py
$ python train.py config/eval_gpt2_medium.py
$ python train.py config/eval_gpt2_large.py
$ python train.py config/eval_gpt2_xl.py
```

and observe the following losses on train and val:

| model | params | train loss | val loss |
| ------| ------ | ---------- | -------- |
| gpt2 | 124M         | 3.11  | 3.12     |
| gpt2-medium | 350M  | 2.85  | 2.84     |
| gpt2-large | 774M   | 2.66  | 2.67     |
| gpt2-xl | 1558M     | 2.56  | 2.54     |

However, we have to note that GPT-2 was trained on (closed, never released) WebText, while OpenWebText is just a best-effort open reproduction of this dataset. This means there is a dataset domain gap. Indeed, taking the GPT-2 (124M) checkpoint and finetuning on OWT directly for a while reaches loss down to ~2.85. This then becomes the more appropriate baseline w.r.t. reproduction.

## finetuning

Finetuning is no different than training, we just make sure to initialize from a pretrained model and train with a smaller learning rate. For an example of how to finetune a GPT on new text go to `data/shakespeare` and run `prepare.py` to download the tiny shakespeare dataset and render it into a `train.bin` and `val.bin`, using the OpenAI BPE tokenizer from GPT-2. Unlike OpenWebText this will run in seconds. Finetuning can take very little time, e.g. on a single GPU just a few minutes. Run an example finetuning like:

```sh
python train.py config/finetune_shakespeare.py
```

This will load the config parameter overrides in `config/finetune_shakespeare.py` (I didn't tune them much though). Basically, we initialize from a GPT2 checkpoint with `init_from` and train as normal, except shorter and with a small learning rate. If you're running out of memory try decreasing the model size (they are `{'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}`) or possibly decreasing the `block_size` (context length). The best checkpoint (lowest validation loss) will be in the `out_dir` directory, e.g. in `out-shakespeare` by default, per the config file. You can then run the code in `sample.py --out_dir=out-shakespeare`:

```
THEODORE:
Thou shalt sell me to the highest bidder: if I die,
I sell thee to the first; if I go mad,
I sell thee to the second; if I
lie, I sell thee to the third; if I slay,
I sell thee to the fourth: so buy or sell,
I tell thee again, thou shalt not sell my
possession.

JULIET:
And if thou steal, thou shalt not sell thyself.

THEODORE:
I do not steal; I sell the stolen goods.

THEODORE:
Thou know'st not what thou sell'st; thou, a woman,
Thou art ever a victim, a thing of no worth:
Thou hast no right, no right, but to be sold.
```

Whoa there, GPT, entering some dark place over there. I didn't really tune the hyperparameters in the config too much, feel free to try!

## sampling / inference

Use the script `sample.py` to sample either from pre-trained GPT-2 models released by OpenAI, or from a model you trained yourself. For example, here is a way to sample from the largest available `gpt2-xl` model:

```sh
python sample.py \
    --init_from=gpt2-xl \
    --start="What is the answer to life, the universe, and everything?" \
    --num_samples=5 --max_new_tokens=100
```

If you'd like to sample from a model you trained, use the `--out_dir` to point the code appropriately. You can also prompt the model with some text from a file, e.g. ```python sample.py --start=FILE:prompt.txt```.

## efficiency notes

For simple model benchmarking and profiling, `bench.py` might be useful. It's identical to what happens in the meat of the training loop of `train.py`, but omits much of the other complexities.

Note that the code by default uses [PyTorch 2.0](https://pytorch.org/get-started/pytorch-2.0/). At the time of writing (Dec 29, 2022) this makes `torch.compile()` available in the nightly release. The improvement from the one line of code is noticeable, e.g. cutting down iteration time from ~250ms / iter to 135ms / iter. Nice work PyTorch team!

## todos

- Investigate and add FSDP instead of DDP
- Eval zero-shot perplexities on standard evals (e.g. LAMBADA? HELM? etc.)
- Finetune the finetuning script, I think the hyperparams are not great
- Schedule for linear batch size increase during training
- Incorporate other embeddings (rotary, alibi)
- Separate out the optim buffers from model params in checkpoints I think
- Additional logging around network health (e.g. gradient clip events, magnitudes)
- Few more investigations around better init etc.

## troubleshooting

Note that by default this repo uses PyTorch 2.0 (i.e. `torch.compile`). This is fairly new and experimental, and not yet available on all platforms (e.g. Windows). If you're running into related error messages try to disable this by adding `--compile=False` flag. This will slow down the code but at least it will run.

For some context on this repository, GPT, and language modeling it might be helpful to watch my [Zero To Hero series](https://karpathy.ai/zero-to-hero.html). Specifically, the [GPT video](https://www.youtube.com/watch?v=kCc8FmEb1nY) is popular if you have some prior language modeling context.

For more questions/discussions feel free to stop by **#nanoGPT** on Discord:

[![](https://dcbadge.vercel.app/api/server/3zy8kqD9Cp?compact=true&style=flat)](https://discord.gg/3zy8kqD9Cp)

## acknowledgements

All nanoGPT experiments are powered by GPUs on [Lambda labs](https://lambdalabs.com), my favorite Cloud GPU provider. Thank you Lambda labs for sponsoring nanoGPT!
# nanogpt_my
# nanogpt_my
