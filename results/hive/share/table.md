# Hive synapse sharing: dog B imports dog A's learned mushroom-body change

threat_value: ~1.0 untrained, lower = learned safe. gap = extinguisher - exit
(positive = exit specifically learned). static = no-simulation estimate from B's
calibrated KC profile; live = mean of 3 fresh test trials on B's own spiking.
B is never trained. A: exit + safe-channel DAN dopamine, extinguisher unpaired (x20).
C: mirror (extinguisher paired, exit unpaired). Same wiring/graph/pattern map,
different noise seeds.

## flywire

| seed | cond | exit static | ext static | gap static | exit live | ext live | gap live | hazard live |
|---|---|---|---|---|---|---|---|---|
| 10 | donor A (trained) | 0.823 | 0.924 | 0.101 | | | | |
| 10 | B_none | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| 10 | B_from_A | 0.848 | 0.927 | 0.078 | 0.836 | 0.927 | 0.090 | 0.934 |
| 10 | B_from_C | 0.948 | 0.832 | -0.116 | 0.947 | 0.840 | -0.107 | 0.920 |
| 11 | donor A (trained) | 0.783 | 0.900 | 0.117 | | | | |
| 11 | B_none | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| 11 | B_from_A | 0.798 | 0.904 | 0.106 | 0.823 | 0.906 | 0.082 | 0.940 |
| 11 | B_from_C | 0.887 | 0.758 | -0.129 | 0.894 | 0.771 | -0.123 | 0.947 |
| 12 | donor A (trained) | 0.778 | 0.917 | 0.139 | | | | |
| 12 | B_none | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| 12 | B_from_A | 0.787 | 0.920 | 0.133 | 0.786 | 0.918 | 0.132 | 0.959 |
| 12 | B_from_C | 0.907 | 0.788 | -0.119 | 0.903 | 0.801 | -0.102 | 0.961 |
| 13 | donor A (trained) | 0.796 | 0.849 | 0.053 | | | | |
| 13 | B_none | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| 13 | B_from_A | 0.758 | 0.841 | 0.082 | 0.786 | 0.873 | 0.087 | 0.937 |
| 13 | B_from_C | 0.931 | 0.689 | -0.243 | 0.940 | 0.678 | -0.261 | 0.948 |
| 14 | donor A (trained) | 0.852 | 0.886 | 0.034 | | | | |
| 14 | B_none | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| 14 | B_from_A | 0.850 | 0.893 | 0.043 | 0.850 | 0.884 | 0.034 | 0.958 |
| 14 | B_from_C | 0.930 | 0.764 | -0.166 | 0.925 | 0.726 | -0.199 | 0.952 |

Means over 5 seeds (± SD):

| cond | exit static | ext static | gap static | exit live | ext live | gap live | n seeds gap_live>0 |
|---|---|---|---|---|---|---|---|
| B_none | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0/5 |
| B_from_A | 0.808 ± 0.040 | 0.897 ± 0.034 | 0.089 ± 0.033 | 0.817 ± 0.029 | 0.901 ± 0.023 | 0.085 ± 0.035 | 5/5 |
| B_from_C | 0.921 ± 0.024 | 0.766 ± 0.052 | -0.155 ± 0.053 | 0.922 ± 0.023 | 0.763 ± 0.063 | -0.159 ± 0.069 | 0/5 |
| A_merged | 0.802 ± 0.029 | 0.755 ± 0.046 | -0.047 ± 0.049 | 0.794 ± 0.033 | 0.751 ± 0.040 | -0.043 ± 0.042 | 1/5 |
| C_merged | 0.799 ± 0.034 | 0.756 ± 0.041 | -0.043 ± 0.046 | 0.803 ± 0.027 | 0.749 ± 0.050 | -0.053 ± 0.057 | 1/5 |

Donor A gap_static mean 0.089; donor C gap_static mean -0.163 (negative = extinguisher learned).
Two-way merge: A_merged / C_merged rows above (both exit and extinguisher should be low). Merge idempotence max |dw| over seeds: 0.00e+00.

Delta size (A): 15828 of 21438 KC->MBON synapses changed on average (min 15098, max 16396), JSON 250.9 KiB mean (max 260.2 KiB).

## shuffled

| seed | cond | exit static | ext static | gap static | exit live | ext live | gap live | hazard live |
|---|---|---|---|---|---|---|---|---|
| 10 | donor A (trained) | 0.800 | 0.754 | -0.046 | | | | |
| 10 | B_none | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| 10 | B_from_A | 0.810 | 0.688 | -0.122 | 0.765 | 0.647 | -0.118 | 0.827 |
| 10 | B_from_C | 0.835 | 0.673 | -0.163 | 0.771 | 0.699 | -0.072 | 0.714 |
| 11 | donor A (trained) | 0.825 | 0.786 | -0.039 | | | | |
| 11 | B_none | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| 11 | B_from_A | 0.828 | 0.763 | -0.066 | 0.754 | 0.774 | 0.021 | 0.923 |
| 11 | B_from_C | 0.848 | 0.764 | -0.085 | 0.827 | 0.766 | -0.062 | 0.898 |
| 12 | donor A (trained) | 0.937 | 0.988 | 0.052 | | | | |
| 12 | B_none | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| 12 | B_from_A | 0.935 | 0.988 | 0.053 | 0.936 | 0.986 | 0.050 | 0.995 |
| 12 | B_from_C | 0.973 | 0.921 | -0.052 | 0.971 | 0.917 | -0.054 | 0.996 |
| 13 | donor A (trained) | 0.879 | 0.843 | -0.036 | | | | |
| 13 | B_none | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| 13 | B_from_A | 0.883 | 0.838 | -0.045 | 0.888 | 0.820 | -0.067 | 0.982 |
| 13 | B_from_C | 0.923 | 0.811 | -0.112 | 0.932 | 0.802 | -0.130 | 0.986 |
| 14 | donor A (trained) | 0.951 | 0.917 | -0.034 | | | | |
| 14 | B_none | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| 14 | B_from_A | 0.950 | 0.912 | -0.038 | 0.954 | 0.909 | -0.045 | 0.965 |
| 14 | B_from_C | 0.960 | 0.895 | -0.065 | 0.965 | 0.900 | -0.065 | 0.971 |

Means over 5 seeds (± SD):

| cond | exit static | ext static | gap static | exit live | ext live | gap live | n seeds gap_live>0 |
|---|---|---|---|---|---|---|---|
| B_none | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0/5 |
| B_from_A | 0.881 ± 0.062 | 0.838 ± 0.119 | -0.044 ± 0.063 | 0.859 ± 0.094 | 0.827 ± 0.130 | -0.032 ± 0.068 | 2/5 |
| B_from_C | 0.908 ± 0.063 | 0.813 ± 0.101 | -0.095 ± 0.044 | 0.893 ± 0.089 | 0.817 ± 0.092 | -0.076 ± 0.031 | 0/5 |
| A_merged | 0.875 ± 0.068 | 0.825 ± 0.081 | -0.050 ± 0.020 | 0.878 ± 0.069 | 0.829 ± 0.074 | -0.049 ± 0.036 | 0/5 |
| C_merged | 0.879 ± 0.067 | 0.824 ± 0.075 | -0.055 ± 0.038 | 0.867 ± 0.080 | 0.811 ± 0.102 | -0.056 ± 0.046 | 0/5 |

Donor A gap_static mean -0.021; donor C gap_static mean -0.080 (negative = extinguisher learned).
Two-way merge: A_merged / C_merged rows above (both exit and extinguisher should be low). Merge idempotence max |dw| over seeds: 0.00e+00.

Delta size (A): 7877 of 12812 KC->MBON synapses changed on average (min 7537, max 8652), JSON 122.2 KiB mean (max 134.5 KiB).

## Delta compression (dog B static threat_value, exit / extinguisher)

| wiring | seed | min_abs | synapses sent | JSON KiB | exit | extinguisher |
|---|---|---|---|---|---|---|
| flywire | 10 | 1e-06 | 15084 | 238.1 | 0.826 | 0.926 |
| flywire | 10 | 0.001 | 8745 | 114.4 | 0.826 | 0.926 |
| flywire | 10 | 0.01 | 3476 | 45.5 | 0.826 | 0.928 |
| flywire | 10 | 0.03 | 1227 | 16.1 | 0.828 | 0.932 |
| flywire | 11 | 1e-06 | 16362 | 260.0 | 0.808 | 0.899 |
| flywire | 11 | 0.001 | 10828 | 141.6 | 0.808 | 0.899 |
| flywire | 11 | 0.01 | 5134 | 67.1 | 0.808 | 0.899 |
| flywire | 11 | 0.03 | 2016 | 26.4 | 0.810 | 0.903 |
| flywire | 12 | 1e-06 | 16386 | 260.0 | 0.778 | 0.919 |
| flywire | 12 | 0.001 | 10938 | 143.1 | 0.778 | 0.919 |
| flywire | 12 | 0.01 | 4377 | 57.2 | 0.778 | 0.920 |
| flywire | 12 | 0.03 | 1627 | 21.4 | 0.779 | 0.925 |
| flywire | 13 | 1e-06 | 15919 | 253.1 | 0.768 | 0.854 |
| flywire | 13 | 0.001 | 10857 | 142.1 | 0.768 | 0.854 |
| flywire | 13 | 0.01 | 4486 | 58.7 | 0.768 | 0.855 |
| flywire | 13 | 0.03 | 1774 | 23.3 | 0.769 | 0.859 |
| flywire | 14 | 1e-06 | 15342 | 242.8 | 0.861 | 0.888 |
| flywire | 14 | 0.001 | 9178 | 120.0 | 0.861 | 0.888 |
| flywire | 14 | 0.01 | 3612 | 47.2 | 0.862 | 0.889 |
| flywire | 14 | 0.03 | 1181 | 15.5 | 0.865 | 0.893 |
| shuffled | 10 | 1e-06 | 7528 | 116.5 | 0.781 | 0.687 |
| shuffled | 10 | 0.001 | 3529 | 45.0 | 0.781 | 0.687 |
| shuffled | 10 | 0.01 | 600 | 7.7 | 0.782 | 0.688 |
| shuffled | 10 | 0.03 | 214 | 2.8 | 0.786 | 0.691 |
| shuffled | 11 | 1e-06 | 7663 | 119.2 | 0.800 | 0.772 |
| shuffled | 11 | 0.001 | 5295 | 67.5 | 0.800 | 0.772 |
| shuffled | 11 | 0.01 | 2100 | 26.8 | 0.800 | 0.772 |
| shuffled | 11 | 0.03 | 984 | 12.6 | 0.803 | 0.773 |
| shuffled | 12 | 1e-06 | 7667 | 118.1 | 0.937 | 0.989 |
| shuffled | 12 | 0.001 | 2891 | 36.8 | 0.937 | 0.989 |
| shuffled | 12 | 0.01 | 532 | 6.8 | 0.938 | 0.990 |
| shuffled | 12 | 0.03 | 162 | 2.2 | 0.942 | 0.997 |
| shuffled | 13 | 1e-06 | 8650 | 134.5 | 0.889 | 0.832 |
| shuffled | 13 | 0.001 | 5562 | 70.8 | 0.889 | 0.832 |
| shuffled | 13 | 0.01 | 1915 | 24.4 | 0.889 | 0.833 |
| shuffled | 13 | 0.03 | 815 | 10.5 | 0.891 | 0.836 |
| shuffled | 14 | 1e-06 | 7856 | 122.3 | 0.951 | 0.915 |
| shuffled | 14 | 0.001 | 4918 | 62.7 | 0.951 | 0.915 |
| shuffled | 14 | 0.01 | 1162 | 14.9 | 0.952 | 0.916 |
| shuffled | 14 | 0.03 | 417 | 5.4 | 0.957 | 0.920 |

