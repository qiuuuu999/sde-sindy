| system      | rule                        |   resamples |   regressions |   solves |   timeouts |    cpu_s |   solves_per_resample |   cpu_s_per_resample |   ms_per_solve |
|:------------|:----------------------------|------------:|--------------:|---------:|-----------:|---------:|----------------------:|---------------------:|---------------:|
| double_well | CV (Oct 13)                 |         100 |         11200 |   302300 |          0 | 5.48e+03 |              3.02e+03 |            54.8      |           18.1 |
| double_well | path (stop=full), all rules |         100 |         11200 |   136029 |          0 | 4.72e+03 |              1.36e+03 |            47.2      |           34.7 |
| double_well | PASTIS only (early stop)    |         100 |         11200 |    66163 |        nan | 1.76e+03 |            662        |            17.6      |           26.5 |
| vdp         | CV (Oct 13)                 |         100 |         14000 |   964377 |          0 | 7.8e+04  |              9.64e+03 |           780        |           80.9 |
| vdp         | path (stop=full), all rules |         100 |         14000 |   438540 |         48 | 3.23e+05 |              4.39e+03 |             3.23e+03 |          736   |
| vdp         | PASTIS only (early stop)    |         100 |         14000 |   160053 |        nan | 1.85e+04 |              1.6e+03  |           185        |          115   |
| lorenz      | path (stop=ic), all rules   |         100 |         14000 |   330123 |          7 | 1.14e+05 |              3.3e+03  |             1.14e+03 |          344   |
| lorenz      | PASTIS only (early stop)    |         100 |         14000 |   284325 |        nan | 7.16e+04 |              2.84e+03 |           716        |          252   |