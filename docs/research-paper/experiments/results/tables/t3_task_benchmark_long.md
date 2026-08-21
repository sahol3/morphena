**Referred-state storyboard benchmark (long-sparse): all methods**

| method | family | frames | tokens | recall | scene_coverage | cadence | utility | utility_per_10k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frameforge_storyboard | Morphena | 24 | 164 | 1 | 1 | 0 | 0.995 | 60.67 |
| every_frame_raw | Raw baseline | 3520 | 5491200 | 1 | 1 | 1 | 1 | 0.0018 |
| one_fps_raw | Raw baseline | 352 | 549120 | 0.25 | 1 | 1 | 0.2575 | 0.0047 |
| uniform_budget_raw | Raw baseline | 24 | 37440 | 0 | 1 | 0.0165 | 0.0051 | 0.0014 |
| scene_start_fill_raw | Raw baseline | 23 | 35880 | 0 | 1 | 0.0011 | 0.005 | 0.0014 |
| global_top_change_raw | Raw baseline | 24 | 37440 | 0 | 0.75 | 0 | 0.0037 | 0.001 |
| scene_change_hybrid_raw | Raw baseline | 24 | 37440 | 0 | 1 | 0 | 0.005 | 0.0013 |
| uniform_budget_packaged | Packaged baseline | 24 | 569 | 0 | 1 | 0.0165 | 0.0051 | 0.0893 |
| scene_start_fill_packaged | Packaged baseline | 23 | 569 | 0 | 1 | 0.0011 | 0.005 | 0.088 |
| global_top_change_packaged | Packaged baseline | 24 | 569 | 0 | 0.75 | 0 | 0.0037 | 0.0659 |
| scene_change_hybrid_packaged | Packaged baseline | 24 | 569 | 0 | 1 | 0 | 0.005 | 0.0879 |
| dense_uniform_4x_packaged | Dense packaged stress | 96 | 2225 | 0 | 1 | 0.7905 | 0.009 | 0.0402 |
| dense_phase_sweep_4x_packaged | Dense packaged stress | 96 | 2225 | 0.1875 | 1 | 0.8007 | 0.1946 | 0.8747 |
| dense_uniform_8x_packaged | Dense packaged stress | 192 | 4433 | 0.1875 | 1 | 1 | 0.1956 | 0.4413 |
| dense_phase_sweep_8x_packaged | Dense packaged stress | 192 | 4433 | 0.25 | 1 | 1 | 0.2575 | 0.5809 |
| dense_uniform_12x_packaged | Dense packaged stress | 288 | 6641 | 0.0625 | 1 | 1 | 0.0719 | 0.1082 |
| dense_phase_sweep_12x_packaged | Dense packaged stress | 288 | 6641 | 0.4375 | 1 | 1 | 0.4431 | 0.6673 |
| dense_uniform_16x_packaged | Dense packaged stress | 384 | 8849 | 0.5 | 1 | 1 | 0.505 | 0.5707 |
| dense_phase_sweep_16x_packaged | Dense packaged stress | 384 | 8849 | 0.5 | 1 | 1 | 0.505 | 0.5707 |
| dense_uniform_32x_packaged | Dense packaged stress | 768 | 17681 | 0.625 | 1 | 1 | 0.6288 | 0.3556 |
| dense_phase_sweep_32x_packaged | Dense packaged stress | 768 | 17681 | 0.8125 | 1 | 1 | 0.8144 | 0.4606 |
| dense_uniform_64x_packaged | Dense packaged stress | 1536 | 35345 | 1 | 1 | 1 | 1 | 0.2829 |
| dense_phase_sweep_64x_packaged | Dense packaged stress | 1536 | 35345 | 1 | 1 | 1 | 1 | 0.2829 |
| dense_every_frame_packaged | Dense packaged stress | 3520 | 81161 | 1 | 1 | 1 | 1 | 0.1232 |
| dense_every_frame_packaged | Dense packaged stress | 3520 | 81161 | 1 | 1 | 1 | 1 | 0.1232 |
