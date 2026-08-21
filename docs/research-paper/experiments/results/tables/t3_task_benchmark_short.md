**Referred-state storyboard benchmark (short): all methods**

| method | family | frames | tokens | recall | scene_coverage | cadence | utility | utility_per_10k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frameforge_storyboard | Morphena | 24 | 164 | 1 | 1 | 0.1399 | 0.9957 | 60.71 |
| every_frame_raw | Raw baseline | 880 | 1372800 | 1 | 1 | 1 | 1 | 0.0073 |
| one_fps_raw | Raw baseline | 88 | 137280 | 0.375 | 1 | 1 | 0.3812 | 0.0278 |
| uniform_budget_raw | Raw baseline | 24 | 37440 | 0 | 1 | 0.7593 | 0.0088 | 0.0023 |
| scene_start_fill_raw | Raw baseline | 23 | 35880 | 0.0625 | 1 | 0.3846 | 0.0688 | 0.0192 |
| global_top_change_raw | Raw baseline | 24 | 37440 | 0 | 0.75 | 0.001 | 0.0038 | 0.001 |
| scene_change_hybrid_raw | Raw baseline | 24 | 37440 | 0 | 1 | 0.0695 | 0.0053 | 0.0014 |
| uniform_budget_packaged | Packaged baseline | 24 | 569 | 0 | 1 | 0.7593 | 0.0088 | 0.1546 |
| scene_start_fill_packaged | Packaged baseline | 23 | 569 | 0.0625 | 1 | 0.3846 | 0.0688 | 1.2091 |
| global_top_change_packaged | Packaged baseline | 24 | 569 | 0 | 0.75 | 0.001 | 0.0038 | 0.066 |
| scene_change_hybrid_packaged | Packaged baseline | 24 | 569 | 0 | 1 | 0.0695 | 0.0053 | 0.094 |
| dense_uniform_4x_packaged | Dense packaged stress | 96 | 2225 | 0.4375 | 1 | 1 | 0.4431 | 1.9916 |
| dense_phase_sweep_4x_packaged | Dense packaged stress | 96 | 2225 | 0.4375 | 1 | 1 | 0.4431 | 1.9916 |
| dense_uniform_8x_packaged | Dense packaged stress | 192 | 4433 | 0.5625 | 1 | 1 | 0.5669 | 1.2788 |
| dense_phase_sweep_8x_packaged | Dense packaged stress | 192 | 4433 | 0.6875 | 1 | 1 | 0.6906 | 1.5579 |
| dense_uniform_12x_packaged | Dense packaged stress | 288 | 6641 | 0.875 | 1 | 1 | 0.8762 | 1.3195 |
| dense_phase_sweep_12x_packaged | Dense packaged stress | 288 | 6641 | 1 | 1 | 1 | 1 | 1.5058 |
| dense_uniform_16x_packaged | Dense packaged stress | 384 | 8849 | 1 | 1 | 1 | 1 | 1.1301 |
| dense_phase_sweep_16x_packaged | Dense packaged stress | 384 | 8849 | 1 | 1 | 1 | 1 | 1.1301 |
| dense_uniform_32x_packaged | Dense packaged stress | 768 | 17681 | 1 | 1 | 1 | 1 | 0.5656 |
| dense_phase_sweep_32x_packaged | Dense packaged stress | 768 | 17681 | 1 | 1 | 1 | 1 | 0.5656 |
| dense_uniform_64x_packaged | Dense packaged stress | 880 | 20441 | 1 | 1 | 1 | 1 | 0.4892 |
| dense_phase_sweep_64x_packaged | Dense packaged stress | 880 | 20441 | 1 | 1 | 1 | 1 | 0.4892 |
