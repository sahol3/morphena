**Event-needle benchmark: every method, same source and accounting**

| method | family | frames | tokens | recall | scene_coverage | cadence | utility | utility_per_10k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frameforge | Morphena | 32 | 3615 | 1 | 1 | 0.2636 | 0.9411 | 2.6033 |
| every_frame_raw | Raw baseline | 900 | 1404000 | 1 | 1 | 1 | 1 | 0.0071 |
| one_fps_raw | Raw baseline | 90 | 140400 | 0 | 1 | 1 | 0.2 | 0.0142 |
| uniform_budget_raw | Raw baseline | 32 | 49920 | 0.25 | 1 | 1 | 0.4 | 0.0801 |
| scene_start_fill_raw | Raw baseline | 31 | 48360 | 0 | 1 | 0.6951 | 0.1756 | 0.0363 |
| global_top_change_raw | Raw baseline | 32 | 49920 | 1 | 1 | 0.2466 | 0.9397 | 0.1882 |
| scene_change_hybrid_raw | Raw baseline | 32 | 49920 | 1 | 1 | 0.2466 | 0.9397 | 0.1882 |
| uniform_budget_packaged | Packaged baseline | 32 | 3615 | 0.25 | 1 | 1 | 0.4 | 1.1065 |
| global_top_change_packaged | Packaged baseline | 32 | 3615 | 1 | 1 | 0.2466 | 0.9397 | 2.5995 |
