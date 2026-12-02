# RoboDojo Evaluation Summary

## Overview (by capability dimension)

Progress † marks incomplete evaluation (126 = 42 tasks × 3 seeds). Cells show `mean ±std` across seeds; scores reflect completed cells only. Policies are sorted by overall Avg SR.

| Policy | Progress | Generalization SR (%) | Generalization Score | Precision SR (%) | Precision Score | Long-Horizon SR (%) | Long-Horizon Score | Memory SR (%) | Memory Score | Open SR (%) | Open Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MevoY-WAM-Mutual-0 | 100% | 13.00 ±0.83 | 18.60 ±0.93 | 10.08 ±0.47 | 19.10 ±0.35 | 17.92 ±0.92 | 28.12 ±0.68 | 9.11 ±1.10 | 10.34 ±1.03 | 1.17 ±0.47 | 1.39 ±0.50 | 10.26 ±0.18 | 15.51 ±0.06 |

## Generalization: Standard vs Random (25 episodes each)

Each cell shows `mean ±std` across seeds, averaged over the 12 Generalization tasks with completed data for that half. Δ = Random − Standard (mean SR). Sorted by Standard SR.

| Policy | Standard SR (%) | Standard Score | Random SR (%) | Random Score | Δ SR | Δ Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MevoY-WAM-Mutual-0 | 22.11 ±1.03 | 29.51 ±1.42 | 3.89 ±1.40 | 7.69 ±1.70 | -18.22 | -21.82 |

### Per-task Standard vs Random

Additional view only: each of the 12 Generalization tasks is listed as the 25-episode standard split and its `_random` sibling. Columns match the per-policy all-task tables. Existing merged 50-episode scores are unchanged.

#### MevoY-WAM-Mutual-0

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>stack_bowls</nobr> | 92.00 | 93.20 | 88.00 | 89.80 | 76.00 | 79.60 | 85.33 ±8.00 | 87.53 ±6.80 |
| <nobr>stack_bowls_random</nobr> | 4.00 | 13.00 | 8.00 | 14.60 | 12.00 | 15.60 | 8.00 ±4.00 | 14.40 ±1.30 |
| <nobr>push_T</nobr> | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 ±0.00 | 0.00 ±0.00 |
| <nobr>push_T_random</nobr> | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 ±0.00 | 0.00 ±0.00 |
| <nobr>pack_objects_into_box</nobr> | 12.00 | 36.20 | 4.00 | 25.80 | 16.00 | 34.80 | 10.67 ±6.00 | 32.27 ±5.20 |
| <nobr>pack_objects_into_box_random</nobr> | 0.00 | 12.80 | 0.00 | 14.60 | 0.00 | 13.80 | 0.00 ±0.00 | 13.73 ±0.90 |
| <nobr>fold_clothes</nobr> | 64.00 | 67.20 | 72.00 | 74.40 | 60.00 | 65.60 | 65.33 ±6.00 | 69.07 ±4.40 |
| <nobr>fold_clothes_random</nobr> | 20.00 | 23.20 | 12.00 | 17.60 | 28.00 | 32.80 | 20.00 ±8.00 | 24.53 ±7.60 |
| <nobr>hang_mugs</nobr> | 12.00 | 27.00 | 4.00 | 21.00 | 20.00 | 37.00 | 12.00 ±8.00 | 28.33 ±8.00 |
| <nobr>hang_mugs_random</nobr> | 0.00 | 1.80 | 0.00 | 4.20 | 0.00 | 4.80 | 0.00 ±0.00 | 3.60 ±1.50 |
| <nobr>sweep_blocks</nobr> | 0.00 | 0.00 | 4.00 | 4.00 | 4.00 | 4.00 | 2.67 ±2.00 | 2.67 ±2.00 |
| <nobr>sweep_blocks_random</nobr> | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 ±0.00 | 0.00 ±0.00 |
| <nobr>pour_liquid_into_cup</nobr> | 56.00 | 56.00 | 48.00 | 48.00 | 56.00 | 56.00 | 53.33 ±4.00 | 53.33 ±4.00 |
| <nobr>pour_liquid_into_cup_random</nobr> | 0.00 | 0.00 | 16.00 | 16.00 | 20.00 | 20.00 | 12.00 ±10.00 | 12.00 ±10.00 |
| <nobr>make_toast</nobr> | 8.00 | 23.00 | 4.00 | 8.00 | 8.00 | 18.00 | 6.67 ±2.00 | 16.33 ±7.50 |
| <nobr>make_toast_random</nobr> | 0.00 | 6.00 | 0.00 | 2.00 | 0.00 | 12.00 | 0.00 ±0.00 | 6.67 ±5.00 |
| <nobr>arrange_largest_number</nobr> | 0.00 | 5.60 | 0.00 | 6.80 | 0.00 | 5.20 | 0.00 ±0.00 | 5.87 ±0.80 |
| <nobr>arrange_largest_number_random</nobr> | 0.00 | 2.40 | 0.00 | 2.20 | 0.00 | 0.80 | 0.00 ±0.00 | 1.80 ±0.80 |
| <nobr>sort_nesting_dolls_by_size</nobr> | 8.00 | 8.00 | 8.00 | 8.00 | 8.00 | 8.00 | 8.00 ±0.00 | 8.00 ±0.00 |
| <nobr>sort_nesting_dolls_by_size_random</nobr> | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 ±0.00 | 0.00 ±0.00 |
| <nobr>store_laptop_and_headphones</nobr> | 4.00 | 24.80 | 8.00 | 23.20 | 24.00 | 38.40 | 12.00 ±10.00 | 28.80 ±7.60 |
| <nobr>store_laptop_and_headphones_random</nobr> | 0.00 | 4.80 | 16.00 | 24.00 | 4.00 | 12.00 | 6.67 ±8.00 | 13.60 ±9.60 |
| <nobr>stack_blocks</nobr> | 16.00 | 27.40 | 8.00 | 21.20 | 4.00 | 17.20 | 9.33 ±6.00 | 21.93 ±5.10 |
| <nobr>stack_blocks_random</nobr> | 0.00 | 1.20 | 0.00 | 2.40 | 0.00 | 2.40 | 0.00 ±0.00 | 2.00 ±0.60 |
| **Avg Standard** | 22.67 | 30.70 | 20.67 | 27.52 | 23.00 | 30.32 | 22.11 ±1.17 | 29.51 ±1.59 |
| **Avg Random** | 2.00 | 5.43 | 4.33 | 8.13 | 5.33 | 9.52 | 3.89 ±1.67 | 7.69 ±2.04 |

## MevoY-WAM-Mutual-0

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>align_blocks</nobr> | 0.00 | 0.00 | 0.00 | 0.00 | 2.00 | 2.00 | 0.67 ±1.00 | 0.67 ±1.00 |
| <nobr>arrange_largest_number</nobr> | 0.00 | 4.00 | 0.00 | 4.50 | 0.00 | 3.00 | 0.00 ±0.00 | 3.83 ±0.75 |
| <nobr>build_tower</nobr> | 42.00 | 52.40 | 44.00 | 53.60 | 48.00 | 58.40 | 44.67 ±3.00 | 54.80 ±3.00 |
| <nobr>classify_objects</nobr> | 2.00 | 6.70 | 0.00 | 5.60 | 2.00 | 7.40 | 1.33 ±1.00 | 6.57 ±0.90 |
| <nobr>classify_objects_by_language</nobr> | 0.00 | 0.60 | 0.00 | 2.00 | 0.00 | 0.60 | 0.00 ±0.00 | 1.07 ±0.70 |
| <nobr>cover_blocks</nobr> | 22.00 | 26.90 | 14.00 | 19.50 | 20.00 | 25.40 | 18.67 ±4.00 | 23.93 ±3.70 |
| <nobr>deposit_coin</nobr> | 2.00 | 8.40 | 4.00 | 11.20 | 0.00 | 5.60 | 2.00 ±2.00 | 8.40 ±2.80 |
| <nobr>fasten_screws</nobr> | 0.00 | 23.20 | 0.00 | 26.00 | 8.00 | 28.20 | 2.67 ±4.00 | 25.80 ±2.50 |
| <nobr>fill_egg_holder</nobr> | 0.00 | 5.20 | 0.00 | 6.20 | 0.00 | 5.50 | 0.00 ±0.00 | 5.63 ±0.50 |
| <nobr>fill_pen_holder</nobr> | 8.00 | 16.10 | 8.00 | 17.40 | 0.00 | 10.10 | 5.33 ±4.00 | 14.53 ±3.65 |
| <nobr>fold_clothes</nobr> | 42.00 | 45.20 | 42.00 | 46.00 | 44.00 | 49.20 | 42.67 ±1.00 | 46.80 ±2.00 |
| <nobr>general_pickup</nobr> | 4.00 | 4.00 | 10.00 | 10.00 | 8.00 | 8.00 | 7.33 ±3.00 | 7.33 ±3.00 |
| <nobr>hang_mugs</nobr> | 6.00 | 14.40 | 2.00 | 12.60 | 10.00 | 20.90 | 6.00 ±4.00 | 15.97 ±4.15 |
| <nobr>imitate_sorting_sequence</nobr> | 0.00 | 1.90 | 0.00 | 1.70 | 0.00 | 2.70 | 0.00 ±0.00 | 2.10 ±0.50 |
| <nobr>insert_key</nobr> | 0.00 | 13.20 | 0.00 | 14.40 | 0.00 | 14.10 | 0.00 ±0.00 | 13.90 ±0.60 |
| <nobr>insert_tubes</nobr> | 10.00 | 27.60 | 8.00 | 27.60 | 12.00 | 30.40 | 10.00 ±2.00 | 28.53 ±1.40 |
| <nobr>make_kong</nobr> | 20.00 | 20.00 | 18.00 | 18.00 | 22.00 | 22.00 | 20.00 ±2.00 | 20.00 ±2.00 |
| <nobr>make_toast</nobr> | 4.00 | 14.50 | 2.00 | 5.00 | 4.00 | 15.00 | 3.33 ±1.00 | 11.50 ±5.00 |
| <nobr>match_and_pick_from_conveyor</nobr> | 40.00 | 40.00 | 34.00 | 34.00 | 30.00 | 30.00 | 34.67 ±5.00 | 34.67 ±5.00 |
| <nobr>organize_table</nobr> | 14.00 | 60.00 | 12.00 | 62.50 | 8.00 | 60.00 | 11.33 ±3.00 | 60.83 ±1.25 |
| <nobr>pack_objects_into_box</nobr> | 6.00 | 24.50 | 2.00 | 20.20 | 8.00 | 24.30 | 5.33 ±3.00 | 23.00 ±2.15 |
| <nobr>pick_from_conveyor_by_image</nobr> | 0.00 | 0.00 | 0.00 | 0.00 | 2.00 | 2.00 | 0.67 ±1.00 | 0.67 ±1.00 |
| <nobr>play_Xylophone</nobr> | 0.00 | 0.00 | 2.00 | 2.00 | 0.00 | 0.00 | 0.67 ±1.00 | 0.67 ±1.00 |
| <nobr>play_stacking_toy</nobr> | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.40 | 0.00 ±0.00 | 0.13 ±0.20 |
| <nobr>play_tic_tac_toe</nobr> | 12.00 | 20.10 | 14.00 | 26.80 | 10.00 | 18.50 | 12.00 ±2.00 | 21.80 ±4.15 |
| <nobr>plug_in_charger</nobr> | 4.00 | 4.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.33 ±2.00 | 1.33 ±2.00 |
| <nobr>pour_balls_into_vase</nobr> | 20.00 | 20.00 | 20.00 | 20.00 | 18.00 | 18.00 | 19.33 ±1.00 | 19.33 ±1.00 |
| <nobr>pour_by_language</nobr> | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 ±0.00 | 0.00 ±0.00 |
| <nobr>pour_liquid_into_cup</nobr> | 28.00 | 28.00 | 32.00 | 32.00 | 38.00 | 38.00 | 32.67 ±5.00 | 32.67 ±5.00 |
| <nobr>press_by_number</nobr> | 2.00 | 2.00 | 2.00 | 2.00 | 0.00 | 0.00 | 1.33 ±1.00 | 1.33 ±1.00 |
| <nobr>push_T</nobr> | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 ±0.00 | 0.00 ±0.00 |
| <nobr>put_bottles_into_dustbin</nobr> | 96.00 | 96.80 | 92.00 | 95.20 | 92.00 | 94.40 | 93.33 ±2.00 | 95.47 ±1.20 |
| <nobr>solve_equation</nobr> | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 ±0.00 | 0.00 ±0.00 |
| <nobr>sort_nesting_dolls_by_size</nobr> | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 ±0.00 | 4.00 ±0.00 |
| <nobr>stack_blocks</nobr> | 8.00 | 14.30 | 4.00 | 11.80 | 2.00 | 9.80 | 4.67 ±3.00 | 11.97 ±2.25 |
| <nobr>stack_blocks_by_language</nobr> | 0.00 | 0.80 | 2.00 | 2.00 | 0.00 | 0.80 | 0.67 ±1.00 | 1.20 ±0.60 |
| <nobr>stack_bowls</nobr> | 48.00 | 53.10 | 48.00 | 52.20 | 44.00 | 47.60 | 46.67 ±2.00 | 50.97 ±2.75 |
| <nobr>store_laptop_and_headphones</nobr> | 2.00 | 14.80 | 12.00 | 23.60 | 14.00 | 25.20 | 9.33 ±6.00 | 21.20 ±5.20 |
| <nobr>store_tools_in_toolbox</nobr> | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.50 | 0.00 ±0.00 | 0.17 ±0.25 |
| <nobr>swap_T</nobr> | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 ±0.00 | 0.00 ±0.00 |
| <nobr>swap_blocks</nobr> | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 ±0.00 | 0.00 ±0.00 |
| <nobr>sweep_blocks</nobr> | 0.00 | 0.00 | 2.00 | 2.00 | 2.00 | 2.00 | 1.33 ±1.00 | 1.33 ±1.00 |
| **Avg (per seed)** | 10.62 | 15.87 | 10.33 | 15.99 | 10.76 | 16.29 | 10.57 ±0.21 | 16.05 ±0.21 |
