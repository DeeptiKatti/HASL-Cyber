# METRICS.md: what every number means

Every metric this project reports is one of:

| Label | Meaning |
|---|---|
| **MEASURED** | Timed with a clock or counted by the code while it actually ran (e.g. `time.perf_counter()`, `os.path.getsize`, bytes received on a socket). |
| **MODELED** | Computed from an equation and/or an *assumed parameter* (e.g. wireless delay from distance, radio energy, battery %). The inputs to the equation may be measured, but the result is still MODELED. |
| **MEANINGLESS** | Produced by an untrained toy model. Logged only so the pipeline is complete; it must not be interpreted. |

CSV column names carry the label as a suffix (`..._MEASURED`, `..._MODELED`, `..._MEANINGLESS`).

> **Environment caveat:** all drones and the Base Station run on **one laptop** (Windows 11, CPU-only) and talk over the
> **loopback network** (127.0.0.1). Loopback has no radio, so wireless delay, packet loss and radio energy can only be
> MODELED. Socket transfer times are real, but they are loopback times, not radio times.

---

## 1. `outputs/logs/mission_log.csv` (Phase 0 backend, `hasl/network/backend.py`)

One row per drone transmission received by the Base Station.

| Column | Unit | Label | How it is obtained |
|---|---|---|---|
| `timestamp` | date-time | — | Wall clock when the row was written |
| `source_drone` | — | — | Drone that sent the data |
| `tier` | — | — | Weak / Medium / Strong (from `configs/default.yaml`) |
| `route_path` | — | — | Route chosen by the PSO in `hasl/swarm/routing.py` (Phase 2; rows written before Phase 2 used 5 random candidates) |
| `num_relays_MEASURED` | count | MEASURED | Number of intermediate drones in `route_path` (route length − source − Base Station). **Phase 0: relays do not forward yet**; the data goes over one direct TCP connection |
| `total_distance_m_MODELED` | m | MODELED | Sum of Euclidean hop distances between *assumed* drone positions (seeded random in a 500 × 500 m area) |
| `socket_transfer_s_MEASURED` | s | MEASURED | `time.time()` at the server after the last byte arrived − `time.time()` on the drone just before `sendall` (same machine, same clock). Loopback TCP, includes pickle deserialisation start |
| `link_delay_s_MODELED` | s | MODELED | Σ over hops of `d × 1e-4 + 0.005` (formula kept from the July backend; constants are assumed, not derived). Replaced in Phase 3 by a bitrate + distance model |
| `client_compute_s_MEASURED` | s | MEASURED | `time.perf_counter()` around the drone's **toy** front-end forward pass |
| `payload_bytes_MEASURED` | bytes | MEASURED | Length of the byte string the server socket actually received (pickled payload incl. 196 × 512 float32 tensor) |
| `jpeg_bytes_MEASURED` | bytes | MEASURED | `os.path.getsize` of the compressed JPEG the drone loaded |
| `start_battery_pct_MODELED` | % | MODELED | Assumed starting battery (seeded uniform 65–100 %). **No energy is deducted in Phase 0**; per-drone energy accounting arrives in Phase 3 |
| `staleness_tau_MEASURED` | updates | MEASURED | Base Station model version at arrival − version the drone started from |
| `alpha_MODELED` | — | MODELED | α = 1 / (1 + τ)^γ, γ from config. **Logged only; not applied until Phase 4** (scaling logits, as the July code did, never changes the argmax prediction) |
| `toy_prediction_class_MEANINGLESS` | class id | MEANINGLESS | argmax of an **untrained, randomly initialised** toy Transformer. Replaced by the real ViT in Phase 3 |

## 2. Console metrics printed by `experiments/run_mission.py`

| Printed value | Unit | Label | How |
|---|---|---|---|
| Stitching time | s | MEASURED | `perf_counter` around `stitch_images` (4 DOTA tiles) |
| Original size / compressed size | KB | MEASURED | `os.path.getsize` of stitched map / compressed JPEG |
| Compression ratio | × | MEASURED | original bytes ÷ compressed bytes. **Note:** the stitched map is itself saved as a JPEG by OpenCV, so this is JPEG(default quality) → JPEG(q = 50), not raw → JPEG. Phase 1 reports raw-pixel → JPEG with DCT/quantisation/Huffman internals |
| Compression time | s | MEASURED | `perf_counter` around `compress_image` (includes file read/write) |
| send→ACK time | s | MEASURED | Drone-side `perf_counter` from `sendall` start to ACK fully received (loopback) |

## 2b. `outputs/logs/compression_results.csv` (Phase 1, `experiments/run_compression.py`)

One row per image × JPEG quality. Encoder: our numpy baseline JPEG (`hasl/imaging/jpeg_codec.py`):
JFIF, SOF0, 8-bit, 4:2:0 chroma subsampling, standard Huffman tables (ITU-T T.81 Annex K), libjpeg quality scaling.
**Every column in this file is MEASURED**: counted from the encoder's real arrays/bytes, timed with
`time.perf_counter()`, or computed directly from real pixels (PSNR, ratios). Nothing is modeled.

Images (all start from lossless PNG pixels, never from a JPEG):

| `image_id` | What it is |
|---|---|
| `frame_720x480` | DOTA tile `P0000_0_0.png` **centre-cropped to 1024×683 (3:2) and resized to 720×480** with `INTER_AREA`. A synthetic frame-sized image, **not a real camera frame**. Its PNG is written by OpenCV with default settings |
| `dota_tile_1024` | The original 1024×1024 DOTA v1.5 PNG tile (`png_bytes` = the dataset file's size) |
| `stitched_map` | OpenCV Stitcher (PANORAMA) of the 4 overlapping DOTA PNG tiles from `configs/default.yaml → mission.stitch_tiles`, saved as PNG (OpenCV defaults). Its size depends on the stitcher's warp (here 1803×1787) and includes black borders outside the warped area |

| Column | Unit | Meaning |
|---|---|---|
| `width`, `height` | px | Image size (before padding to whole 16×16 MCUs) |
| `quality` | 1–100 | JPEG quality (scales the Annex K quantisation tables like libjpeg) |
| `subsampling` | — | Chroma subsampling (`4:2:0` = Cb, Cr at half width and half height) |
| `raw_bytes_MEASURED` | bytes | **"Before" size** = W × H × 3 (8-bit RGB pixels) |
| `png_bytes_MEASURED` | bytes | Size of the lossless PNG file of the same pixels (for reference) |
| `ycbcr_samples_MEASURED` | samples | Samples after colour conversion + subsampling + padding (4:2:0 → 1.5 per pixel instead of 3) |
| `dct_coefficients_MEASURED` | count | Coefficients produced by the 8×8 DCT (= padded samples) |
| `nonzero_after_quant_MEASURED` | count | Coefficients that are still non-zero after quantisation |
| `zero_fraction_after_quant_MEASURED` | 0–1 | 1 − non-zero / total. Quantisation is the lossy step that creates these zeros |
| `dc_symbols_MEASURED` | count | One DC-difference symbol per 8×8 block |
| `ac_symbols_MEASURED` | count | (run, size) symbols, one per non-zero AC coefficient |
| `zrl_symbols_MEASURED` | count | ZRL symbols (a run of 16 zeros) |
| `eob_symbols_MEASURED` | count | End-of-block symbols (block ends in zeros) |
| `huffman_code_bits_MEASURED` | bits | Total length of the Huffman codes written |
| `amplitude_bits_MEASURED` | bits | Extra bits that give each coefficient's exact value |
| `entropy_bits_MEASURED` | bits | Huffman + amplitude bits (the entropy-coded data) |
| `stuffed_bytes_MEASURED` | bytes | 0x00 bytes inserted after every 0xFF in the scan (byte stuffing) |
| `header_bytes_MEASURED` | bytes | SOI + APP0 + DQT + SOF0 + DHT + SOS + EOI |
| `scan_bytes_MEASURED` | bytes | ⌈entropy_bits / 8⌉ + stuffed bytes |
| `jpeg_bytes_MEASURED` | bytes | **"After" size** = header + scan = size of the .jpg file written |
| `ratio_raw_to_jpeg_MEASURED` | × | raw_bytes / jpeg_bytes (**the compression ratio**) |
| `ratio_png_to_jpeg_MEASURED` | × | png_bytes / jpeg_bytes |
| `bits_per_pixel_MEASURED` | bpp | 8 × jpeg_bytes / (W × H) |
| `t_colour_s_MEASURED` | s | Padding + RGB→YCbCr + 4:2:0 subsampling + level shift |
| `t_dct_s_MEASURED` | s | Block split + 2-D DCT |
| `t_quant_s_MEASURED` | s | Divide by Q and round |
| `t_rle_s_MEASURED` | s | MCU ordering, zig-zag, DC differences, run-length symbols |
| `t_huffman_s_MEASURED` | s | Huffman code look-up for every symbol |
| `t_bitstream_s_MEASURED` | s | Bit packing + byte stuffing + headers |
| `t_total_s_MEASURED` | s | Sum of the six stages |
| `decoded_by_opencv_MEASURED` | bool | Our **.jpg file** was decoded by `cv2.imdecode` with the right shape (validity check) |
| `psnr_db_MEASURED` | dB | PSNR of our decoded JPEG vs the original RGB pixels: 10·log10(255² / MSE) over all channels |
| `opencv_jpeg_bytes_MEASURED` | bytes | OpenCV `imencode` at the same quality, 4:2:0, `JPEG_OPTIMIZE=0` (standard tables) |
| `opencv_psnr_db_MEASURED` | dB | PSNR of OpenCV's JPEG |
| `opencv_encode_s_MEASURED` | s | Time of the OpenCV `imencode` call |
| `size_diff_vs_opencv_pct_MEASURED` | % | 100 × (ours − OpenCV) / OpenCV |
| `psnr_diff_vs_opencv_db_MEASURED` | dB | ours − OpenCV |
| `timing_repeats` | count | Each encode is run this many times; times are the **median**. The output bytes are identical every time (checked) |

Notes:
* **Timings depend on the implementation.** Ours is Python/numpy; OpenCV's is optimised C (libjpeg-turbo with SIMD).
  So **stage timings show where the work goes**; they are *not* a speed comparison with OpenCV, and *not* the time a
  drone's hardware encoder would take. All times are on this laptop (Ryzen 7 7730U, CPU only).
* Why the sizes differ slightly from OpenCV: libjpeg uses an integer DCT and fixed-point colour conversion, and
  OpenCV writes a slightly different APP0 header. We use floating point. The quantisation and Huffman tables are
  identical (checked in `tests/test_jpeg.py`).
* Figures: `outputs/figures/jpeg_block_example.png` (one real 8×8 luminance block through DCT → Q → quantised →
  zig-zag → run-length symbols) and `outputs/figures/jpeg_original_vs_compressed.png` (original vs our JPEG, with
  sizes, ratio, PSNR and 128×128 centre crops).

## 2c. `outputs/logs/routing_results.csv` (Phase 2, `experiments/run_routing.py`)

One row per **source drone** of the 15-drone swarm (comm range 200 m, Base Station at (250, 250)).

**How routing works (for the viva):** two nodes are neighbours only within `comm_range_m`. PSO uses *random keys*:
each particle holds one number in [0, 1] per node; the route is decoded from the source by always moving to the
*unvisited* neighbour with the highest key until the Base Station is reached (so routes can never loop). A walk that
gets stuck is invalid and gets fitness `invalid_penalty + remaining distance`. Particles move with
`v ← w·v + c1·r1·(pbest − x) + c2·r2·(gbest − x)`. **Dijkstra** gives the shortest-distance route on the same graph.
**Exhaustive search** enumerates every loop-free route and gives the true optimum of F, so PSO can be checked.

**Fitness (default, from the report):** F = D − 0.4·B, with D = total route distance (m) and
**B = average battery % of all transmitting drones on the route = source + relays** (not the Base Station).
This is the team's definition (same as the July code) and B is never undefined: a direct route uses the source's own
battery. PSO beats Dijkstra only when a slightly longer route passes through drones with more battery
(e.g. Drone_5: Dijkstra's D5 → D6 → BS is 0.1 m shorter, but Drone_6 has 70 % battery, so D5 → D2 → BS has lower F).
*(An earlier Phase 2 run used B = relays only, with B = 0 for direct routes. That rewarded adding relays and was
replaced by this definition; its numbers are not used anywhere.)*

| Column | Unit | Label | Meaning |
|---|---|---|---|
| `source`, `tier` | — | — | Source drone and its tier |
| `feasible` | bool | MEASURED | A route to the BS exists within comm range and PSO found it |
| `route` | — | — | PSO route, source → relays → Base_Station |
| `relays_MEASURED` | count | MEASURED | Intermediate drones on the PSO route |
| `distance_m_MODELED` | m | MODELED | D of the PSO route (from assumed positions) |
| `transmitter_battery_avg_pct_MODELED` | % | MODELED | B of the PSO route: mean assumed battery of source + relays |
| `fitness_pso_MODELED` | m | MODELED | F of the PSO route |
| `fitness_dijkstra_MODELED` | m | MODELED | F of the Dijkstra (shortest-distance) route |
| `fitness_optimal_MODELED` | m | MODELED | True minimum of F over all loop-free routes (exhaustive search) |
| `pso_vs_dijkstra` | — | MEASURED | `better` / `equal` (within 1e-6) / `worse` |
| `pso_is_optimal` | bool | MEASURED | PSO's F equals the exhaustive optimum |
| `iterations_to_converge_MEASURED` | iterations | MEASURED | First iteration at which PSO's final global best was reached (0 = already in the random initial swarm) |
| `iterations_run_MEASURED` | iterations | MEASURED | Iterations actually run (early stop after `patience` iterations without improvement) |
| `time_s_MEASURED` | s | MEASURED | Wall-clock PSO time (`perf_counter`), this laptop |
| `dijkstra_route`, `dijkstra_relays_MEASURED`, `dijkstra_distance_m_MODELED`, `dijkstra_time_s_MEASURED` | | | Same, for Dijkstra |
| `exhaustive_routes_enumerated_MEASURED` | count | MEASURED | Number of loop-free routes from this source to the BS |
| `exhaustive_time_s_MEASURED` | s | MEASURED | Time of the exhaustive search |
| `pso_optimal_rate_over_seeds_MEASURED` | 0–1 | MEASURED | Fraction of `robustness_seeds` (10) independent PSO runs that reached the optimum |
| `pso_beats_or_equals_dijkstra_rate_over_seeds_MEASURED` | 0–1 | MEASURED | Fraction of those runs with F ≤ Dijkstra's F |

Figures: `outputs/figures/routing_pso_convergence.png` (global-best F and the swarm's mean personal-best F per
iteration, with Dijkstra's F as a dashed line, for the 5 sources farthest from the BS) and
`outputs/figures/routing_route_<source>.png` (all comm-range links in light grey, the **exact returned route**
highlighted, tier = marker shape, battery % next to each drone).

## 3. Legacy file: `outputs/logs/mission_log_july.csv`

The July 2026 runs (7 rows, kept unchanged because the report cites the
`Drone_1 -> Drone_13 -> Drone_9 -> Base_Station` run). Produced by `legacy/cyber_comm_backend.py`.

| Column | Unit | Label | Caveat |
|---|---|---|---|
| `Route_Path` | — | — | In the committed July code `pso_routing.py` had a SyntaxError, so the backend used its hard-coded fallback `Drone_1->Drone_4->Drone_9`. The first row (`Drone_1->Drone_13->Drone_9`) does **not** match that fallback; it was produced by a code version that is not in the repository, so how that route was chosen cannot be verified from the code. |
| `Total_Distance_m` | m | MODELED | From assumed positions |
| `Calculated_Latency_s` | s | MEASURED + MODELED **mixed** | Loopback socket time (measured) **plus** `d × 1e-4 + 0.005` per hop (modeled) |
| `Compressed_Size_KB` | KB | MEASURED | File size of `compressed_map.jpg` |
| `Remaining_Battery` | % | MODELED | The drone's **assumed starting** battery; it was never reduced (the relay drain in the server process was random and was lost) |
| `Staleness` | updates | MEASURED | As above |
| `Prediction_Class` | class id | MEANINGLESS | Untrained toy model |

## 4. Legacy tensors: `outputs/tensors/received_tensor_Drone_1_202607*.pt`

The nine July files contain **[1, 196, 512] float32 tensors from the July toy model** (random 512-dim linear projector +
random linear layers). They are **not** ViT activations. Real ViT-B/16 smashed data is **[B, 197, 768]**
(`hasl/models/split_vit.py`). New Phase 0 runs still write toy tensors here (same toy model) until Phase 3.

## 5. Assumed parameters (all MODELED inputs, in `configs/default.yaml`)

| Parameter | Value | Label | Source |
|---|---|---|---|
| `tiers.*.cpu_power_w` | Weak 2.0, Medium 3.5, Strong 5.0 W | assumed parameter (MODELED) | Shruti's evaluator `config.py` |
| `tiers.*.tx_power_w` | Weak 1.2, Medium 1.5, Strong 2.0 W | assumed parameter (MODELED) | Shruti's evaluator `config.py` |
| `tiers.*.battery_mah`, `battery_v` | Weak 1500 mAh @ 7.4 V; Medium 2500 mAh @ 7.7 V; Strong 5000 mAh @ 15.2 V | assumed parameter (MODELED) | Typical small-drone packs (team choice) |
| Battery capacity (computed) | Weak 39,960 J; Medium 69,300 J; Strong 273,600 J | MODELED | `mAh / 1000 × 3600 × V` in `hasl/config.py::battery_capacity_j` |
| `radio.e_elec_j_per_bit` | 50 nJ/bit | assumed parameter (MODELED) | Heinzelman et al., 2000 (first-order radio model) |
| `radio.eps_amp_j_per_bit_m2` | 100 pJ/bit/m² | assumed parameter (MODELED) | Heinzelman et al., 2000 |
| `radio.comm_range_m` | 200 m | assumed parameter (MODELED) | Smallest of {120, 150, 175, 200, 250} m that connects all 15 seeded drones to the BS; ≈1.7× the random-graph connectivity threshold (~120 m); typical small-drone Wi-Fi range. See section 2c |
| `radio.bitrate_bps` | 6 Mbit/s | assumed parameter (MODELED) | Only used by the optional "extended" routing fitness |
| `routing.battery_weight` | 0.4 | design setting | The 0.4 in the report's fitness F = D − 0.4·B |
| `routing.pso.*` | 30 particles, ≤100 iterations, patience 30, w = 0.7298, c1 = c2 = 1.49618, v_max = 0.3, seed 42 | design setting | w, c1, c2 = Clerc & Kennedy (2002) constriction-equivalent values |
| `routing.extended.w_*` | 100, 100, 0.4, 1 | assumed weights | Optional extended fitness only; **not** used for any reported result |
| `swarm.initial_battery_pct` | 65–100 % | assumed parameter (MODELED) | Kept from the July backend |
| `swarm.area_m`, `base_station_pos` | 500 × 500 m, (250, 250) | assumed parameter (MODELED) | Kept from the July backend |
| `swarm.placement` | re-draw until connected, ≤ 10,000 re-draws | design setting (**Phase 5**) | Team decision: every swarm size N = 3…15 uses the same 500 × 500 m area and 200 m range; positions come from a fixed seed and are re-drawn until every drone can reach the Base Station; the number of re-draws will be logged. (Without this, the seeded positions connect only 1/3 drones at N = 3 and 5/6 at N = 6.) |
| `swarm.routing_stress_sizes` | 50, 100 | design setting (optional, Phase 5) | Routing stress test, PSO vs Dijkstra on F and time (exhaustive search no longer feasible) |
| `tiers.*.vit_blocks` | Weak 2, Medium 4, Strong 6 | design setting | Number of real ViT blocks run on the drone (the cut point). **This is the main heterogeneity.** |
| `tiers.*.torch_threads` | Weak 1, Medium 2, Strong 4 | **emulated hardware** | Limits CPU threads to mimic slower drone processors. Secondary to `vit_blocks`. Used from Phase 3 |
| `scheduler.low_battery_pct` | 20 % | design setting | Shruti's rule: below 20 %, run the next lower tier's block count |

Energy equations (`hasl/swarm/energy.py`), all MODELED:

* Compute energy: `E_cpu = cpu_power_w × compute_time_s` (compute time is MEASURED)
* Transmit: `E_tx = E_elec·k + ε_amp·k·d²` (k bits, d metres)
* Receive: `E_rx = E_elec·k`

> **Energy scope note.** Only **computation and communication** energy are modeled. **Flight / propulsion energy is
> NOT modeled**, and it dominates a real drone's battery. Therefore the battery % change per transmission will be very
> small (often < 0.01 %). **Joules are the main energy metric**; battery % is reported for completeness.

> **Not reused:** Shruti's `energy / 15` battery drain, her `time.sleep()` compute, her random network delays and the
> sync/async multipliers (`max × 1.2`, `mean × 0.85`, energy `× 1.15` / `× 0.90`) were not measurements and appear
> nowhere in this project's results. See `legacy/shruti_evaluator/NOT_REAL_RESULTS.md`.
