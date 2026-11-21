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

## 1. `outputs/logs/mission_log.csv` (Phase 3, `experiments/run_mission.py`)

**What runs (for the viva).** The Base Station is its own process with the server half of the real ViT-B/16. Every
drone is a `Node` with its **own TCP and UDP socket** (port = 29500 + drone number). A source drone computes
`ClientViT(cut)` on a real DOTA image, picks a PSO route, and sends the smashed data **only to the next hop**. Each relay
**really receives, counts, stores and then forwards** the message (store-and-forward per message). The Base Station
runs `ServerViT(cut)` and sends an ACK back along the **reverse route**. A test (`tests/test_network.py`) records every
connection and checks that nodes only ever talk to their route neighbours (no shortcut to the Base Station).

**Wire format (no pickle).** JSON header in a control frame (4-byte length + UTF-8 JSON) + raw tensor bytes
(`numpy.tobytes`, little-endian) split into **data packets of 1500 B including a 14-byte header**
(magic, message id, sequence number, total) → 1,486 tensor bytes per packet → **408 packets** for float32 smashed data.
Headers are validated (allowed dtypes, size limits, shape × itemsize = payload size, known nodes).

**Loss and recovery.**
* Loss is **MODELED** per hop: p(d) = p0 + (p_edge − p0)·(d/R)², p0 = 1 %, p_edge = 10 %, R = 200 m. The *receiver*
  decides each packet with a seeded random number (seed, message, hop, round, sequence), so runs are repeatable.
  The packet really travelled over the socket (and its energy is spent); it is then discarded.
* **UDP:** lost packets stay lost. A relay forwards only the packets it holds. The Base Station fills missing bytes with
  zeros and still runs the model, so the damage shows up in `top1_matches_full` and `logits_max_abs_diff_vs_full`.
* **TCP:** loopback TCP never loses data and Windows does not expose per-connection TCP retransmission counters, so TCP
  recovery is **emulated on the real TCP socket**: the receiver sends a NACK listing the packets the modeled channel
  dropped, the sender **really re-sends them**, repeat until none are missing. `retransmissions_MEASURED` therefore
  counts real re-sends on the socket (**emulated TCP recovery of modeled loss**), not kernel TCP retransmissions.
* Control frames (header/BEGIN/END/NACK/OK/READY/DONE) and the ACK are **reliable and not subject to modeled loss**;
  their bytes are counted (`hop_log.csv`) and they cost energy like data.

| Column | Unit | Label | Meaning |
|---|---|---|---|
| `run_id`, `timestamp`, `n_drones`, `transport`, `packet_size_B`, `smashed_dtype` | — | — | Run settings |
| `source`, `tier` | — | — | Source drone and tier |
| `vit_blocks` | blocks | — | Cut point chosen by the battery-aware scheduler (Weak 2 / Medium 4 / Strong 6; one tier lower if battery < 20 %) |
| `route` | — | — | PSO route (Phase 2), computed with the batteries at send time |
| `num_relays_MEASURED` | count | MEASURED | Intermediate drones that actually forwarded |
| `hop_distances_m_MODELED`, `total_distance_m_MODELED` | m | MODELED | From assumed positions |
| `hop_loss_prob_MODELED` | 0–1 | MODELED | p(d) for each hop |
| `image_id` | — | — | DOTA val image (first 1024×1024 val images, one per source) |
| `jpeg_bytes_MEASURED` | B | MEASURED | OpenCV JPEG (q50) of the full 1024×1024 tile |
| `input224_jpeg_bytes_MEASURED` | B | MEASURED | OpenCV JPEG (q50) of the tile resized to the 224×224 ViT input |
| `smashed_bytes_MEASURED` | B | MEASURED | Raw tensor bytes sent: [1, 197, 768] × 4 B = 605,184 (float32) or 302,592 (float16). **Same for every tier**: every ViT block outputs 197 × 768 |
| `header_bytes_MEASURED` | B | MEASURED | Size of the JSON header control frame |
| `n_packets` | count | — | ⌈smashed bytes / 1486⌉ |
| `packets_sent_source_MEASURED` | count | MEASURED | Packets the source wrote on hop 1, **including** re-sends |
| `packets_received_bs_MEASURED` | count | MEASURED | Distinct packets the Base Station holds at the end |
| `packets_dropped_modeled_MEASURED` | count | MEASURED count of MODELED losses | Sum over all receivers of packets discarded by the modeled channel |
| `packets_lost_real_MEASURED` | count | MEASURED | UDP datagrams sent but never seen by the receiver (real loopback loss, e.g. buffer overflow); always 0 for TCP |
| `retransmissions_MEASURED` | count | MEASURED (**emulated TCP recovery of modeled loss**) | Sum over all senders of real re-sends triggered by NACKs; 0 for UDP |
| `packet_delivery_ratio_MEASURED` | 0–1 | MEASURED | `packets_received_bs / n_packets` (end-to-end, distinct packets) |
| `client_compute_s_MEASURED` | s | MEASURED | `perf_counter` around `ClientViT(cut)` on the drone (per-tier threads = emulated hardware; other drones' forwarding and the Base Station run at the same time on the same CPU) |
| `server_compute_s_MEASURED` | s | MEASURED | `perf_counter` around `ServerViT(cut)` at the Base Station |
| `loopback_transfer_s_MEASURED` | s | MEASURED | Base Station "all packets received" − source "first packet sent" (`time.time`, same machine clock) |
| `per_hop_loopback_s_MEASURED` | s | MEASURED | Per hop: receiver done − sender start (includes NACK rounds) |
| `air_delay_s_MODELED` | s | MODELED | Σ hops (bits actually put on that hop, incl. re-sends and control frames) / 6 Mbit/s + d / c |
| `e2e_delay_s_MODELED` | s | MODELED | client compute (measured) + air delay (modeled) + server compute (measured) |
| `e2e_wallclock_s_MEASURED` | s | MEASURED | Source starts computing → Base Station finished inference. Includes **waiting for the shared compute lock** behind other sources, so later sources show larger values |
| `throughput_loopback_bps_MEASURED` | bit/s | MEASURED | 8 × smashed bytes / loopback transfer time |
| `throughput_air_bps_MODELED` | bit/s | MODELED | 8 × smashed bytes / air delay |
| `energy_compute_source_J_MODELED` | J | MODELED | cpu_power_w × client compute time |
| `energy_tx_source_J_MODELED`, `energy_rx_source_J_MODELED` | J | MODELED | First-order radio model on the bytes the source sent / received (data, control, ACK) |
| `energy_relays_J_MODELED` | J | MODELED | Sum of all relays' rx + tx energy for this message |
| `energy_total_J_MODELED` | J | MODELED | Source + relays (Base Station is mains-powered, not counted) |
| `battery_start_pct_source_MODELED`, `battery_end_pct_source_MODELED` | % | MODELED | Source battery before its compute and after its last radio action for this message |
| `relay_battery_start_end_pct_MODELED` | % | MODELED | `relay:start->end` for every relay; a relay serving two sources continues from its previous value (one shared swarm state) |
| `tensor_sha256_ok_MEASURED` | bool | MEASURED | sha256 of the bytes the Base Station rebuilt == the source's sha256 (bit-exact delivery) |
| `missing_packets_at_bs_MEASURED` | count | MEASURED | Packets the Base Station had to zero-fill (UDP) |
| `logits_max_abs_diff_vs_full_MEASURED` | — | MEASURED | max |Base Station logits − full ViT run locally on the same image|. 0 = the split network path changed nothing |
| `top1_matches_full_MEASURED` | bool | MEASURED | Same top-1 class as the full ViT (ImageNet head: a **path check, not DOTA accuracy**; DOTA accuracy comes in Phase 4) |
| `error` | — | — | Empty unless this source failed (then the message is shown, never hidden) |

**`outputs/logs/hop_log.csv`**: one row per node per message (source, every relay, Base Station) with the same
counters per node: packets rx / dropped (modeled) / kept / lost (real) / tx / retransmissions / NACK rounds, data,
control and ACK bytes in each direction, timestamps (first/last/done receive, start/done send), distances to the previous
and next hop, energy (compute / tx / rx, MODELED) and battery start/end % (MODELED).

**`outputs/logs/swarm_state.json`**: the shared battery state after the mission (per drone: tier, position, capacity,
energy used and its compute/tx/rx breakdown, battery %). `mission.resume_state: true` (or `--resume`) continues from it.

**Smashed data vs JPEG (honest size comparison).** In the Phase 3 runs the float32 smashed data (605,184 B) was
5.6–7.5× larger than a q50 JPEG of the whole 1024×1024 tile (80,484–107,604 B) and 74–112× larger than a q50 JPEG of the
224×224 model input (5,414–8,213 B); float16 halves it.
Split learning here buys **compute offload and not sending raw images**, not bandwidth.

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

## 2d. Phase 4: split learning on DOTA v1.5 (`experiments/run_training.py`, `experiments/run_tier_benchmark.py`)

**Task.** Multi-label: which of the 16 DOTA classes appear in an image (target = multi-hot vector built from the
YOLO-OBB label file). Train subset 1,800 images (600 per drone, disjoint shards), val subset 450 images, both seeded
and stratified so that `*_resized.png` images keep their share (~4.5 %). `*_resized.png` = a whole original image
scaled down to fit 1024 px with black padding; they exist in **both** train and val and get the same preprocessing;
val metrics are reported overall and separately for `tiles` and `resized` (the resized group is small, ~21 images).

**What trains.** Each drone's own last client block (block cut−1) + server blocks 10–11 + final norm + a new 16-class
head (shared). Everything else is frozen, but the gradient flows through the frozen server blocks back to the drone.
Loss = BCEWithLogitsLoss, AdamW (lr 3e-4 head/norm, 3e-5 blocks). A test checks that gradients obtained through the
split (drone → bytes → server → gradient bytes → drone) **equal** those of the unsplit model.

**Processes.** Base Station trainer, 3 drone processes (one per tier: Drone_1 Weak cut 2 / 1 thread, Drone_5 Medium
cut 4 / 2 threads, Drone_15 Strong cut 6 / 4 threads), and a relay host for the other 12 drones. The smashed batch
travels the drone's PSO route hop by hop (TCP with emulated recovery of modeled loss, Phase 3 network); the **gradient
of the smashed data travels back along the reverse route** as a normal packetised message.

**Asynchrony.** The server version v increases by 1 per optimizer step. Each gradient reply tells the drone the new v;
the drone's next request carries it. **τ = v at the server when it processes the request − v the drone last saw**
(MEASURED: how many updates other drones made meanwhile). Update weight **α = 1/(1+τ)^γ** multiplies the loss, so it
scales both the server step and the gradient returned to the drone. γ = 0 → no weighting.
**Sync baseline:** the server waits for one batch from every drone (barrier), sums the gradients of the mean of their
losses and makes ONE optimizer step per round (τ = 0 by construction). Runs are compared at an **equal number of
training images** (1,920: async 240 steps of 8, sync 80 rounds × 3 drones × 8).

| File | Row | Key columns (all `_MEASURED` unless marked) |
|---|---|---|
| `outputs/logs/training_log.csv` | one server update (sync: one per drone per round) | `tau`, `alpha_MODELED`, `loss` (unweighted BCE of that batch), `weighted_loss`, `t_client_fwd_s`, `t_server_s` (async: this update; **sync: the whole round's server time**), `t_client_bwd_s`, `t_queue_wait_s` (arrival → processing; sync: waiting at the barrier), `t_smashed_transfer_s` / `t_grad_transfer_s` (loopback, first packet sent → last packet received, all hops), `t_update_total_s` (drone: start of forward → end of backward), `wall_clock_s` (since GO), `smashed_bytes` / `grad_bytes` (raw tensor bytes, 4,841,472 at batch 8), `packets_fwd/back`, `retransmissions_fwd/back` (emulated TCP recovery of modeled loss), `air_delay_fwd/back_s_MODELED` (bits actually sent per hop / 6 Mbit/s + d/c), `energy_drone_J_MODELED`, `energy_relays_J_MODELED`, `battery_pct_drone_MODELED` |
| `outputs/logs/sync_rounds.csv` | one sync round | `round_time_s` (end of previous round → end of this one), `server_s`, `slowest_drone` (last to arrive), `wait_s_<drone>` (its arrival → barrier released) |
| `outputs/logs/eval_results.csv` | run × drone (tier) × subset (all / tiles / resized) | `micro_f1`, `macro_f1`, `mAP`, `ap_<class>`, `classes_excluded` (no positive image in that subset → no AP/F1), `wall_clock_s` (eval time) |
| `outputs/logs/training_timeline.csv` | one server step, clock = MEASURED or MODELED | `images_seen`, `t_s`. **MODELED** rows replay the run with the MEASURED compute times of every update (client fwd, server, client bwd) plus the MODELED air delays: async = drones independent, server FIFO in arrival order; sync = each round ends when the slowest drone's (compute + air) is done |
| `outputs/logs/training_summary.csv` | one run | `time_to_images_s_MEASURED` vs `time_to_images_s_MODELED`, `server_steps`, `startup_s`, `final_loss_mean_last20`, `tau_mean/max`, `updates_per_drone_MEASURED` / `_MODELED` |
| `outputs/logs/tier_benchmark.csv` | tier × thread setting × workload | `median/q1/q3/iqr/min/max_s` of 20 timed repeats after 1 warm-up, one tier at a time, nothing else running. `infer_b1` = drone inference half, batch 1; `train_b8` = drone training step (frozen prefix + its block forward, backward, AdamW step), batch 8. `thread_limited` True = tier's `torch_threads` (**emulated hardware**), False = all 8 threads |

**Follow-up runs and reference rows (added after Phase 4).**
* `run_id` ending `_sync240` = **fair control for the step-count confound**: the sync barrier is kept, but the server
  makes **one optimizer step per drone batch** in a fixed order (Drone_1, Drone_5, Drone_15), i.e. 240 steps for
  1,920 images like async. Its τ is MEASURED like async: within a round the k-th batch follows k updates, and from the
  second round on every drone has missed the other two drones' steps, so τ is mostly 2. α = 1 (γ = 0).
  `python -m experiments.run_training --mode sync --sync-per-drone-steps`
* `eval_results.csv` rows with `mode = reference` (evaluation only, same 450 val images; `python -m experiments.run_training --reference`):
  * `reference_untrained`: pretrained ViT-B/16 + the new seeded 16-class head, **no training**. Nothing tier-specific is
    trained, so the model is identical for every tier: evaluated once and written once per tier.
  * `reference_prevalence`: every image gets the same score vector = class frequencies in the 1,800-image training
    subset (**chance level**; the AP of a constant score equals the class's positive rate). Its F1 is 0 because no
    class reaches frequency 0.5, so nothing crosses the threshold.
* Figure `outputs/figures/phase4_eval_comparison.png`: val mAP per run and tier, with the two references as lines.

**Straggler scenario (item 3; `run_id` ending `_straggler`).** Goal: make ONE drone genuinely slower so that its
staleness τ, and hence the weighting α, differ between tiers.
* Setup (`training.straggler.tier: Weak` in the config): the Weak training drone (Drone_1, route Drone_1 → Drone_8 →
  Base_Station, hops 89.9 m and 188.8 m) **sleeps its own MODELED air delay**, labelled *"emulated air delay (sleep of
  MODELED value), Drone_1 only"*: 13.036 s after its forward pass, before it sends the smashed data, and again 13.036 s
  after the gradient arrives, before its backward pass. Value = no-loss estimate of the radio model: per hop
  ⌈4,841,472 B / 1,486 B⌉ = 3,259 packets × 1,500 B × 8 = 39,108,000 bits / 6 Mbit/s + d / c. (It ignores retransmissions,
  so it is slightly below that drone's `air_delay_*_s_MODELED` column, which counts the bits actually sent.) The sleep happens
  **outside** the timed forward / backward, so the MODELED replay (which adds every drone's air delay itself) does not
  count it twice. Nothing else changes (other drones, routes, threads, data, seeds).
* `async_g0_straggler`, `async_g1_straggler`: **MEASURED** runs (`python -m experiments.run_training --mode async
  --gamma {0,1} --straggler`), logged in the same files as the other runs.
* **Sync under the straggler is NOT run; only its time is MODELED** (`python -m experiments.run_training
  --sync-straggler-replay`, `run_id` = `<sync-240 run>_straggler_replay`). Under the sync barrier the server processes
  the batches in a fixed order whatever their arrival times, so **sync's updates, and therefore its accuracy, do not
  depend on timing**: its accuracy is taken from the sync-240 run. Its time is a replay of the sync-240 run's MEASURED
  per-round timings (client fwd / bwd, server, loopback transfer) with the straggler's MEASURED mean sleep added to its
  transfer in both directions (`training_timeline.csv` clock `MODELED_STRAGGLER_CLOCK`, comparable with the async
  straggler MEASURED clock), plus the usual full `MODELED` clock (air delay for every drone). Calibration: the same replay
  with zero sleep is compared with sync-240's MEASURED time (printed by the command and reported with the results).
* `outputs/logs/straggler_summary.csv` (one row per run × tier): `is_straggler`, `updates_MEASURED` (sync replay: blank)
  / `updates_MODELED`, `tau_mean/median/max_MEASURED`, `alpha_mean/min_MODELED` (α computed from the MEASURED τ),
  `emulated_air_sleep_s_per_update_MEASURED` (fwd + back actually slept), `time_to_images_s_MEASURED` (sync: blank),
  `time_to_images_s_MODELED`, `time_to_images_s_MODELED_STRAGGLER_CLOCK` (sync replay only), `micro_f1 / macro_f1 /
  mAP_MEASURED` (val, subset all), `accuracy_from_run` (where the accuracy comes from), `note`.
* Figures: `phase4_straggler_staleness.png` (τ per tier), `phase4_straggler_images_vs_time.png` (left: async
  MEASURED, sync MODELED replay dashed; right: full MODELED), `phase4_straggler_eval.png` (val mAP per tier).

Checkpoints (server trainable parts, each drone's block): `checkpoints/phase4/<run_id>_*.pt` (gitignored).
Raw per-process dumps (node records, per-batch rows, merged battery state): `outputs/runs/<run_id>/` (gitignored).

**Caveats.** One seed and ~1 epoch per run: absolute scores are modest and small differences between runs may be noise.
All processes share one 8-core CPU, so concurrency is real but not three independent drone CPUs. With the per-tier thread
limits the three tiers' drone compute is about equal (fewer blocks but fewer threads); the block count is the real
heterogeneity (it moves work to the Base Station). The air delay is **not** slept during training; it only enters the
MODELED timeline. The one exception is the straggler scenario above, where only the straggler drone sleeps it (labelled).

## 2e. Phase 5: scaling, baselines, routing stress (`experiments/run_phase5.py`, `experiments/phase5_analysis.py`)

**Missions.** Every mission is a real Phase 3 mission (`experiments.run_mission.execute_mission`): Base Station
process with the real ViT, one Node with its own TCP + UDP sockets per drone, real store-and-forward relaying,
MODELED loss / air delay / energy. **Every drone is a source and sends ONE image** (the first N 1024×1024 val images);
batteries start fresh in every mission. **Placement** (`swarm.placement`): same 500 × 500 m area and 200 m range for
every N; positions and start batteries are drawn from one random stream seeded with the mission seed and **re-drawn
until every drone can reach the Base Station**; `n_redraws` is logged (0 = first draw connected; that first draw is
identical to `build_swarm(N, seed)`). Caveat: for small N, keeping only connected layouts favours drones near the BS.
**Seeds** 42–46 (the pilot gate chose 5 seeds: predicted 37 min ≤ 100 min). The seed sets placement, start batteries
and the loss channel (`channel.seed`, passed to the Base Station process too); the PSO seed stays 42.

**Change to the measured delay (Phase 5 decision, also applies to new Phase 3 rows).** `e2e_wallclock_s_MEASURED` now
starts when the drone's **own** compute starts. The time a drone waits for the shared laptop CPU while other drones
run their ViT (an artefact: real drones have their own CPUs) is logged separately as `cpu_wait_s_MEASURED`. Queueing
at the single Base Station stays in the measured delay (that wait is real). Old `mission_log.csv` rows (Phase 3,
5 sources) were measured from before that wait. `server_compute_s_MEASURED` now also includes decoding the payload
(tensor bytes → tensor; JPEG decode for the JPEG baseline).

**Clock resolution.** Network timestamps use `time.time()`, which steps in about **1 ms** on this Windows laptop
(52 distinct values in a tight loop of 200,000 calls). Loopback transfers between neighbouring nodes take only
~5–10 ms, so a single `loopback_transfer_s_MEASURED` is good to about ±1 ms, and one transfer read 0 s (its row
throughput is left blank). The mission-level `throughput_measured_KBps` is therefore computed as **total bytes ÷
total loopback time** over all delivered messages of the mission, which is robust to these steps. End-to-end delays
(hundreds of ms to seconds) are not affected in any meaningful way.

| File | Row | Columns |
|---|---|---|
| `outputs/logs/phase5_missions.csv` | one source message | `experiment` (pilot / scaling / baseline), `variant`, `seed`, `n_redraws` + all `mission_log.csv` columns (section 1) + `payload_kind` (smashed / image_raw / image_jpeg), `route_mode` (pso / direct), `payload_bytes_MEASURED` (bytes of what was sent, any kind), `cpu_wait_s_MEASURED` |
| `outputs/logs/phase5_hops.csv` | one node per message | meta + `hop_log.csv` columns |
| `outputs/logs/phase5_nodes.csv` | one drone per mission | `role` (source only / source+relay; every drone is a source), `times_relayed_MEASURED`, `bytes_tx/rx_MEASURED` (data + ACK + control, incl. relaying), `energy_compute/tx/rx/total_J_MODELED`, `battery_start/end/drop_pct_MODELED`, `dist_to_bs_m_MODELED` |
| `outputs/logs/phase5_scaling_summary.csv` | (N, transport) | for each metric `<metric>_mean`, `<metric>_std`: first averaged over the messages / drones of one mission, then mean and sample std (ddof = 1) over the seeds. Metrics: `payload_KB`, `n_packets`, `packets_sent` (source's first transmission per message), `packets_received` (kept at the BS), `pdr`, `retransmissions`, `relays_per_route` (+ `relays_min/max`), `delay_measured_s`, `delay_modeled_s`, `cpu_wait_s`, `throughput_measured_KBps` (payload / loopback transfer time), `throughput_modeled_KBps` (payload / modeled air delay), `incomplete_tensors` (sha256 mismatch per mission), `top1_agreement`, `energy_per_drone_J`, `energy_source_only_J`, `energy_relay_J`, `battery_drop_pct` (+ source-only / relay), `min_battery_end_pct` (set mostly by the lowest START battery, because one image costs only ~0.03 % pts), `max_energy_drone_J` / `max_battery_drop_pct` (the most-loaded drone of the mission = relay hotspot), `data_tx_per_drone_KB`; `n_redraws` per seed |
| `outputs/logs/phase5_baselines_summary.csv` | variant at N = 15, TCP | same metrics. Variants: `pso_float32` (HEAR-ViT; = the N = 15 TCP scaling missions), `direct`, `float16`, `int8`, `raw224`, `jpeg224` |
| `outputs/logs/routing_stress.csv` / `routing_stress_summary.csv` | one source route / one N | PSO vs Dijkstra on the same graph and batteries: `fitness_*_MODELED` (F = D − 0.4·B), `*_time_s_MEASURED`, relays, distance, `pso_vs_dijkstra` (better / equal / worse); N = 50, 100, 10 farthest sources × 5 seeds |

**Baselines (N = 15, TCP, same seeds and placements as HEAR-ViT):**
* `direct`: each drone sends its smashed float32 data **straight to the Base Station in one hop, comm range
  ignored**. The loss model caps d/R at 1, so links beyond 200 m get 10 % loss; **this FAVOURS the direct baseline
  (a real link beyond 200 m would fail), so any multi-hop advantage shown is conservative.** Energy uses the full
  first-order model with d² (up to the 354 m corner distance).
* `float16` / `int8`: same route and model; smashed data sent as float16 (302,592 B) or as symmetric per-tensor int8
  (`q = round(x / s)`, `s = max|x| / 127`, scale in the header; 151,296 B); the Base Station de-quantises.
* `raw224` / `jpeg224`: the drone runs **no ViT**; it sends the 224×224 RGB model input (150,528 B) or its OpenCV
  JPEG (quality 50; encode time MEASURED as drone compute); the Base Station decodes and runs the **full** ViT.
* `top1_agreement` compares the Base Station's output with the full ViT on the uncompressed input (pretrained
  ImageNet head): a fidelity check of what was transmitted, not an accuracy.

**Report figures (300 dpi):** `fig_4_2_7_pdr_tcp_vs_udp`, `fig_4_2_8_battery_start_end` (N = 15, TCP, seed 42),
`fig_4_2_9_delay_vs_nodes`, `fig_4_2_10_throughput_vs_nodes`, `fig_4_2_11_energy_vs_nodes`, `fig_5_1_summary`,
`fig_baselines`, `fig_routing_stress` (error bars = ±1 sample std over seeds). `outputs/RESULTS_FOR_REPORT.md` maps
every report placeholder to a value and its CSV / column.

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

## 3a. Legacy file: `outputs/logs/mission_log_phase0.csv` (Phase 0 backend, now `legacy/backend_phase0.py`)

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

### Console metrics printed by the Phase 0 mission (`legacy/run_mission_phase0.py`)

| Printed value | Unit | Label | How |
|---|---|---|---|
| Stitching time | s | MEASURED | `perf_counter` around `stitch_images` (4 DOTA tiles) |
| Original size / compressed size | KB | MEASURED | `os.path.getsize` of stitched map / compressed JPEG |
| Compression ratio | × | MEASURED | original bytes ÷ compressed bytes. **Note:** the stitched map is itself saved as a JPEG by OpenCV, so this is JPEG(default quality) → JPEG(q = 50), not raw → JPEG. Phase 1 reports raw-pixel → JPEG with DCT/quantisation/Huffman internals |
| Compression time | s | MEASURED | `perf_counter` around `compress_image` (includes file read/write) |
| send→ACK time | s | MEASURED | Drone-side `perf_counter` from `sendall` start to ACK fully received (loopback) |

## 4. Legacy tensors: `outputs/tensors/received_tensor_Drone_1_202607*.pt`

The nine July files contain **[1, 196, 512] float32 tensors from the July toy model** (random 512-dim linear projector +
random linear layers). They are **not** ViT activations. Real ViT-B/16 smashed data is **[B, 197, 768]**
(`hasl/models/split_vit.py`). The Phase 3 network does not save tensors; it checks them with sha256 instead.

## 5. Assumed parameters (all MODELED inputs, in `configs/default.yaml`)

| Parameter | Value | Label | Source |
|---|---|---|---|
| `tiers.*.cpu_power_w` | Weak 2.0, Medium 3.5, Strong 5.0 W | assumed parameter (MODELED) | Shruti's evaluator `config.py` |
| `tiers.*.tx_power_w` | Weak 1.2, Medium 1.5, Strong 2.0 W | assumed parameter, **UNUSED** | Shruti's evaluator `config.py`. Kept for reference only; radio energy uses ONLY the first-order radio model (team decision, Phase 3) |
| `tiers.*.battery_mah`, `battery_v` | Weak 1500 mAh @ 7.4 V; Medium 2500 mAh @ 7.7 V; Strong 5000 mAh @ 15.2 V | assumed parameter (MODELED) | Typical small-drone packs (team choice) |
| Battery capacity (computed) | Weak 39,960 J; Medium 69,300 J; Strong 273,600 J | MODELED | `mAh / 1000 × 3600 × V` in `hasl/config.py::battery_capacity_j` |
| `radio.e_elec_j_per_bit` | 50 nJ/bit | assumed parameter (MODELED) | Heinzelman et al., 2000 (first-order radio model) |
| `radio.eps_amp_j_per_bit_m2` | 100 pJ/bit/m² | assumed parameter (MODELED) | Heinzelman et al., 2000 |
| `radio.comm_range_m` | 200 m | assumed parameter (MODELED) | Smallest of {120, 150, 175, 200, 250} m that connects all 15 seeded drones to the BS; ≈1.7× the random-graph connectivity threshold (~120 m); typical small-drone Wi-Fi range. See section 2c |
| `radio.bitrate_bps` | 6 Mbit/s | assumed parameter (MODELED) | Air delay in Phase 3 (`air_delay_s_MODELED`) and the optional "extended" routing fitness |
| `channel.loss_p0`, `loss_p_edge` | 1 %, 10 % | assumed parameter (MODELED) | Per-hop packet loss p(d) = p0 + (p_edge − p0)·(d/R)², seed `channel.seed` = 42 |
| `network.packet_size_bytes` | 1500 B (incl. 14 B header → 1486 data bytes) | design setting | Standard Ethernet MTU (team / guide choice) |
| `network.smashed_dtype` | float32 | design setting | float16 and int8 (per-tensor scale) compared as Phase 5 baselines |
| `routing.battery_weight` | 0.4 | design setting | The 0.4 in the report's fitness F = D − 0.4·B |
| `routing.pso.*` | 30 particles, ≤100 iterations, patience 30, w = 0.7298, c1 = c2 = 1.49618, v_max = 0.3, seed 42 | design setting | w, c1, c2 = Clerc & Kennedy (2002) constriction-equivalent values |
| `routing.extended.w_*` | 100, 100, 0.4, 1 | assumed weights | Optional extended fitness only; **not** used for any reported result |
| `swarm.initial_battery_pct` | 65–100 % | assumed parameter (MODELED) | Kept from the July backend |
| `swarm.area_m`, `base_station_pos` | 500 × 500 m, (250, 250) | assumed parameter (MODELED) | Kept from the July backend |
| `swarm.placement` | re-draw until connected, ≤ 10,000 re-draws | design setting (**Phase 5**) | Team decision: every swarm size N = 3…15 uses the same 500 × 500 m area and 200 m range; positions come from a fixed seed and are re-drawn until every drone can reach the Base Station; the number of re-draws will be logged. (Without this, the seeded positions connect only 1/3 drones at N = 3 and 5/6 at N = 6.) |
| `swarm.routing_stress_sizes` | 50, 100 | design setting (optional, Phase 5) | Routing stress test, PSO vs Dijkstra on F and time (exhaustive search no longer feasible) |
| `tiers.*.vit_blocks` | Weak 2, Medium 4, Strong 6 | design setting | Number of real ViT blocks run on the drone (the cut point). **This is the main heterogeneity.** |
| `tiers.*.torch_threads` | Weak 1, Medium 2, Strong 4 | **emulated hardware** | `torch.set_num_threads` during the drone's ViT compute, to mimic slower processors. Secondary to `vit_blocks`. Used in Phase 3 |
| `scheduler.low_battery_pct` | 20 % | design setting | Shruti's rule: below 20 %, run the next lower tier's block count |
| `training.*` | 1,800 / 450 images, batch 8, 1,920 images per run, lr 3e-4 / 3e-5, wd 0.01, seed 42, BS 4 threads | design setting | Phase 4 budget agreed for this CPU (< 2 h total) |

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
