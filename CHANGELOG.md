# Changelog

All notable changes to ALICE-SDF are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

For releases prior to v1.5.0 (v0.1.0 – v1.3.0), see [CHANGELOG-history.md](CHANGELOG-history.md).

## [Unreleased]

### Added
- `SdfNode::JoinAround` に丸い底 (`operations::RoundBottom`、`JoinAroundData::round`) を足す 幅が閉じた所で 2 面がまだ交わる時、角の代わりに半径 `radius` の円を置く 半径は利用者が書いた半角 `half_angle` の隙間での値で、別の角度の隙間では変わる (式は `operations::join_around` の doc) 幅の広い所では円は働かず、値は bit まで変わらない 無ければ今までと同じ bits 3 次の核だけで使える 範囲外の数と他の核は名前つきで拒否 (`JoinAroundError::Round`) 試験 `tests/test_round_bottom_oracle.rs`
- `BentSectionStack` に、皮膚から離れた所で最近点の切り替わりをなめらかにする形 (`SoftFar`、`BentSectionStack::soften_far`、`BentSectionStackData::soft`) を足す 皮膚の近くの値は bit まで変わらない 半径 `radius` は利用者が書き、節は合うかどうかだけを調べる 合わない半径は拒否し、合う数を返す (`Curving` は曲がりが許す上限で、受け取りの約束ではない) 幅・半径・網の間隔に対して始まりが近すぎる形 (`SoftStart`) と、断面の続きが縁の手前でまだ変わるか短すぎる形 (`Reach`、足りる長さを返す) も拒否 半径の無い保存は欄の名前で拒否する 調べは場所の網からの探索で、証明ではない 拒否には数秒かかることがある 皮膚の最も小さい曲がりの半径は `BentSectionStack::tightest_radius` が返す 試験 `tests/test_bent_section_stack_oracle.rs`
- `WgslShader::try_transpile_union_skip_count`: `transpile_union_skip_count` の拒否を返す形 shader の文が無い node を持つ木で panic しない 試験 `tests/test_node_backend_matrix.rs`
- `SdfNode::ProfiledBar` (`SdfNode::profiled_bar`、`primitives::ProfiledBarLaw`): 半径が 4 つの値を通るか 2 つの値の間をまっすぐ変わる棒 反り (bow) と平たさ (flattening)、両端の緩め (ease) を持つ 値は傾きの上界で割ってあり、残る傾きは `eval_lipschitz` が返す 半径が 0 を下回る棒と、急に止まる端にまっすぐな半径を置く組は名前つきで拒否 試験 `tests/test_profiled_bar_oracle.rs`
- `SdfNode::BentSectionStack` (`SdfNode::bent_section_stack`、`primitives::BentSectionStackData`): 直線 → 1 つの曲がり → 直線と進む中心線に沿った平らな断面 `|x/w|^P + |(z − c)/H|^P = 1` の積み重ね 両端は平面で閉じ、角は 3 次の核で丸める 断面が平面を越えて続く長さ `reach` は下端と上端で別々に持つ (`[下, 上]`) 丸めの幅より短い長さは、縁の先に残る値の段が最後の 1 桁以内に収まる時 (幅の約 0.99292 倍から) だけ受け取り、箱の見積もりはその段を両側に足す 値は表面までの距離で傾きは 1 作れない形は理由の名前つきで拒否し、保存した木も読み込み時に同じ検査をかける (JSON では知らない項目名も拒否) 高さに対して幅が 2^24 倍を超える形 (`Resolution`) と、高さに沿って面が動く速さが数値で分けられない形 (`Steep`) も拒否: 探索が終わらず、距離も正しくならない 1 つの場所で調べる断片は 2^24 個までで、届いた所の値は距離ではなく下界 (大きさは本当の値を超えず、符号は誤らず、符号が分からない所は 0) `eval_counted` が個数と、上限で止まったかを返す 試験 `tests/test_bent_section_stack_oracle.rs`
- `SdfNode::JoinAround` (`SdfNode::join_around`、`operations::JoinAround`): 幅が場所のフェードで細くなる滑らかな和 (4 次か 3 次の核) 継ぎ目の脇の膨らみと、幅の下限 (`LeastWidth`) と、フェードの後に幅へ足す長さ (`JoinAroundData::extra`、0 で足さない、下限はその和に掛かる) を選べる 試験 `tests/test_join_around_oracle.rs`
- `SdfNode::BranchJoin` (`SdfNode::branch_join`、`operations::BranchJoinLaw`): 幹と 2 本の枝を 1 つの演算でつなぐ 枝の間の割れ目の幅は、両方の枝が幹にどれだけ入ったかで広がる 左右を入れ替えても同じ bits 幅はどれもフェードの後に長さを足せる (`BranchSide::extra` / `BranchCleft::extra`、0 で足さない) 足すとフェードが閉じた所でも浅い角度で交わる 2 面の間に角が残らない 試験 `tests/test_branch_join_oracle.rs`
- `SdfNode::AddByPlace` (`SdfNode::add_by_place`、`operations::AddByPlace`): 子の値に `量 × フェードの積` を足す 2 つ目の量との間をもう 1 つのフェードで選べる フェード (`operations::Fade`) は場所・値のほか、曲がる線からの深さと線に沿った高さ (`FadeOf::LineDepth` / `LineHeight`) を読む 線の曲がりの中心で高さの傾きが抑えられない積は拒否 試験 `tests/test_add_by_place_oracle.rs`、`tests/test_value_along_line_oracle.rs`
- `SdfNode::TwistStop` (`SdfNode::twist_stop`、`modifiers::TwistStopLaw`): Y 軸まわりのねじりが、ある長さで決めた角度に届き、その先は同じ角度のまま 始まりと終わりを緩められる 試験 `tests/test_twist_stop_oracle.rs`
- `SdfNode::RotationByHeight` (`SdfNode::rotation_by_height`、`modifiers::RotationByHeightLaw`): 縦の軸まわりの回転か水平の軸まわりのうなずきが、2 つの高さの間で入る 形が折り返す組は、作る時も読み込む時も拒否 試験 `tests/test_rotation_by_height_oracle.rs`
- 上の 7 つの node に共通: enum の最後に足したので、保存した木の番号はそのまま CPU の評価・勾配・区間・Lipschitz・tight AABB (試験 `tests/test_box_of_joined_parts_oracle.rs`) に対応 bytecode への compile は node の名前つきで拒否 (`UnsupportedPrimitive`)、shader への変換は `shader_unsupported_nodes` が名前を返す
- `SmoothKernel::QuadraticSoftFifth`: `SdfNode::SmoothBlend` の 5 つ目の核 幅 `k/1.1` の `SmoothUnion` の端で一度に変わる曲がり方を、幅の 5 分の 1 をかけて変わるようにする 食い込みは a = b で `k(1 + 1/300)/4.4`、`|a − b| = k` で 2 階微分まで 0 につながる 核は最後に足したので、既存の核の番号・値・保存形式は変わらない 試験 `tests/test_smooth_blend_oracle.rs`
- `SmoothKernel::Cubic`: `SdfNode::SmoothBlend` の 4 つ目の核 食い込みは `k·h³/6` (`h = max(1 − |a − b|/k, 0)`)、a = b で `k/6`、`|a − b| = k` で 2 階微分まで 0 につながる 既存の 3 つの核の番号・値・保存形式は変わらない 核は最後に足したので、保存した木の核の番号はそのまま読める 試験 `tests/test_smooth_blend_oracle.rs`
- `RustSource` (`compiled::rust`) が `Polygon2D` を書く: 頂点 (`aux_data`) を関数内の `const` 配列にし、辺の loop を `shapes_2d::sdf_polygon_2d_flat` と同じ演算・同じ順で書く (最小・最大は det-math の `min` / `max`、3 点未満は 1e10) 生成した Rust は `eval_compiled` と bit まで一致する 試験 `tests/test_rust_transpiler_oracle.rs` に多角形 11 例 (三角形 / 凸 / 凹 / subtract の穴 / 時計回りと反時計回り / 2 点 / 重なる頂点 / 一直線の点 / 変換と blend) と、頂点・辺の上と 1 ulp 隣・押し出しの端の点を足し、tree の `eval` と `eval_compiled` が多角形で bit 一致することも確かめる
- `Sdf2dNode::FilledOutline`: 直線の閉じた contour の塗り (winding が 0 でない所が内側、最も近い辺までの距離で内側は負) 3 点未満の contour は飛ばし、辺が 1 本も無ければ 1e10 辺の順と演算を固定しているので、同じ書き方の CPU の参照と bit まで一致する WGSL は点を node data に置き、contour ごとに 1 つの loop で辺を同じ順に回る 試験 `tests/sdf2d_filled_outline_oracle.rs` (正方形の閉形式、穴、向き、winding 2、短い contour、辺 0 本、重なる点、1 点に潰れた contour、変異 5 件が赤) と `tests/sdf2d_wgsl_oracle.rs` の 3 case
- `WgslShader::transpile_2d`: 2D の木 (`Sdf2dNode`) を WGSL の `sdf_eval` にする (点の `p.xy` を読む) 木だけで決まる値 (回転の sin / cos、多角形の辺の距離、Bezier の標本点、線分の向き) は CPU の `eval_2d` と同じ呼び出しで CPU 上で計算し、点ごとの式は `eval_2d` と同じ順で WGSL に書く 定数は `bitcast<f32>(0x…u)` で bit のまま書く font の格子 (`FontGlyph`) は node data (binding 4) に 1 字 4096 値で置くので `GpuEvaluator::from_shader` がそのまま渡す 試験 `tests/sdf2d_wgsl_oracle.rs`: 全 variant と CPU 側で分ける分岐 (長さ 0 の線分 / 一方の円が他方を含む capsule / 軸 0 の楕円 / 空の glyph 枠 / k 0 の blend) が naga を通り SPIR-V になる、格子は glyph ごとに 1 回だけ置かれ 2 つ目は自分の offset から読む、GPU があれば全 case の距離が `eval_2d` と `max(|d|, 1)` に対して相対 1e-5 以内 (CI の lavapipe job で走る、実測の最大は lavapipe 3.7e-6 と NVIDIA の GPU (Vulkan) 6.6e-7、blend 項を 2 倍にした変異は 7.5e-2 で赤) WGSL で値の決まらない `atan2(0, 0)` は原点で CPU の値を書く example `sdf2d_wgsl`
- `SdfNode::children` (直下の子を field の順に返す) と `SdfNode::nesting_depth` (葉から根までの最長の node 数、明示の stack で数えるので native stack は深さに依らない、共有された部分木は深く届いた時だけ辿り直す) 子の field の一覧は iterative drop と同じ 1 つの macro (`for_each_child!`) にまとめ、3 つが食い違わない 試験 `tests/sdf_node_children.rs`: 全 variant の `Arc<Self>` field を enum の source から読み、辿り方と一致することを確かめる (子を持つ variant を足して辿り方に足さないと落ちる)、10 万段の深さを 8 MiB の thread で数える、2^64 通りの経路を持つ共有の木を 65 段と数える example `nesting_depth`
- `sheet_field::gpu::check_admission` (admission by a speed-table row) と `speed_lower_bound`: 速度の測定で最初の probe が dispatch の待ち時間内に終わらない device は、測定の失敗にせず下限の行 (`AdapterSpeed::lower_bound`、表では速度を `>=x` と書く) を書き、受け入れはその行を `DeviceTooSlow` (`lower_bound` 付き) で拒否する 下限は 1 本の ray が 1 slice に使う tick の上限 `MARCH_WORK_BUDGET` と待ち時間の半分から出し (固定費を待ち時間の半分まで見込む)、full budget は待ち時間の半分以上になって受け入れの上限 (3 分の 1) を超える
- CI: sheet field の GPU suite は GPU の受領で持つ `scripts/gpu-receipt-suites.txt` に suite (最小の通過数つき) と path を並べ、取り込みがその path を変える時は取り込む tree の受領が要る 受領は GPU 機で `scripts/gpu_receipt_run.py` が書く (`receipts/<repo>-<tree>-<run id>/` に `run.log` と `result.json`、adapter はその機で例 `sheet_field_adapter_speed` が測った行) software adapter (lavapipe / llvmpipe、SwiftShader、Windows の basic render driver) では書かない 受領はどの GPU notebook 機の hardware adapter でも書ける (受領に測った adapter が残る) adapter を測る最初の段で GPU device を作れない機では、機の種類 (nvidia-smi の GPU 名) と probe の error を添えて「no hardware adapter on this machine」で止まる (suite は 1 本も走らない) 手で持つ path は sheet field とその試験・例、`Cargo.toml` と `Cargo.lock`、規則とその runner 自身 それらの file が辿る crate の file (crate の path・re-export・include する shader を推移的に、CPU の評価器は suite の parity の基準でもある) は規則の reach の欄に並べ、`scripts/gpu_receipt_reach.py --write-reach` が生成する 検査 (`scripts/gpu_receipt_reach.py`、CI と preflight) は欄が辿った結果と両方向で一致しない時 (辿るのに欄に無い file / 欄にあるが辿らない file) と、辿る file が 0 件の時に fail する 今は 65 file preflight は受領の suite を 1 本ずつの行で走らせ、CI の行と同じ引数の行に受領だけの suite を混ぜない
- `validity::prove_gaps_in_layers` / `GapReport::verdict_in_layers` / `narrow_air_is_open` / `narrow_air_beside_is_open`: 層ごとに造形する部品の隙間の判定 自分の層の中で開いている狭い空気は別々の壁の間の首で、穴ではないとして読む `examples/gap_widths.rs` が平の判定と並べて使う
- `GapRegion::resolution` / `GapFailure::ProvenGap::resolution`: 幅を読んだ箱の最大の辺 幅はこの分解能の中での上からの読み (向き合う凸の壁で半径 `R`、中心が中央の面から `c` の時、超過は最大 `h²·c/R²` と許容差) 構造体の literal と `ProvenGap { width, at }` の pattern は欄を足す必要がある
- `sheet_field::gpu::MARCH_WORK_BUDGET_CAP` (2^24): march kernel の loop の上限と有界 loop の検査が前提にする仕事の数の最大 既定の `MARCH_WORK_BUDGET` (2^21) は変えない 試験だけが使う `set_work_budget_up_to_cap` で上限まで上げられる (装置の速さの規則は同じ形で掛かる) 試験 `tests/test_sheet_field_graze_budget.rs`: 100 枚の面を浅い角度で通る 32 本の ray は既定の仕事の数では未決になる 上限では全部が CPU の march と同じ判定になり、GPU の仕事の数が記録した表と一致する (どの装置でも同じ数) 既定の数で CPU と同じ判定になることは未対応の不具合として ignore で固定した
- `sheet_field`: 薄い面の集まりを面ごとの距離場 (sheet) の重ね合わせで持つ場 CPU の評価と march、GPU (WGSL) の評価と march (CPU との parity の oracle つき)、sheet の箱の BVH、面の境界の内側だけでの当たり、f64 の最近点の問い合わせ、折れ目の cell の副 file (ASKC) を持つ GPU の march は各 loop に上限があり、呼び出しごとの仕事の数 (`MARCH_WORK_BUDGET` まで) を超えた ray は未決として拒否する 保存形式 ASHF (版 4 / 5 / 6 = 通常 / 粗い属性格子 / 帯) と ASKC (版 4) は version の直後に意味論の識別子を持ち、読み手は別の識別子で書かれた file と識別子の無い旧版を拒否する 大きな場は ASHF から chunk ごとに読み、host の記憶量の予算で batch に分けて march する
- `interval_gradient::eval_interval_gradient` (`GradientInterval`): 箱の上の距離場の勾配を成分ごとの区間で囲む (箱の中で微分できる点の勾配と、2 つの子が接する所では両方の子の勾配を含む) 囲む節点は球・平面・箱・角丸の箱・円柱・平行移動・回転・一様拡大・和積差となめらかな和積差 それ以外は `known == false` で各成分 [-1, 1] (向きについて何も言わない) 和積差は子の値の区間が重ならなければ端の子の勾配、重なれば両方の hull `eval_interval_gradient_in_band` は場の値が帯に入る点だけを囲む (空気側の証明は `d ≥ 0` を渡し、材料の内側で向きが反転する所を数えない) 帯の規則は MODEL に節点ごと 試験 `tests/test_interval_gradient.rs` (`eval` の中心差分と球・平面・箱・円柱の閉形式に対して、15 の形の乱数の箱で 1 万点以上、帯つきは乱数の帯で 2 万点以上)、例 `examples/interval_gradient.rs`
- `coplanar::coplanar_faces` (`CoplanarReport`): CSG の演算 (union の継ぎ目、面でちょうど止まる切り取り、intersection の接面) で重なる同一平面の面の候補を挙げ、各候補を最終の場で分類する 厚み 0 の板 (`pairs`、`SheetRegion` は材料側か空気側かと範囲と標本数) か本物の面 (`surfaces`) か 標本の間隔は max(2δ, √(面積 / 65536))、δ = 外接の大きさの 1e-3 (内接の 1/4 と 1000 ulp を下限) で、|d| ≤ δ かつ両側に δ/4 以上同じ向きに動く点を板と読む 辿る節点は primitive の面 (Box / Cylinder / HexPrism の 6 面と上下 / Cone の底面) と並進・回転・`PolarRepeat`・`RepeatFinite` (64 個まで) 辿らない節点は `ops_not_analysed` / `leaves_not_analysed` / `not_analysed_kinds` に数え、`is_fully_analysed` が false になる (0 件の主張はその範囲に限る) 試験 `tests/test_coplanar_faces.rs`、例 `examples/coplanar_faces.rs`
- `gpu_loop_bound::MAX_SHADER_SOURCE_BYTES` (16 MiB): `parse_source` は これを超える shader text を解析する前に拒否する (利用者が渡す `GpuEvaluator::from_wgsl` / `from_glsl_compute` の text も同じ) この crate が生成する最長の module は shader loop census が表示し、上限より短いことを確かめる
- `GpuColorProgram::checked_len`: GPU の評価器に `program_len` として渡す語数 `npr::compiled_color::MAX_NPR_PROGRAM_WORDS` (4096) を超える program は `ProgramTooLong` で拒否する (upload の前) この crate の NPR corpus の program はずっと短い (`tests/test_npr_bytecode_gpu_parity.rs` が最長を出力する)
- GPU で評価する木の契約: 多角形 (`Polygon2D`) の頂点は `compiled::MAX_GPU_POLYGON_VERTICES` (4096) まで 4096 は宣言した上限で、実測の最大は 46 (この crate の corpus・試験・example)、多角形を持つ保存済みの木はこの repository に無い GPU の evaluator の構築 (`GpuEvaluator::new` / `new_checked` / `new_async` / `new_dynamic`、GPU marching cubes、volume bake) は超える木を device を使う前に `GpuError::InvalidFormat` で拒否する 理由は型で `compiled::check_gpu_tree` / `GpuTreeRefusal` (階段の契約も同じ検査が見る) CPU の評価は頂点数を問わない
- `InstancedSdf` の instance は `compiled::MAX_INSTANCES` (4096) まで (この crate の試験と example は最大 6、他の repository は使っていない) `try_add_instance` / `try_add_at` は超える追加を `TooManyInstances` で拒否する `InstancedSdf::instance_upload` は instance の WGSL が読む配列 (instance あたり 9 個の `f32`) と数を返す、GPU への入力にする所で、非推奨の `add_instance` / `add_at` で上限を超えた instance はここで `TooManyInstances` として拒否する (shader の上限で黙って切られる前に) instance の WGSL は instance の loop をこの literal で上限し、`instance_count` の uniform で抜ける (dispatch する側に依らず shader が自分の仕事を限る)
- GPU の仕事の上限: GPU に出した dispatch は止められないので、crate が作る shader module はすべて compile の前に naga の IR で loop を調べる (`gpu_loop_bound`、`GpuContext::shader_module`) 各 loop は、ちょうど 1 回 `v = v + c` (c は正の literal、`continuing` か `continue` より前の本体の最上段) で進む counter を持ち、最上段の `if` か `break if` で literal・定数・上限を宣言した host の値 (uniform の member・override・配列長、`HostMaxima`) と比べて抜けること 入れ子の loop は積を最悪値として報告し、1 回の呼び出しの積は `gpu_loop_bound::MAX_TRIP_PRODUCT` (2^16) まで (実測: crate が作る module の最悪は 4097 = 階段の上限、次が 2091、2^16 はその 16 倍) 満たさない module、積が上限を超える module は compile しない (`GpuError::ShaderCompilation`、文面は `gpu_context::refusal::UNBOUNDED_SHADER_LOOP` で始まる) Metal の kernel も MSL を作る前に同じ検査を通す 試験: 単体 (空になるまで回す stack・データでの while・loop 内での counter の再設定・`continue` で飛ぶ増分・上限のない host の値をそれぞれ拒否、入れ子の積) と `tests/test_wgsl_loop_bounds.rs` (生成箇所の全 module、0 件で fail)
- GPU の待ちが期限を過ぎた後は、その仕事が GPU で終わるまで、そのプロセスで新しい device を作らない (`GpuError::DeviceCreation`、文面は `refusal::DEVICE_ABANDONED` で始まる) 仕事が終われば再び作れる driver が device を失った後は、そのプロセスでは作らない 止まらない仕事の後ろに別の device の仕事を積まないため 試験は作成関数が 0 回呼ばれることを確かめる
- 挙動の変更: これまでは待ちが期限を過ぎた直後でも新しい評価器を作れた 今は放棄した仕事が終わるまで拒否される (`tests/test_gpu_wait_limit.rs` が拒否と、終わった後の作成の両方を確かめる)
- `GpuContext::adapter_info`: device の adapter (名前と種類)
- この crate 自身の試験だけの GPU の受け付け (`gpu-slot-guard` feature、自分自身への dev-dependency で有効になり、利用する application には入らない): 実 GPU の adapter は `ALICE_GPU_SLOT` が空でない時だけ、`ALICE_SDF_TEST_FALLBACK_ADAPTER=1` は software の adapter (種類 `Cpu`) を求め、無ければ拒否する (macOS の wgpu には fallback adapter が無く、その時は実 GPU で走らせない) 拒否は `GpuError::DeviceCreation` で文面は `refusal::ADAPTER_REFUSED` で始まる (3 つの接頭辞は試験が固定する、enum に variant を足すと破壊的変更になるため既存の variant で運ぶ) 受け付けた adapter を stderr に出す hosted CI の試験 job は `ALICE_GPU_SLOT=ci-hosted` CI は試験の build がすべてこの feature を持つことと、application の build に変数名が現れないことを確かめる (`scripts/gpu_slot_guard_check.py`、`ci/gpu-slot-guard-consumer`)

- CI: 他の crate の `PREVIOUS_*_SEMANTICS_IDS` は一覧全体としてだけ使える (`contains` / `len` / `is_empty`、全体を回す iterator や for、引数として丸ごと渡す) とし、添字・slice のパターン・`.first` / `next` / `take` などを拒む `scripts/upstream_previous_ids_check.py` と試験を足した (ALICE-Edge と同じ中身の共有 file) 上流は major で一覧を空にする 走査した .rs が 0 件なら失敗 (security-audit.yml と preflight)
- `scripts/bincode_reach_check.py` (試験 `scripts/test_bincode_reach_check.py`): `cargo metadata --locked` を glsl だけ / 既定 feature なし / 既定の 3 通りで読み、本体から normal と build の辺でたどれる package を数える 前の 2 通りで bincode に届けば fail、既定で届かなければ fail (検査の歯)、たどれた package が 0 でも fail `src/` で `bincode::` を使う file が `src/asp_bridge.rs` と `src/io/asdf.rs` のちょうど 2 つでなければ fail CI (Linux) と preflight が走らせる
- `validity::measure_gaps` / `validity::local_gap`: 穴・溝・ポケットの幅を SDF の勾配の向きで測る (`local_thickness` の空間側の双対) pitch `cell` の格子のうち、空間側で表面から `√3 · cell` 以内の点を標本にし、`+∇d` の向きに材料へ戻るまで進んだ距離 (`d` + march) を隙間の幅とする 境界の対角を越えて戻らない ray は外の空間で、隙間に数えない `GapReport` は最小の幅・位置・標本の数・隙間の標本の数と `resolution` (`√3 · cell`、これより広い隙間は向きによらず必ず見つかる、狭いものは見落とし得る) を返し、標本 0 は `GapError::NoSamples` 既存の算術と識別子 (`SDF_SEMANTICS_ID` の pin) には触れない 試験 `tests/test_validity_gap.rs` (柱と壁の閉形式の隙間 1.0 / 2.0 / 3.0、1 mm 格子の点を避けた 0.6 の溝、resolution 未満の 0.3、外の空間だけ、面の無い範囲、変異 3 で red) `validity::GAP_TOLERANCE` (= 2 × march の許容) が報告の幅の誤差の上界 (距離が正確な場で、向かい合う壁の幅に対して) 限界との比較は幅 + 許容 < 限界で不合格にする (限界ちょうどに設計した幅を自分の誤差で落とさない) 面の上や面のすぐ外 (許容以内) から測る時は、まず面から離れてから再進入を判定する 鋭角の溝 (2 面が交わる線へ向かって幅が閉じていく所、平面の楔や板に寝かせた円柱の接線) は幅でなく `Crevice` (位置と 2 面の角度) として `GapReport::crevices` に返し、`min_gap` / `gaps` に数えない 判定は標本の壁に沿って相手の面の接平面との交線へ半分ずつ進み、幅が `4 × GAP_TOLERANCE` 以下まで閉じれば溝、閉じ止まれば (0.95 倍以上) 幅 平行な向かいの面 (`sin` が 1e-3 以下) は幅 壁の点が面の稜線上 (4 分の 1 格子の先で向きが約 20° 以上変わる) の標本は向きが定まらないので幅にも溝にも数えず `edge_samples` に数える 試験: 平面の楔 20 / 45 / 60 / 80° は角度 ±2° の溝で幅なし、90 / 120° はどちらも無し、交線が測る範囲の外にある楔も溝、寝かせた円柱は溝で幅なし、立てた円柱は幅なし、板の 1.0 上の球は幅 1.0、底 0.3 のテーパ溝は幅 (変異 3 で red: すべて溝 / 溝にしない / 稜線を飛ばさない) 稜線で飛ばした標本があっても、向かい側の標本から隙間を報告する (45° に回した角材の稜線と壁の 1.0 は `1 + cell / 2` 以内、厚さ 0.4 の板の先端と壁の 1.0 は許容以内、格子 0.25 / 0.33 / 0.4、変異 2 で red: すべて飛ばす / 飛ばした数を数えない) 厚み 0 の膜 (場が 0 に触れるだけで負にならない所、共有面で union した 2 つの箱を外面に合わせて引いた時に開口全体にできる) は材料でないので、そこを壁にした幅も、そこに戻った幅も読まず `GapReport::sheet_samples` と `sheet_location` に返す 判定は面の点の少し奥 (`4 × GAP_TOLERANCE`) の場が 0 以上で、向きが面の外向きの逆 (膜の向こうの空間から離れる向き) の時だけ (凸の稜線の奥が隣の面の上に乗る格子点は膜にしない) 試験: 継ぎ目のある溝は膜を報告し膜からの幅 2.0 を読まない、1 つの箱で切った同じ溝は膜 0、厚さ 0.2 の本物の壁は膜でなく両側の 1.0 の溝を幅として読む (変異 3 で red: 膜にしない / 戻った先を見ない / 向きを見ない) 溝の位置は、標本の点でなく、壁に沿って歩いて 2 面が交わる線に達した点で記録してまとめる (前は標本の点で記録したので、溝 1 本の楔の領域全体が数百件になり上限 1024 に達した、45° の板 1 枚で 1024 → 33) 試験: 楔の溝はすべて交線 (x = y = 0) の上で、長さ 16 の 1 本が 40 件以下 (変異: 標本の点で記録すると red) 例 `examples/gap_widths.rs` (柱と壁の 1.5 の溝、1 点からの `local_gap`、傾けた板の溝)
- 木をたどる関数の stack の検査: `scripts/stack_budget.sh` が最適化なし / ありの native build と wasm32 の release build (module の stack 1 MiB、wasmtime の engine stack 1 MiB) で stack の試験を走らせ、`scripts/stack_frame_gate.py` が同じ binary から再帰する駆動の 1 段の frame を prologue で読んで K 倍が 64 KiB 以内か (arm64 / x86-64、K は source の定数) と、loop の駆動と検査が自分を呼ばないこと (`--no-recursion`) を確かめる (関数が見つからなければ fail) `scripts/browser_stack_canary.py` は headless Chromium の background thread で wasm の `eval` と compile がどの深さまで動くかを測り、wasm の試験の深さ (1792 段) 以上を `eval` と compile の両方に求める CI の `stack-budget` job (Linux / macOS) と preflight が走らせる
- `SdfNode::RepeatCells` (`SdfNode::repeat_cells(spacing, count, mirror)`、`modifiers::modifier_repeat_cells` / `CellNeighbours` / `CellVariation` / `RepeatCellsError` / `MAX_CELL_COUNT`): 鏡映つきの cell 反復 軸ごとに間隔 s (0 の軸は反復しない) で、無限 (`count` が `None`) か原点を中心に n 個 (1 軸あたり 2^16 個まで、f32 で cell の境界が厳密な範囲) の cell に点を写し、`mirror` で 1 つおきの cell の局所座標を反転する (隣の copy が cell の境界で鏡像になる、偶奇は c − ⌊(n − 1)/2⌋ で数えるので原点を含む cell は反転しない) 子が自分の cell に収まる時は全 copy の最小と一致し (厳密、Lipschitz 1 を保つ)、cell からはみ出す子は過大評価になる (近似、試験が誤差を測る) `mirror = false` は間隔が正の軸で `RepeatInfinite` と bit 一致 (間隔 0 は向こうでは反復にならない値、こちらは反復しない軸)、有限の数は `RepeatFinite` の法則 (cell 番号の clamp) とは別 木・bytecode・勾配・区間・bound・GLSL / HLSL / WGSL 隣の cell の最小 (`neighbours`) と cell ごとの変化 (`variation`) の欄は保存形を変えないために先に置き、型が off の状態しか持たない (`CellNeighbours::OFF` だけ、`CellVariation` は値を作れない) ので設定した node は作れず、保存された値は読み込み (json / asdf / I-packet) が復号の時に欄の名前つきで拒否する (木のどこにあっても) compile は不正な間隔・数を `CompileError::UnsupportedPrimitive` (`RepeatCellsError` の文面) で拒否する 併せて `diff` の子の列挙を `SdfNode` の全 variant の網羅にした (`MetricBlend` の子を辿っていなかった) 同じ領域反復の方法は Inigo Quilez の記事 (iquilezles.org/articles/sdfrepetition) でも知られている
- `SdfNode::SmoothBlend { a, b, k, kernel, mode }` (`SdfNode::smooth_blend(other, k, kernel, mode)`): 核を選べる平滑合成 核 `SmoothKernel` = `Circular` (等値線が半径 k/√2 の円弧、C1、a = b での食い込み k(1 − 1/√2)) / `Quartic` (C2 の 4 次、食い込み 3k/16) / `Sigmoid` (C∞、台が有界でない、食い込み k)、演算 `BlendMode` = `Union` / `Intersection` (−smin(−a, −b)) / `Subtraction` (−smin(−a, b))、`k <= 0` は合成なし 核の法則は `operations::smooth_blend` の表 1 か所 (木・bytecode (opcode 141)・SIMD・勾配の重み・区間・bound・GLSL / HLSL / WGSL の helper) 同じ方法は Inigo Quilez の記事 (smin) でも知られる `.asdf.json` は核と演算を名前で書き、知らない名前は読み込みで `Err` 未対応: JIT と Rust の source 変換 (どちらも `UnsupportedNode` / unsupported を返す)、FFI / Python / C# の constructor 試験 `tests/test_smooth_blend_oracle.rs` (幾何から導いた閉形式と f64 で 2e-6 以内 (3 核 × 3 演算 × 3 幅 × 81² 点)、a = b の食い込み、有界台の核は合成の外で min と bit 一致、円の核の等値線が円弧、合成した場面の差分商 ≤ 1、有限入力に有限出力、勾配と中心差分、`.asdf.json` の往復と未知の名前の拒否、木と bytecode の bit 一致)、corpus に 9 場面 (GPU と CPU の parity・区間の健全性・det golden)、共有表の 2 核の入れ替えと shader helper の入れ替えでそれぞれ red
- `Sdf2dNode::UnevenCapsule` (`Sdf2dNode::uneven_capsule(a, b, ra, rb)`): 2D の先細りの線分 (端 a で半径 ra、端 b で半径 rb の 2 円の凸包、距離は厳密) 一方の円が他方を含む時は大きい方の円 評価の本体は `primitives::sdf_uneven_capsule_2d_core` で、角柱 `sdf_uneven_capsule` と共用 (角柱の値は切り出し前と bit で同じ、unit test で固定) 試験 `tests/test_sdf2d_oracle.rs` (端の円を線形に補間した円の和 `min_t |p − c(t)| − r(t)` を f64 の黄金分割で解いた値と 2e-5 以内、7 形 + 半径が等しい時に `Line` と一致、変異 4 種 (横方向の abs 省略・半径の入れ替え・包含時に max・軸の符号) がそれぞれ red)
- `operations::smooth_min_weight` と `SMOOTH_UNION_BLEND_GLSL`: 多項式の平滑和の距離と、面のどれだけが第 2 引数かの重みを同じ法則で返す (距離は `smooth_min` と bit 一致)
- GPU の読み出し: wgpu の待ち (60 s) が打ち切られると未完了の出力 (0) が `Ok` で返っていた dispatch ごとの目印で完了を確かめ、未完了なら `GpuError::BufferMapping` を返して以後その evaluator を使わない (`eval_batch` / `eval_batch_pooled` / `eval_batch_full` / `read_hits` / `eval_batch_async`)
- `GlslShader::to_vulkan_compute_shader` の module-scope の float 配列を変数で書く SPIR-V を通る経路で長い `const` 配列は最初の dispatch でのコンパイルに分単位かかった (1 loft で 12 分超 → 約 1 秒) `source` と fragment / OpenGL compute の形は `const` のまま (driver の GLSL compiler が変数を拒否することがある) 全身規模の GLSL を動かすものではない
- GPU の読み出しの待ち: wgpu の 60 s の待ちをやめ、device を poll して自前の期限 (既定 10 分、`GpuEvaluator::set_wait_limit`) まで待つ 期限を過ぎた読み出しはエラーを返し、その evaluator は以後の作業を断り、device とバッファは実行中の作業のためプロセスの終わりまで保持する (Metal engine はこの期限を持たない) `tests/test_gpu_wait_limit.rs` が lavapipe で確かめる
- `update_params` の拒否: `new_dynamic` の木と parameter 以外 (形、loft の行、stack の断面など shader に焼かれるデータ) が違う木は panic で拒否する 値だけの更新は従来どおり 頂点 9 以上の `Polygon2D` は Dynamic mode で頂点を parameter のままにする
- `bound::bound` / `Bound` (`Bound::lower` / `Bound::slack` / `Bound::depth`) / `BoundTarget` / `bound::bounding_sphere` と `eval::eval_union_bounded` / `eval::eval_union_bounded_stats` / `UnionBoundStats`、`WgslShader::transpile_with_union_bounds` / `WgslShader::transpile_union_skip_count`: 和集合の被演算子の評価値の下界 `k·|p − c| − r − (depth + 1)·2⁻²⁰·(1 + |p| + |c| + r)` (CPU は k = 1、shader は twist ごとに k に 1 − 2⁻¹⁰ を掛ける、余裕は節点ごとの丸めの見積もり、導出は `bound` の文書) で、それまでの最小値より下界が大きい被演算子を評価しない 値は通常の和集合と bit で同じ (min は順序に依らない) 下界を示せない node (滑らかな合成・繰り返し・noise・非一様 scale・正でない scale 等) は常に評価する 例 `union_bounds`
- `SdfNode::Loft` / `SdfNode::LoftCurves` (`SdfNode::loft` / `loft_capped` / `loft_curves` / `loft_curves_knots` / `loft_curves_capped` / `loft_curves_knots_capped`、`primitives::loft`): 軸の spline に沿って断面 (極座標の調和級数、または閉じた cubic B-spline) を掃く形 端は平らかドーム (曲線の断面は頂点をずらせる) CPU・bytecode の拒否・WGSL / GLSL / HLSL・JSON
- `SdfNode::SectionStack` (`primitives::SectionStack`) と `SdfNode::SmoothSectionStack` (`primitives::SmoothSectionStack`): local Y に沿って閉じた輪の断面を積む形 (多角形の輪を線形に、閉じた spline の輪を距離の Hermite 補間で) level ごとに輪の数が変わってよい `SdfNode::Polygon2D` の多角形は頂点数によらず解析勾配と配列の shader で評価する
- 読み込みでの作り直し: `Loft` / `LoftCurves` / `SectionStack` / `SmoothSectionStack` は読み込み時に入力から上界を計算し直し、保存値と bit で比べて違えば拒否する (上界が小さいと距離を過大に読み、sphere tracing が面を越えるため) `LOFT_LAW_VERSION` は異なる版の木を先に拒否する目印
- 構築時の拒否: 自分と交差する輪 (`SectionStack` / `SmoothSectionStack`) と、行の間で混ぜた断面が自分と交差する `LoftCurves` は `Err` 軸の曲率半径より太い断面の拒否は標本でなく区間ごとの Bernstein 係数の上界 (`loft::axis_curvature_bound`) で判定し、標本の間の急な曲がりも拒否する
- `compiled::TranspileError` と `WgslShader::try_transpile` / `try_transpile_with_node_data` / `try_transpile_with_node_data_checked`、`HlslShader::try_transpile` / `try_transpile_checked`、`GlslShader::try_transpile` / `try_transpile_with_version`: loft と stack のデータの読み出しごとに添字の範囲を出力時に証明し、配列の外に出る読み出しがあれば `Err` で拒否する 既存の `transpile*` は同じ場合に panic する (`# Panics`、constructor で作った木では起きない)
- `tests/test_gpu_submit_limit.rs` と `tests/common/gpu_batches.rs`: 試験が GPU に 1 回で送る点を 2048 までにし、それを超える直接の dispatch を source から読んで拒否する 点数の分かる大きさ自体を試す 2 件だけを、点数と node 数の積の上限つきで例外に載せる `tests/test_shader_minimal_trees.rs`: 各構築の最小の木が全 dialect で出力でき、GPU が CPU と一致する
- `GpuEvaluator::new_checked` / `GpuEvaluator::read_hits`: 証明した範囲の外に出た読み出しを数える評価器 (binding 5 の `atomic<u32>`、wgpu と Metal の両 engine) 試験と診断用で、値は通常の shader と同じ


- `SdfNode::GridWarp` と `transforms::GridWarp` / `GridWarpData` / `GridWarpError` (`SdfNode::grid_warp`): 正則格子の各節点に affine 写像 (行優先 3x4、12 float) を持ち、点の格子の 8 節点の写像を三線形に混ぜて点に掛ける領域変形 姿勢側の空間に、姿勢から rest pose へ戻す写像 (skin した mesh から標本化した LBS の逆行列など) を置けば、rest pose の SDF を子にしてポーズを付けられる (位置で重みが変わる、`SdfSkinning` は木全体で 1 つの affine) 傾きの上界は局所で、構築時と読込時に保存値から計算する (入力からは読まない): cell ごとに `λ_c = max ‖A_i‖₂ + sqrt(Σ_k (D_k / h)²)` (D_k は軸 k の辺の写像差の cell 上の上界、‖A‖₂ は AᵀA を Jacobi 回転で対角化した Gershgorin の上界)、節点は 8 つの隣接 cell から各軸 `⌈reach / h⌉` cell 以内の最大 `Λ_n` (点の cell は全ての角の隣接 cell なので reach の球を覆う)、点では三線形の `Λ(p)`、値は `clamp(child(x) / Λ, −R, R)` (R = max(reach, |child(x)| / Λ_g)、Λ_g は全節点の最大 = 箱全体での写像の傾きの上界 ⇒ reach より遠くでも ±reach に貼り付かず光線が大きく進む) (表面までの距離を超えない、変形が近くで剛体なら距離そのもの、遠くの急な変形に引きずられない) 場の傾きの申告は `1 + reach · |∇Λ| / min Λ` の cell 最大 形は格子の箱の内側に切り取った変形後の子 (写像は箱の中でしか定義されない): 箱に clamp した点の値 d、箱までの距離 e、箱の符号付き距離 b から `max(d + hypot(e, max(d, 0)) − max(d, 0), b)` (箱の中は箱との共通部分、外は d ≥ 0 で hypot(e, d)、d < 0 で e = 切り取った形までの距離そのもの、子の面が箱をはみ出しても距離を超えない) bytecode / JIT / Rust 出力は未対応 (`CompileError::UnsupportedPrimitive`)、WGSL / GLSL / HLSL は写像と Λ を module の定数か (GPU 評価では) node data buffer から読む 定数で書く経路 (GLSL / HLSL と書き出し用の WGSL) は target の stack と配列の上限に当たる (Metal は 13 float × 125 節点で compute 関数の stack 超過、browser の WGSL は 32767 要素まで) 大きな格子は `GpuEvaluator::new` (node data buffer) で評価する 試験 `tests/test_grid_warp_oracle.rs` (回転の格子は回した球の閉形式と 2e-6 以内、箱の外は真の距離の下界、値の球の中で符号が変わらない (球面 26 方向 × 4 半径、10 万点超)、遠くの急な変形が表面近くの値を縮めない (1 % 以内)、急な段差の閉形式で距離を超えず ±reach に収まる、申告の傾きが差分商を上から抑える、node data の binding が data のある時だけ宣言されること、GPU と CPU が 2e-6 以内 (段差の場面を含む)、箱をはみ出す子は箱で切った有限円柱の閉形式を超えず符号が一致し蓋の上では距離そのもの、点の Λ が reach 以内の全 cell の実測の傾き以上 (k を 1 減らすと red)、写像の線形部分が cell の角で違う時も Λ が実測の傾き以上、急な floor でも申告の傾きが差分商を抑える、区間評価が標本値を含む、変異 13 のうち 11 で red、残り 2 は重み 0 の節点を読むだけの添字の変異と、範囲の切り上げで余裕がある節点の最大の取り方の変異)
- `eval::eval_rest_point` と `WgslShader::transpile_with_rest_point`: 点の rest 点 (rest pose で定義された色や模様の法則を読む点、木の根の座標) を返す 和集合は近い方の子、積集合は遠い方の子、差は第 1 被演算子をたどり、姿勢の node (grid warp の写像と `SdfNode::Pose` の直下の剛体の動き = 回転の上の平行移動) は逆にし (Pose の下がそれ以外の形なら CPU は None、shader は Err)、それ以外の平行移動・回転・拡大は自分の座標で作った部品の配置として rest 点を親の座標へ戻す (腕の軸の座標で作った stack を grid warp の下に置いた木でも rest 点が体の座標に来る) shader 版は同じ module に `fn sdf_eval_rest(p: vec3<f32>) -> vec3<f32>` を足し、距離関数と node data を共有する (同じ内容のデータ配列は 1 度だけ出す) ねじり・曲げ・繰り返し・鏡映など点を別の形で動かす node があれば CPU は None、shader は Err 試験 `tests/test_rest_point.rs` (配置の平行移動・回転・拡大で rest 点が点そのもの、剛体の姿勢で R⁻¹(p − t) かつ距離が同じ回転と平行移動と bit で一致、回転格子の閉形式、grid warp の下に配置した部品で写像の点、grid warp と剛体の姿勢の和集合の選択、積集合は遠い方・差は第 1 被演算子、回転の上の平行移動でない Pose の拒否 (5 形)、ねじりの拒否、GPU の rest 点が CPU と 2e-6 以内 (和・積・差を含む木)、変異 13 個 (配置の戻しの省略 3 種・姿勢を逆にしない・姿勢の下の配置まで逆にする・積集合で近い方を選ぶ・差で第 2 被演算子・他の形の Pose を受け入れる、CPU と shader) がそれぞれ red)
- `SdfNode::Pose` (`SdfNode::pose` / `SdfNode::rigid_pose(rotation, offset)`): 直下の剛体の動き (回転の上の平行移動、`rigid_pose` が作る形) が姿勢であることを示す node 距離・勾配・区間・material・bytecode・JIT・各 shader では子をそのまま読む (距離は同じ回転と平行移動と bit で一致) rest 点だけがその動きを逆にする (grid warp の横に置く剛体の複製など、姿勢で動かした部品を rest pose の色で塗るため) golden の行 `pose` を足した
- GPU 評価の node data buffer (binding 4、データの長さに固定した `array<f32, N>` の storage): `WgslShader::transpile_with_node_data` は節点ごとのデータ (lattice の制御点・heightmap・grid warp の写像) を shader の定数でなく `WgslShader::node_data` に積み、compute shader はデータがある時だけ `alice_node_data` を宣言する `GpuEvaluator::new` (wgpu と Metal の両 engine) はこの経路で buffer を bind する (大きなデータで shader の text が膨らまない) 非同期の構築は従来どおり定数で、データ付きの shader を渡すと `GpuError::InvalidFormat` で拒む `transpile` (書き出し用) の出力は変わらない 試験 `tests/test_node_data_gpu_parity.rs` (lattice の制御点と heightmap の標本が node data buffer に載り、GPU が CPU と 2e-5 以内、buffer の添字を 1 ずらすと red)
- `mesh::subdiv`: Catmull–Clark subdivision of quad cages (`Cage` = positions, quads, integer edge sharpness) with open boundaries and creases `subdivide` (one step), `limit_positions` (every vertex's point on the limit surface), `limit_mesh` (the cage subdivided to a level with its vertices on the limit), `limit_normals` (the limit surface's unit normal from the two tangent masks at smooth interior vertices of any valence, `None` at boundary / crease / corner vertices) and `check` (manifold, consistent winding, Euler characteristic, valence defect) A position no face uses (`CageError::UnusedVertex`) and a vertex whose faces form more than one fan (`CageError::NonManifoldVertex`) are refused, as is a finite sharpness above `MAX_SHARPNESS` = 10 (`CageError::SharpnessTooLarge`; `INFINITE` stays sharp at every level), A vertex with a finite sharpness s on an edge at it takes its s steps on its own local patch before its limit is taken (a semi-sharp crease shapes the limit only for those steps; a vertex's limit depends only on its 1-ring and the edges at it, so the work stays O(valence) per step, never four times the whole cage per step) A dart (one sharp edge ending at an interior vertex) takes the fixed point of its local subdivision (the smooth limit mask is not its limit) Example `subdiv_cage` (a creased cube: topology, one step, the limit mesh and its normals) The trigonometry and square roots use `alice_det_math` Tests (in the module): a regular grid against the bicubic B-spline, the subdominant eigenvalue convergence at extraordinary vertices, the cube corner, boundary and crease B-spline curves, a paraboloid grid against its closed-form normals, extraordinary vertices against the deeply subdivided limit's normals, the two refusals, a sharpness-1 crease against the regular mask after one step and the deep limit, a sharpness-1 edge point, a dart vertex, no normal at crease vertices, a semi-sharp crease vertex's normal against the deep limit, the sharpness bound, the local patches against the global subdivision, a 576-face cage with sharpness 10 within 64-face patches, a dart against its deep subdivision
- CI: Unreal / Unity (VRChat) / Unity (unity-sdf-universe) の self-hosted job は editor・UAT・Unity の log を公開 artifact に上げない (machine の path、account の profile、install の root、Unity の serial と machine id が載っていた) log は runner の中に 14 日置き (`scripts/ci-log-retain.ps1`、`<run id>-<attempt>` の dir だけを消す)、job log には無害化した要約 (失敗の種類と module / rule の名前は残す) を出す job が出す行は全部 `scripts/ci-log-sanitize.psm1` の `Protect-CiLine` を通す (drive の path・UNC・Unix の home は `<path>` にし末尾の ASCII の file 名だけ残す、Unity の serial・machine id・licence client の channel は `<redacted>`、環境の account と machine の名前は `<user>` / `<host>`、消しきれない path が残る行は出さない) Unreal の job 名は install の path でなく版 (UE 5.7 / 5.8) を名乗る 試験 `scripts/test-ci-log-retain.ps1` (wiring-guard の 3 OS、架空の名前と path を植えて 1 つも残らないこと、失敗の行・URL・file 名が残ること、保管・14 日の削除・関係ない dir を消さないこと、84 件、0 件の比較で失敗、変異 13 個で red) 3 つの workflow の path filter に `scripts/ci-log-*` を足した
- `MeshSignMode::WindingNumber` と `mesh::winding` (`solid_angle` / `winding_number` / `winding_report` / `WindingReport`): mesh 由来の SDF の符号を一般化 winding number (Jacobson ら 2013) で決める (`w ≥ ½` が内側) 三角形の立体角は Van Oosterom–Strackee の式を `f64` で、`alice_det_math::sqrt64` / `atan2_64` を使い三角形番号順に足す (全 target で同じ bit) 三角形の平面上の点は 0 とする 穴・切れ目・折り目の隙間・接する部分・自己交差 (重なりで 2) があっても内側を保つ (`ExteriorFloodFill` は穴や切れ目から内側へ漏れて内側全体が外側になる: 1 行の極の穴と 1/36 の切れ目の UV 球で内側 1237 点が 0 点) 巻き方の一貫は必要で、2 つの三角形が同じ向きに走る辺がある mesh は `MeshSdf::try_new` が拒む (`winding_report` が数える) 1 点の評価は全三角形の和 (O(三角形)) 試験 `tests/test_mesh_winding.rs` (八分円の三角形の 1/8、閉じた球の 1 / 0、穴と切れ目、接する箱と 1 mm の隙間、交差する箱の重なりで 2 と face normal の符号が外れる点、反転した三角形の検出と拒否、平面上の点、3 OS の bit の固定値、7 つの変異で red) `ExteriorFloodFill` の文書に水密な mesh 用であることを書いた
- `mesh::winding::orientation_report` / `OrientationReport` / `VOLUME_TOLERANCE` / `ORIENTATION_SAMPLES`: 閉じた成分 (共有する辺で繋がる三角形) ごとの向きを数える 符号付き体積は成分の最初の頂点を原点に `f64` で三角形番号順に足す (FMA なし、全 target で同じ値) 体積が負の成分は、他の成分の winding number を成分の三角形の重心で (番号順に最大 16 個) 測り、整数から ¼ 以内の最初の値が 1 以上なら空洞、未満なら内向き 整数に近い値が無い、または `|V| ≤ 1e-9 · L³` (L は成分の外接箱の最大辺) は未決 `MeshSdf::try_new` は winding の符号で内向きと未決の成分を拒む (全体が裏返った閉じた球は辺の向きが一貫しているので `winding_report` は 0 を返し、中心が外側と判定されていた) 空洞 (外向きの殻の中の内向きの成分) は受け入れる 試験 `tests/test_mesh_winding.rs` (裏返った球の拒否、空洞の受理と殻の外の内向き球の拒否、交差する外向きの箱の受理、最初の標本が他の殻の上にある内向きの箱 (殻の外は拒否、空洞は受理)、外向きの箱に重なる内向きの箱と体積 0 の閉じた成分を未決として拒否、開いた成分は判定しない、変異 7 つで red)
- ALICE-Law G11: `alice-law-conformance.toml` の G11 を pass にした (この crate に載る共有 file はすべて持ち、ALICE-Law の表の bytes、保留の行は目標の bytes、`scripts/g11_table.sh` と `scripts/shared_files.sh` で指摘 0) `scripts/test_g11_table.py` に行が 1 つも無い表は比べたものが無く失敗する試験を足した
- ALICE-Law G8: バイナリと ASCII の STL、3MF、バイナリと ASCII の FBX、OBJ (と MTL)、PLY、GLB (meshopt 圧縮を含む) と glTF JSON、USD、STEP、IGES、Alembic の書き手は、意味の識別子を書く `provenance::meaning_id(form, semantics)` は `alice_zip::law_id::LawIdHasher` (law-id v2) で形式の名前・その配置の版・意味の識別子を hash し、保存した bytes の意味を表して実行時の識別子と異なる バイナリの欄は同じ位置 (STL の header の `9..41`)、文字の形式は新しい key `alice:meaning_id=` (3MF は metadata の名前、glTF は `asset.extras`、USD は `customLayerData`、Alembic は archive の metadata の key `alice:meaning_id`) に書く 両方の key を持つ file は読めないものとして拒む 読み手は期待する識別子と以前の識別子 (`PREVIOUS_SDF_SEMANTICS_IDS`) で計算し直して比べ、7.0.0 までの file (元の key `alice:semantics_id=` か欄の識別子そのもの) は以前の世代として `VerifiedPrevious` で読む 別の演算方式の file は保存値・期待値・形式と版を名指しして拒む (`ProvenanceError::MeaningMismatch` / `IoError::MeaningMismatch`) 試験 `tests/test_g8_meaning_id.rs` (7.0.0 の main が書いた file を `tests/fixtures/provenance/mesh_raw_v2*` と `sphere_raw_v2*` に固定) producer の識別子はそのまま
- CI (ALICE-Law G11 (a) / (b)): `scripts/g11_table.sh` が ALICE-Law の `scripts/g11_table_check.py` を `.github/g11-table-pin` の版で取得し (SHA-256 を照合)、`conformance/g11.toml` が manifest の pass の gate ごとに行を持つかを確かめる (ci.yml の wiring-guard と preflight) pass の gate の行が無い・checker の SHA-256 が違う・pin が壊れている時は失敗する 試験 `scripts/test_g11_table.py` ALICE-Law の pin (`.github/shared-files-pin`・`.github/g11-table-pin`) と README の block の版を `0a5de013` に揃えた
- CI: `scripts/law_readme_block_check.py` は README.md と README_JP.md の ALICE-Law の block が名指す版が、この repo の ALICE-Law の pin (`.github/shared-files-pin` の `rev`) と同じことを確かめる (pin が無い・読めない時も失敗する、試験 4 件を追加)
- ALICE-Law G11: `conformance/g11.toml` (ALICE-Law の `scripts/g11_table_gen.py` が `conformance/g11-shared-rows.toml` と この repo の `conformance/g11-own.toml` から生成) が pass の gate ごとに checker・canary・比較 0 件の試験を挙げる (`scripts/g11_table_check.py`: 12 行、pass の gate は 10 個、指摘は 0 件) G4 / G5 の canary は `tests/test_det_golden.rs` の `checker_rejects_a_wrong_hash` (golden の比較を helper に分け、hash を 1 桁変えた表と 行の無い表でそれぞれ失敗することを確かめる、全 hash を受け入れる比較にすると red)、G6 の canary は `tests/sdf_semantics_id.rs` の `the_identifier_moves_with_each_entry`
- CI: ci.yml と preflight に `tests/test_det_golden.rs` と `tests/sdf_semantics_id.rs` を走らせて `scripts/libtest_count.py` で件数を確かめる step を足した (それぞれ 4 件未満で失敗) release-profile.yml と preflight の `test_det_golden` の下限を 3 件から 4 件にした
- CI (ALICE-Law G11 (c)): `.github/shared-files-pin` を ALICE-Law の現在の共有 file の表に合わせ、この repo が載る保留の行の目標の bytes を持つようにした (`semver_gate.py`・`test_check_eol.py`・`test_law_readme_block_check.py`・`test_tracked_binaries.py`・`test_version_sync.py` を更新、`check_pipe_grep_q.py`・`release_baseline.py` とその試験を追加、追加した 2 つはまだ CI から呼ばない、`id_move_check.py` とその試験は置かない) `scripts/shared_files.sh`: 写し 43 件、指摘 0
- ALICE-Law G8: examples が書く全体の text は意味の識別子を持つ `examples/support/stored_text.rs` の `write_whole_text` は先頭の `//` の塊にこの build の識別子が無い text (無い・別の識別子・塊の外) を書かずに断り、`write_fragment_text` は識別子を持つ text を断片として書かない `msl_emit` の MSL、`shader_export` の全体の kernel (GLSL の compute / Vulkan / fragment / full pipeline、HLSL の compute)、`unreal_corpus_oracle` が plugin に commit する `SdfCorpusOracle.usf`、`rust_transpile` の生成した Rust は前者、material function・custom node・Unity の custom function・BlinkScript の本体・node ごとの `.ush`・C++ の manifest header は後者で書く 試験 `tests/test_g8_example_text.rs` (CI と preflight、5 件未満で失敗) は examples を実際に走らせ、書いた file を全て entry point の有無で分類する (entry point があれば識別子を持ち、無ければ持たない、生成した Rust は全体 判定は `tests/common/shader_text.rs` の `has_entry_point`、`tests/test_shader_text_provenance.rs` と同じ 1 つ) ので、全体の kernel を断片として書くと落ちる `scripts/provenance-pending.txt` の未対応の書き手は 0 件 (60 件すべて試験で確かめる)
- CI: `tests/test_shader_text_provenance.rs` (ALICE-Law G8 の shader text の識別子) を gpu-parity job (lavapipe、feature `gpu,glsl,hlsl,volume`) と macOS の test job (feature `msl`) で走らせる どちらも走った試験が 9 件未満なら失敗する preflight にも同じ 2 つの step を足した
- CI: `scripts/test_public_text.py` が公開する text の検査の完全性を試す (ALICE-Law の checker を pin で取って走らせる、network を使う) 置いた note link が tree でも commit message でも検出されること、置かない tree と commit が 0 件で通ること、新しい commit が無い時は commit を読まないこと、SHA-256 が pin と違えば exit 2、pin の revision を取ること (checker が今と違う以前の revision を pin にして確かめる) `scripts/public_text.sh` の範囲の検査・件数の条件・SHA-256 の照合・取得する revision を壊す変異 8 件は失敗する
- CI: `alembic-oracle` job (ubuntu) が Alembic の release (`tests/oracle/alembic-library.txt` の版 1.8.12、upstream の tag の tarball を sha256 で確かめてから展開、HDF5 無しの Ogawa だけで build、install 先は版と sha256 を key に cache) を build し、`scripts/alembic_library_check.py` で library の版 (major.minor が pin と一致) と HDF5 無しを確かめた上で `tests/oracle/alembic_reader.cpp` と `alembic_refwriter.cpp` を Alembic の library で build して `tests/test_alembic_oracle.rs` の ignored の試験を走らせ、3 件未満で失敗する `.abc` の書き手・`src/provenance.rs`・oracle を変えた push で走る preflight にも同じ step を足し (手元の library の版を同じ script で確かめる)、Alembic の header が無い環境では `PREFLIGHT-SKIP:` 行を出す Ubuntu と Debian の stable には Alembic の C++ の package が無いので apt でなく build する
- CI: 配布物の監査 `scripts/release_artifact_audit.py` release の zip と wheel を upload の前に読み、build した機械の home の path・秘匿の名前 (ALICE-Law の検査器が SHA-256 で持つ)・内部の運用の語・token の形の文字列が無いことを確かめる (zip などの container は中の file まで読み、読めない container・比較 0 件は fail、repo の追跡 file と byte 一致の file は公開文書の検査に任せる) release の library と wheel は `scripts/release_remap_flags.sh` の `--remap-path-prefix` で checkout と cargo home の path を置き換えて build する 試験は path を埋めた binary が red、置き換えて strip した binary が green
- ALICE-Law G3: `MslShader` の MSL は先頭に `#pragma METAL fp contract(off)` を置き、`MslShader::REQUIRED_COMPILE_OPTIONS` (`MslCompileRequirements`: fast math off、言語版) が compile の option の唯一の出所になる (source の先頭の comment にも書く) 試験 `tests/test_msl_metal_oracle.rs` が Metal 上で積和の 3 形が融合しないこと、必要な option で零の符号が保たれること (Metal の既定では落ちるのを ignore の観測の試験 `metal_default_fast_math_loses_the_sign_of_zero` で記録)、corpus 152 件が Metal で compile できること、Metal と CPU の差を確かめる
- CI (ALICE-Law G3): `scripts/glam_feature_check.py` (試験 `scripts/test_glam_feature_check.py`) が `cargo metadata` (全 feature、全 target) で解決した依存の graph の `glam` に `fast-math` feature が無いことを確かめる `fast-math` は fma の target feature と併せて glam の SSE2 の `mul_add` を 1 回の丸めにし、graph のどの crate からでも共有の glam に付けられる glam を 1 つも見ない時は失敗 (Linux の CI と preflight)
- CI (ALICE-Law G3): library の clippy 設定で `wide` の積和 (`f32x8` / `f32x4` / `f64x4` / `f64x2` の `mul_add` / `mul_sub` / `mul_neg_add` / `mul_neg_sub`) 、`glam` の `Vec2` / `Vec3` / `Vec3A` / `Vec4` / `DVec2` / `DVec3` / `DVec4` の `mul_add`、`wide` の超越関数 (積和の多項式で計算する `sin` / `cos` / `tan` / `sin_cos` / `asin` / `acos` / `asin_acos` / `atan` / `atan2` / `exp` / `ln` / `log2` / `log10` / `powf` / `pow_<型>`、4 型)、target によって近似命令になる `f32x8` / `f32x4` の `recip` / `recip_sqrt` と JIT の `InstBuilder::fma` を禁止し、各々に canary の形を足した (`scripts/clippy_lib_gate.py` が自分の path で指摘されることを確かめる、190 形、library は該当の呼び出しを持たない) shader の文字列に `fma(` / `fmaf(` / `mad(` が無いことを、`src/` の文字列 literal の走査 `scripts/shader_fma_guard.py` (試験 `scripts/test_shader_fma_guard.py`、0 件で失敗) と、node の corpus を GLSL / WGSL / HLSL / BlinkScript / MSL の両 mode で transpile した出力の試験 `tests/test_shader_no_fused_multiply_add.rs` で確かめる GPU の compiler が `a * b + c` を自ら縮約する経路 (GLSL / HLSL の `precise`、MSL の safe math、WGSL) は未対応 挙動の変更なし
- `io::export_obj_with_stamp` (ALICE-Law G8): STL / 3MF / FBX と同じく、主の意味の識別子に並べて producer の識別子 (`alice:producer_semantics_id=<hex>`) を OBJ の header comment の行に置く (MTL file にも) producer が無い時は `export_obj_with_provenance` と同じ bytes `provenance::read_with_producer` が両方を読み戻す
- CI (ALICE-Law G8): `scripts/provenance_writers.py` が `src/neural.rs` も数え、学習した network を stream に書く `NeuralSdf::save` を公開の書き出し関数に含める (まだ意味の識別子を書かないので `scripts/provenance-pending.txt` の未対応の一覧に置く、書き出し関数は 45 個)
- `alice_sdf::unordered` を公開した (`UnorderedMap` / `UnorderedSet`、走査できない hash collection、ALICE-Law G13) 他の crate が自分の library で std の `HashMap` / `HashSet` を禁止し、代わりにこの型を使えるようにする 一部の feature でしか build されなかった `UnorderedMap::is_empty` / `min_key_by` を常に公開し、`UnorderedSet::is_empty` を足した `Debug` は導出をやめ key の順に出す (導出した `Debug` は中の hash collection を hash の順に出し、run ごとに違った) 例 `examples/unordered_collections.rs`
- 試験 `tests/test_g8_mesh_import.rs` (ALICE-Law G8): mesh の importer (STL / OBJ / PLY / FBX / FBX full / GLB / GLB bytes / USDA) ごとに、公開した 6.1.0 が書いた識別子の無い bytes (`tests/fixtures/provenance/mesh_v1.*`) は `Unpinned` で読み `*_pinned` は拒む、この crate のものは `Current`、以前の識別子は `VerifiedPrevious`、別の識別子は両方で拒む、値が識別子でない時は `InvalidFormat` (識別子の無いものとして読まない) を確かめる 識別子を無視する・壊れた識別子を無いものとして読む・`*_pinned` が識別子の無いものを通す・USDA や GLB bytes の判定を飛ばすなどの変異 6 件はすべて失敗する
- CI: text の file の行末の検査 `scripts/check_eol.py` (試験 `scripts/test_check_eol.py`) と `.github/workflows/eol.yml` を足した `git ls-files --eol` で text の file が index か working tree で CRLF / 混在なら失敗 (`-text` と binary は除く、比べた数を出し 0 件は失敗)、workflow は ubuntu / macos / windows で走り、preflight にも同じ検査を足した (ALICE の crate で同じ中身の file)
- ALICE-Law G2 / G13 の試験: `tests/test_law_scalar_minmax_ties.rs` が scalar の Law の max / min (`law_max_f32` / `law_min_f32`) を公開 API (`operations::sdf_union` / `sdf_intersection`、`Interval` の `min` / `max` / `hull` / `intersect`、`AabbPacked` の `union` / `intersection`) から ±0 の組の両順と NaN (`f32::from_bits` で payload を変えたもの) で bit 単位に確かめる (従来の golden と符号の試験は scalar の min を壊しても通っていた) `svo` feature の `src/unordered.rs` の unit test は CI のどの lib の試験でも build されていなかったので、`cargo test --lib --features svo unordered::tests::` の step を ci.yml と preflight に足し、2 件未満なら失敗にする manifest の件数 (G2 / G6 / G13 / G14) は数を書かず、数を出す command を書く
- CI (ALICE-Law G8): library の clippy 設定 (`.github/clippy-lib/clippy.toml`、`scripts/clippy_lib_gate.py` が生成) が serde_json / bincode の読み込みの入口 (`serde_json::from_*` / `serde_json::de::*` / `serde_json::value::from_value` / `serde_json::Deserializer::from_*` / `serde_json::Deserializer::new` / bincode の `decode_from_*` など) と serde の trait method `Deserialize::deserialize` / `DeserializeSeed::deserialize` (`serde_json::Value` 自体が Deserializer なので、型の `deserialize` を直接呼ぶ読み込みも見つかる、derive の展開は外部の proc macro なので対象にならない) を禁止する clippy は解決後の path で照合するので、別名 (`use serde_json as sj`)・波括弧の import・再 export も見つかる 確認した読み込み箇所は `#[allow(clippy::disallowed_methods, reason = "stored form <checked|other-type|pending>: …")]` を付け、`scripts/bare_serde_reads.py` (試験 `scripts/test_bare_serde_reads.py`) がその一覧と理由の書式を確かめる (箇所 0 件・状態の誤り・12 字未満の理由・`expect` での指定で失敗 (root の設定では禁止していないので未充足になる、各箇所に読み込みが残っていることは下の hidden check が確かめる)) canary (`scripts/clippy-lib-canary`) に別名・波括弧 import・`value::from_value`・bincode の reader API・`Value` や組み立てた Deserializer からの trait method などの書き方を 1 行ずつ置き、各行に診断が出ることを確かめる 設定の path が関数を指さない時も失敗する `scripts/clippy_lib_hidden_check.py` は libm 用の allow を外した写しで、この読み込みの診断 (serde_json / bincode の入口と serde の trait method) がすべて確認済みの箇所の中にあり、各箇所に 1 件以上あることを確かめる SDF の木の型は `Deserialize` を残すので (型の field の並びで、保存形式の読み手ではない)、crate の中の読み手が素の serde で木を読まないことをこの検査が受け持つ
- 試験 `tests/test_g8_tree_text.rs`: `.asdf.json` と ASP の I-packet が意味の識別子を持ち、読み手が確かめることを、公開した 6.1.0 が書いた bytes (`tests/fixtures/provenance/tree_v1.asdf.json`、`i_packet_v1.json`) を含めて確かめる
- CI (ALICE-Law G7): `scripts/api_boundary.py` (ALICE-Analytics / ALICE-Edge / ALICE-Sync と共有、試験 `scripts/test_api_boundary.py`) が rustdoc JSON から境界の入口 (bytes / text / reader を受ける fn、extern "C"、pyo3 の入口、wasm32 だけの fn、serde と FromStr の impl、外部の再公開) を列挙し、`scripts/api_boundary.toml` の判定 (handshake / local / pending) と照合する 一覧に無い / 古い / handshake の試験が無い / 理由が 12 文字未満 / G7 が pass なのに pending が残る / 比較 0 件のいずれかで fail 720 件 (Linux だけの 1 件を含む): handshake 6 (.asdf の読み込みと識別子・producer の識別子の照合)、local 652、pending 62 (.asdf 以外の保存形式・受信した packet・画像・外から渡す shader text の読み込みは識別子を確かめない、G8 の残り) 一覧は判定の理由ごとに件数付きでまとめる CI は clippy job で wasm32 target を入れて走らせ (target が無ければ fail、一覧の feature が `LINT_FEATURES` と同じことも確かめる)、preflight は target が無ければ `PREFLIGHT-SKIP:` 行で明示する 1 つの OS でだけ compile される入口 (godot の gdextension macro が Linux で埋める glibc の thread 終了 hook) は `host` 表に OS を書き、その OS で比較して他の OS では `PREFLIGHT-SKIP:` 行を出す CI は Linux でだけ走るので、macOS / Windows だけの入口はまだ列挙されない (静的に数えて 0 件) `alice-law-conformance.toml` の G7 は pending が残る間 unverified
- CI (ALICE-Law G11 (c)): `scripts/shared_files.sh` (ALICE-DetMath と同じ script) が ALICE-Law の `conformance/shared-files.toml` と `scripts/shared_files_check.py` を `.github/shared-files-pin` の版で取得し (SHA-256 を照合)、commit した tree の共有 file が表の bytes と一致するかを比べる (ci.yml の wiring-guard の各 OS と preflight) 差がある・表に無い共有 file がある・1 件も比べない・pin が壊れている時は失敗する 試験 `scripts/test_shared_files.py` (共有 file の 1 byte を変えると red) `.gitattributes` で `*.sh` を全 OS で LF に固定した (bash で実行し、共有の script は表と byte 単位で比べるので、Windows の CRLF の checkout では違う bytes になる)
- CI: `scripts/abi_decl_check.py` は tests / examples の `extern "C"` 宣言と `src/ffi` の export を、引数の順序付きの型列に加えて戻り値の型 (無ければ `()`) でも比べる (戻り値の型の誤りは全 target で compile と link が通るので、宣言の誤りとして残っていた) 試験 `scripts/test_abi_decl_check.py` (引数の群の入れ替え、戻り値の型の違い・欠落・余分、比較 0 件、export 0 件) を ci.yml の同じ step と preflight で走らせる
- CI (ALICE-Law G7): `scripts/api_boundary_parsers.py` (試験 `scripts/test_api_boundary_parsers.py`) が rust-analyzer の SCIP の呼び出しの graph (`scripts/scip_reach.py` と同じ、同じ commit から作った索引) で `scripts/api_boundary.toml` の `fn::` / `abi::` (extern "C") / `binding::` (pyo3 の wrapper が呼ぶ Rust の関数) / `target::` (wasm32 だけの関数) の各入口から辿り、`local` と判定した入口が parser に届くと失敗する (理由付きの `[parser_exempt]` を除く) parser は manifest の `parsers` (serde / bincode 以外: naga の WGSL と GLSL、wgpu の `create_shader_module`、image の `load_from_memory` と `open`、alice-codec の rANS、libasp の packet) と、library の clippy 設定が禁止する保存形式の読み手 (serde_json の `from_*` と `Deserializer` の構築、serde の `Deserialize::deserialize` / `DeserializeSeed::deserialize` とその impl、bincode の decoder) で、後者は clippy 設定から取るので 2 つの一覧はずれない 前者の crate (`parser_crates`) の関数で名前が parse 系 (decode / parse / load / open / read / from_* / import / compile) のものを索引が持てば、`parsers` か理由付きの `[parser_not_parser]` に無い限り失敗する (後から呼び始めた parser を一覧が落とさない) Cargo.toml の dev / build 以外の依存 (optional と target 別を含む) は全て `parser_crates`・保存形式の読み手の crate (serde / serde_json / bincode)・理由付きの `[not_parser_crates]` のどれかに分類し、分類の無い依存と依存でない項目で失敗する (後から足した parse 用の crate を呼ぶ前に止める) 索引に無い `parsers` の名前・保存形式の読み手が索引の何にも合わない・索引が定義を持たない入口で `[parser_unindexed]` に無いもの・別の commit や dirty な tree の索引・`parsers` の削除・比較 0 件も失敗する `impl::` / `reexport::` は索引にこの crate の本体が無いので辿らず、件数を報告する `scripts/scip_index.sh` は索引の commit を `<out>/commit` に書く 関数 pointer の呼び出し・他の crate の impl への動的な呼び出し・macro の展開の中は辿らない (docstring に書き、関数 pointer は試験に残す) ci.yml の scip job と preflight で走らせる (追加の索引の build は無い) 見つかった判定の誤り: `load_lod_chain_metadata` は識別子を確かめるので `handshake` に直した (739 件: handshake 46、local 669、pending 24)
- CI (ALICE-Law G7): `scripts/api_boundary.py` を macOS と Windows でも走らせる (ci.yml の `api-boundary-os` job、clippy job の step と同じ command) rustdoc は走る host の項目だけを記述するので、macOS / Windows だけで compile される入口はそれぞれの leg で列挙され、一覧に無ければ失敗する 各 leg は列挙 0 件で失敗する (api_boundary.py の既存の検査) 他の OS の `host` の項目は `PREFLIGHT-SKIP:` 行で示す
- CI (ALICE-Law G8): `scripts/provenance_writers.py` が command-line tool (`src/bin/`) の関数も数える CLI の関数は `pub` でないので、text の走査は `src/bin/` の全ての関数を、索引 (`--index`) は `src/bin/` で定義された全ての関数を入口として調べる 呼び出しの graph は `src/bin/` の参照を辺でなく根として持つので、各関数は自分の本体が参照するものと、呼ぶ CLI の関数が参照するものから辿る 索引だけが見つける入口も、`delegates to` の理由はその file の本体で呼び出しを確かめる (`convert` / `demo` は `io::save`、`export` / `print` は拡張子で library の書き出し関数を選ぶ) `delegates to` の理由は `to` の後に名指したすべての関数を照らす (分岐ごとに書き出し関数が違う関数は `delegates to a (and to b for ...)`、従来は最初の 1 つだけを照らしていた) 見つかった 2 件: `to-mesh` は OBJ を手で組み立てて識別子なしに書いていたので `io::export_obj` で書く (法線あり、UV と MTL なしは従来どおり) `texture-fit --shader-output` は生成した shader の text を識別子なしに書くので未対応の一覧に置く (書き出し関数は 57 個) 試験 `scripts/test_provenance_writers.py` (CLI の関数の候補化、他の場所の private な関数は対象外、索引の入口の key)
- CI (ALICE-Law G8): `scripts/provenance_writers.py` が `examples/` も数える (利用者が写す書き方なので、手で書く保存形式も対象にする) `src/bin/` と `examples/` の関数は名前や戻り型でなく書き込み先 (sink) か `_with_provenance` / `_with_stamp` で候補にする `examples/` の書き出し関数も `tests/` の表で覆える 見つかった 11 件: `examples/export_mesh` は OBJ を手で書いていたので `io::export_obj` で書く、`examples/bake_assets` の `law.bytecode` と `manifest.json` は識別子を持つ (下の Changed)、生成した shader / source の text を書く 4 件 (`msl_emit` / `rust_transpile` / `shader_export` と、`unreal_corpus_oracle` が plugin に commit する HLSL と manifest header) は未対応の一覧、残り 5 件 (外部の形式の入力・試験用の PNG・覆われた書き出し関数の bytes・plugin の自動試験が同じ実行の中でだけ読む parity corpus の golden・`bake_teeth.sh` 用の破壊) は理由付きで書き出し関数でないとする (書き出し関数は 63 個、覆われた 49)
- `mesh::dual_contouring::DcTopology` と `dual_contouring_with_topology` / `dual_contouring_field` (`SdfNode` でない任意の場、mesh への距離や `|p| f(p) - h` の offset 面を受ける): `DcTopology::Manifold` は cell の中の面ごとに頂点を置き (交わる辺を cell の面の上の loop でまとめ、4 角が交互の面は asymptotic decider で繋ぎ方を決める)、1 cell 1 頂点が非多様体の辺を出す所でも閉じた多様体の mesh を返す `DcTopology::OneVertexPerCell` は従来と bit 一致、`dual_contouring` / `dual_contouring_compiled` / `DualContouringConfig` は変更なし
- `MeshBvh::closest_triangle(point) -> Option<(usize, Vec3, Vec3)>`: 最寄りの三角形の入力の index (`indices` の 3 個ずつの位置)・重心座標・点を返す 点は `closest_point` と同じ bits、同じ距離の三角形は index の小さい方、空の mesh と有限でない点は `None` 面積 0 の三角形は 3 辺の最寄り `BvhTriangle::closest_point_barycentric` も公開した (`BvhTriangle::closest_point` の bits は変わらない)
- `tests/det_math_calls.rs`: `src/` が呼ぶ alice-det-math の関数と `DET_MATH_FUNCTIONS` を両方向で比べる (完全な path / `use` / まとめ・入れ子・名前替えの import) 読めない使い方と、比較 0 件は失敗

### Changed
- **Breaking** `operations::JoinAroundData` に欄 `round` が増えた 構造体を書き下す所は `round: None` を足す 保存した木に欄が無ければ `None` として読む 使わないときは `null` を書く
- **Breaking** `primitives::BentSectionStackData` に欄 `soft` が増えた 構造体を書き下す所は `soft: None` を足す 保存した木に欄が無ければ `None` として読む 使わないときは `null` を書く
- `BentSectionStack::slope` は `const fn` でなくなる 値は今までどおりで、`soft` の形のときだけその傾きの上限を返す
- **Breaking** 意味の識別子 `6730c515…` で書いた保存データは、すべて識別子の不一致として拒否する 対象は `SdfNode::BranchJoin` / `JoinAround` を持つ木だけでなく、その識別子を持つすべての木で、`.asdf` と packet のほか、識別子を書いた text (`.asdf.json`) も含む この 2 つの node はどの release にもまだ入っていない間に保存の形へ長さの欄を足したので、古い形の bytes を新しい形として読み違えないためにこうする バイナリの形では、この判定は中身を decode する前に行う それより前の識別子も受け付けない (下の `443238e4…` の項) 識別子を書いていない text の扱いは変わらず (`_unverified` の読み手だけが読む)、長さの欄が無ければ 0 と読む 対処: 元の式や text から作り直して保存する 試験 `tests/test_binary_refusal.rs`
- **Breaking** 意味の識別子 `443238e4…` を刻んだ保存データは、木・mesh・画像・volume・shader の text・`LiveSdf` の snapshot のどれも、識別子の不一致として拒否する `_unverified` の読み手も拒否する (識別子の無いデータだけを通す) 楕円体の値が変わり、保存データの識別子からは楕円体を含むかが分からないので、楕円体の無いデータも対象になる 対処: 元の式や text から作り直して保存し直す 試験 `tests/test_binary_refusal.rs` の `a_file_from_before_the_ellipsoid_was_mended_is_refused`
- 識別子の不一致の文面 (`IoError` / `ProvenanceError` / `DecodeError` / `CodecError` / `GpuError` / `MslError`) に対処を足した: この版で元から作り直して保存し直すか、書いた版で読む
- **Breaking** `LiveSdf` の `check_state` は、SDF か Physics の識別子が違う payload に、壊れた payload と同じ `StateError::InvalidValue` でなく `StateError::SemanticsMismatch` (保存された識別子と期待する識別子を持つ) を返す
- text の形 (`.asdf.json`) の読み手 (`io::from_json_string` / `load_asdf_json` とそれぞれの `_unverified`、`llm_schema::validate_sdf_json`) は、バイナリの形と同じく、木を decode する前に識別子を判定する 読めない木を持ち、別の識別子も書かれた text の答えは、decode の誤りから識別子の不一致に変わる 識別子の無い読めない text は、`from_json_string` / `load_asdf_json` では「識別子が無い」と答える 読める text の扱いは変わらない 試験 `tests/test_binary_refusal.rs` / `tests/test_g8_tree_text.rs`
- **Breaking** `compiled::msl::MslError` に variant `Refused(String)` を、`compiled::InstancedGpuRefusal` に variant `NoShader { reason }` を足し、どちらも `#[non_exhaustive]` にした (外の crate で網羅的に `match` する利用側は `_` の arm を足す) shader の文が無い node を持つ木で返り、文面に node の名前が入る
- `compiled::TranspileError` の文面を `shader emit refused the tree: …` にした 配列の外を読む data read だけでなく、shader の文が無い node (`<node の名前>: no shader text`) でも返るため
- `docs/node-support.md`: shader の文が無い 7 つの node の `glsl` / `wgsl` / `hlsl` の列は `err` (拒否) と書く (`msl` の列も同じ)
- CI: node と backend の対応表の step に feature `ffi` と `volume` を足した (拒否の試験が C ABI と volume bake も通るようにするため)
- `SDF_SEMANTICS_ID` を `443238e4…` から新しくした 理由は 3 つ: golden の表に、3 次の核 (`SmoothKernel::Cubic`) と端を滑らかにした 2 次の核 (`SmoothKernel::QuadraticSoftFifth`) の 6 行と、幅に足す長さ・棒・最小幅と膨らみを併せ持つ結合・角度 0 のねじりの 10 行と、遠方を丸くした断面の積み重ね (`bent_section_stack_soft_far`) と底を丸くした結合 (`join_around_round_bottom`) の 2 行を足した / crate が呼んでいるのに識別子に入っていなかった alice-det-math の 4 つの関数 (`acos64` / `hypot64` / `powf64` / `sin_cos64`) と、遠方の丸い形が呼ぶ 2 つ (`exp64` / `ln64`) を `DET_MATH_FUNCTIONS` と `DET_MATH_PINS` に入れた (37 → 43) / 楕円体の値が、最小の半軸に直交する中央の面のすぐそばで変わり、ほかの場所でも丸めの範囲で変わった (Fixed の `SdfNode::Ellipsoid` の項、golden に `ellipsoid_beside_middle_plane` の行を足した 既にある行で動いたのは `ellipsoid` の 1 行だけで、577 か所のうち 41 か所、差は最大 2.4e-7) 楕円体のほかの、既にある形の値は 1 bit も変わらない 以前の識別子はもう再現しない (`PREVIOUS_SDF_SEMANTICS_IDS` は空) 試験 `tests/sdf_semantics_id.rs` の `the_443238e4_identifier_was_these_rows_and_is_refused`
- 依存: alice-physics の要求を `>=6, <8` から `>=6, <9` にする Cargo.lock は alice-physics 6.0.0 のまま動かさない
- 依存: alice-physics の要求を `6` から `>=6, <8` に広げ、6 と 7 の両方を受ける Cargo.lock は 6.0.0 のまま動かさない
- 依存: Cargo.lock の alice-physics と alice-physics-core を 6.0.0 (ALICE-Physics main b909a796) に進める (他の行は動かさない)
- `sim_bridge` は alice-physics 6.0 に合わせる: `SimulatedSdf::new` / `SimulatedSdf::from_arc` / `simulate_sdf` / `attach_physics` は `Result<_, WalledFieldRefusal>` を返す (`ModifiedSdf::new` が壁を宣言する場を拒否するようになったため、拒否を呼び出し側に返す compile した SDF の場は壁を宣言しないので実際には拒否されない) `gpu_mesh_with_physics` の error は `GpuPhysicsError` (`Gpu` / `Walled`) 破壊的変更 alice-physics の要求は `"6"` にする (6.0 で入った `Result` を使うので 4 と 5 では build できない)
- `scripts/ci_test_coverage_check.py`: CI の `run:` が呼ぶ repo の shell script (`scripts/x.sh` / `bash scripts/x.sh`、script が呼ぶ script も) の `cargo test` も、そこに至る経路で前に走る command がすべて許可の一覧 ($( ) の無い代入、export / local / readonly (PATH / IFS / RUSTFLAGS / RUSTDOCFLAGS / CARGO_* / RUSTC* を除く)、echo / printf (-v を除く) / :、set の -e / -u / -x / -o pipefail、set -e の下の mkdir / rm / mktemp / trap EXIT / tee / ${X:?}、書き先は /dev/null・標準エラー・代入した変数の path だけ、前に置いた RUSTFLAGS 等も拒否 (CARGO_TARGET_DIR を除く)、行は bash と同じ規則で語と演算子に分ける) に収まる時だけ、その step の呼び出しとして数える それ以外の command が前にある時、if / case / loop の本体、heredoc の本文、`&&` / `||` の後、届く呼び出しの無い関数の中の `cargo test` は `script_unreadable` で失敗する `"$@"` は呼んだ行の引数で展開し、字面の `--no-run` の行は拒否しない
- `scripts/ci_test_coverage_check.py`: build を変える環境変数を前に置いた `cargo test` は、script の中でも workflow の `run:` 行でも同じ一覧で拒否する (RUSTFLAGS / RUSTDOCFLAGS / CARGO_* / RUSTC*、置き場や作り方だけを変える CARGO_TARGET_DIR と CARGO_PROFILE_* は認める) script の中では cargo の前の command も読み、env は VAR= を同じ一覧で見て option (-i / -u / -S 等) を拒否し、time (-p) / nice (-n N) / command (option なし) だけを認め、それ以外 (exec / timeout / xargs / sudo / stdbuf 等) を名指しで拒否する
- `scripts/ci_test_coverage_check.py`: workflow の `run:` 行も script と同じ字句の分け方と同じ規則で読む `{ ...; }` の group は中の command を読み、cargo の前の command は script と同じく解決する (`--` の後ろの command を走らせるだけの repo の script は、検査器に path で載せた `scripts/peak_rss.py` / `scripts/run_tests.sh` が repo にある時だけ wrapper として辿る) `cargo test` の `--config` は profile.* と build.target-dir の key だけを認め (環境変数と同じ判定)、それ以外の key・設定 file・config を含む `-Z` を拒否する
- 入れ子の crate (`bindings/bevy/alice-sdf-bevy` / `bindings/openxr` / `ci/gpu-slot-guard-consumer` / `fuzz` / `mobile/uniffi-wrapper` / `scripts/clippy-lib-canary` / `server`) も Cargo.lock を追跡する lock が無いと alice-* の git 依存を main の先端で解決し、上流の major で落ちる 各 lock は root の Cargo.lock から作り、git 依存の rev は root と同じ
- 依存 (feature `physics`): Cargo.lock の `alice-physics` / `alice-physics-core` を 30c9d462 から ALICE-Physics main 54b475f7 に進めた `PHYSICS_SEMANTICS_ID` は `c82742de…` から `24736cec…` を経て `d81fe378…` に動く この crate は Physics の識別子を literal で持たない (payload の Physics 識別子は `alice_physics::PHYSICS_SEMANTICS_ID` と比べる) この crate が使う Physics の公開 API は足されただけ (外れたのは使っていない crate 内の `collide_points_sdf` だけ)、54b475f7 で変わった TGS の経路はこの crate から呼ばない `alice-det-math` は 6269efc2 のまま (ALICE-Physics の lock の 95934099 より新しく、`SEMANTICS_ID` は同じ bits)
- 依存 (feature `codec`): Cargo.lock の `alice-codec` を 3fdfd712 から ALICE-Codec main 5447b89f に進めた (3fdfd712 は `alice-crypto` 0.6 / `alice-db` 0.6 を要求していた、main は 0.7) 間の変更で `src` に触れたのは pyo3 の `python.rs` だけで、この crate が使う `quant` / `rans` / `wavelet` は変わらない `alice-crypto` / `alice-db` は optional でこの crate の依存の木に入らない
- 依存: `alice-physics` (optional、`physics` feature) の要求を `"4"` から `">=4, <6"` にした 5.0 で変わった公開 API (`ThickChain` の error 型、`PdController` / `PdController3D`、`joint_motor_3d`、`IslandManager::update_sleep`、`SleepConfig` / `SleepData` の欄) はこの crate では使っていない lock は 4.0.0 のまま 5.0.0 に解決し直しても `cargo check --features physics --tests --examples` が通ることを確認した
- **Breaking** `Sdf2dNode` に variant `FilledOutline` を足した (`Sdf2dNode` を網羅的に `match` する利用側は arm を足す)
- CI (Unreal): UE 5.7 の editor の Home Screen を切り (host project の `HomeScreen.EnableHomeScreen=0`)、automation と sample material の editor を `-nocef` で起動する 5.7 の Home Screen は起動時に network の確認をし、通った時だけ web の面を CEF で開き、D3D12 で CEF の RHI helper が試験の途中に assert して exit 3 になっていた (TEST COMPLETE の前) 試験は browser も network も使わない 併せて editor の log に CEF の行か Home Screen の network 確認の行が 1 行でもあれば job を fail にし、log が無い・空の時と、automation の log に `TEST COMPLETE. EXIT CODE: 0` が無い時も fail にする editor は `-LogCmds="LogHttp Verbose"` で起動し、すぐ応答した network の確認も log に残す (既定の詳しさでは応答した確認は行を残さない)、log に LogHttp が Verbose になった行が無い時も fail にする (詳しさが効かず 0 行になった時に通らない) editor は試験中も利用状況の送信 (datarouter) をしていたので host project で `bSendUsageData=False` にし、log に外への HTTP 要求が 1 行でもあれば fail にする (許す宛先は無し)
- sheet field と provenance の production code から panic の経路を 6 か所除いた: ASHF / ASKC の識別子の 32 byte は切れていれば `ProvenanceError::Unreadable` (truncated header) で返す / GPU の march は 1 回の dispatch の仕事量を手元で数えて dispatch の終わりに 1 行足す (最後の行を探さない) / kink の cell は印を付ける時に有効な brick の番号を持ち、後で引き直さない 結果と保存形式は変わらない
- **挙動の変更:** `GpuError::DeviceTooSlow` に `lower_bound` (速度が下限か) を足した (この variant を全 field で match していた呼び出し側は field の追加が要る)、`AdapterSpeed` に `lower_bound` を足した 速度の表の行は速度が `>=` で始まると下限として読む
- CI (Unreal): ci/ の push も main と同じく全ての版の engine で build する (版に依存しない変更で最新版だけを build していたので、古い版は main で初めて走っていた)
- 各 crate の `Cargo.toml` に `[package.metadata.alice] surfaces` (使える出口) を宣言し、README / README_JP の「バインディング」に同じ一覧の表を置いた 本体は rust / c / browser / wasi / python / unity / unreal (unity と unreal は c の出口を通す)、例とバインディングの crate は rust (wasm-demo は browser も)、試験・fuzz・server の crate は出口なし
- `gpu_context::refusal::ADAPTER_REFUSED` はこの crate 自身の試験の GPU の受け付け (`gpu-slot-guard` feature) だけが作る拒否の接頭辞なので、その feature がある時だけ存在する (ALICE の全 repository と製品 repository の main にこの名前と文面の利用は無い)
- `prove_gaps` の幅は 2 つの壁に接する球の直径だけで読む (これまでは弦との大きい方) 球は壁の点の差の向き合う向きの成分より短くならないので短く読まず、弦が足していたのは広がりの上限が抑える読み過ぎだけだった 凸の 2 本の柱の間などで幅が狭く出る
- `prove_gaps` の 1 つの領域の幅は、その領域にまとめた証拠のうち最も狭い読み (これまでは探索で最初に見つかった読み) 領域の中心と壁の向きは最初の箱のまま (合否の溝と開いた空気の判定が中心を読む)
- `sheet_field` GPU march: 仕事の数 `MARCH_WORK_BUDGET` は 1 回の dispatch で 1 本の ray が使える分 (slice) になった slice を使い切った ray は、その dispatch で 1 歩以上進んでいれば最後に終えた歩の境目で止まり、次の dispatch でそこから続ける (途中の歩はやり直す) 結果は 1 回の dispatch で march した時とビット単位で同じ 挙動の変更: `march_batch` は同じ ray に何度か dispatch を出すことがあり、1 回の呼び出しの時間は最大で `MAX_MARCH_SLICES` (16) 回分の dispatch の待ち時間になる 16 回で終わらない ray と、1 歩も進めない ray は未決 `MarchStats` に ray ごとの slice の数・仕事の和・やり直した仕事を足した これで 100 枚の面を浅い角度で通る ray も既定の設定で CPU と同じ判定になる
- `sheet_field`: 有限でない点 (NaN / ±inf を含む点) は CPU と GPU で同じ規則で読む どの brick にもどの境界にも入らず (`outside_lower_bound` は +inf)、各 sheet の `sample` は +inf、合成の値は (+inf, +inf, sheet なし) 挙動の変更: 有限でない点で結果が変わる公開の項目は `SheetField::eval`、`SheetField::eval_linear`、`Sheet::sample`、`outside_lower_bound` これまで CPU のこれらは NaN を含む点で sheet の外側の下界 (3 hc、例では 0.75) を返し、GPU は無限大を含む点で 1e30 を返していた 有限でない原点か向きからの march は両側で `Miss` になる
- CI (ALICE-Law G11): `.github/shared-files-pin` と `.github/g11-table-pin` を ALICE-Law 0b5c9ab7 に進め (表は `scripts/ci_test_coverage_check.py` と試験の GPU 受領の規則の bytes を移行先に持つ)、共有の写しを表が移行先とする各持ち主の main の bytes にした: `.github/workflows/eol.yml` と `scripts/workflow_concurrency.py` と試験 (ALICE-Analytics)、`.github/workflows/public-text.yml` (ALICE-Audit) 新しい `scripts/workflow_concurrency.py` は push と手動起動の run が同じ concurrency group を持つ workflow を拒むので、この repository の 8 つ (`ci` / `bake` / `fuzz` / `law-readme-block` / `oracle-status` / `release-profile` / `security-audit` / `wiring-status`) の group を手動起動ではその run の id で分けた
- CI (ALICE-Law G11): `.github/shared-files-pin` と `.github/g11-table-pin` を ALICE-Law 01ed6777 に、`.github/public-text-pin` を新しい `scripts/public_text.sh` が求める ALICE-Law a5824065 (持ち主の ALICE-Audit と同じ) に進め、共有の写しを表が移行先とする各持ち主の main の bytes にした: `scripts/id_move_check.py` と試験、`scripts/test_shared_files.py` (ALICE-Analytics)、`.github/workflows/public-text.yml` / `scripts/public_text.sh` / `scripts/test_public_text.py` (ALICE-Audit) README の ALICE-Law block を同じ rev で作り直した 配布物の監査 `scripts/release_artifact_audit.py` は a5824065 の検査器の container 読み (残りの上限を渡す `_members`、上限超えは読む前に報告) と HMAC で持つ非公開の名前に合わせ、検査器の呼び方が変わった時は「読めない container」でなく error にする (試験を追加)
- CI (Unreal): 2 分ごとの記録に、機械の memory (物理 / 空き / committed と上限) と private memory の大きい process の上位 8 つ (名前と大きさだけ) を足す (`buildplugin.procs.log`、job log には出さない、止める条件は変えない)
- CI (Unreal): 2 分ごとの記録で、前回の記録からの CPU の増えが 1 s 未満の compiler について、thread の待ちの理由・handle 数・source (rsp)・precompiled header の大きさ・work dir が virus scanner の除外にあるかを `buildplugin.procs.log` に書く (job log には出さない、止める条件は変えない)
- CI (Unreal): BuildPlugin の全行を開始からの秒と出力の種類つきで `buildplugin.log.times` に、2 分ごとの build の process (cl / link / mspdbsrv / dotnet など) と CPU 秒を `buildplugin.procs.log` に書く (runner に残す log) 無出力で止めた時は各 compiler の command line・handle 数・thread の状態も足す 止める条件 (無出力 20 分) と runner の設定は変えない `ci-log-stall-watch.psm1` に `-SnapshotSeconds` / `-OnSnapshot` と結果の `TimesPath` / `Snapshots` (試験 `scripts/test-ci-log-stall-watch.ps1` の 7 と 8)
- transpiler の walk (`compiled/transpiler_common.rs`): 到達しない分岐の `unreachable!` 6 か所を、その状態を作れない形に置き換えた (walk の次の節点は常にある、2 項演算の待ちは第 2 被演算子と演算の種類 `Binary` を最初から持ち、`combine_binary` は `Binary` を網羅して照合する、walk が送らない 2 項演算と包みの分岐は walk に委ねる) 出力の shader の text は同じ (`tests/transpile_deep_nest.rs` / `tests/transpile_deep_tree.rs` の SHA-256 が一致)
- **Breaking** `validity::GapReport` に `no_wall_samples` / `no_wall_location` を足した (struct literal で作る利用側は 2 field を足す) 格子の標本のうち、自分の向きに壁の無いもの (下の Fixed、貫通する差の中の標本) の数と 1 点 `samples` に含む `measure_gaps` は全標本がそれだった時 (何も比べていない時) `GapError::NoSamples` を返す
- 複製 (`InstancedSdf`) の GPU shader は、元の形の 1 回の評価の loop の積 W に応じて複製数の上限を下げる: 上限は `floor(MAX_TRIP_PRODUCT / W) - 1` (loop 検査器は上限 B の loop を B + 1 回と数えるので 1 を引く)、最大 `MAX_INSTANCES` 新しい `InstancedSdf::gpu_instance_limit(&node)` がこの値を返し、`to_instanced_wgsl` の loop の上限と `instance_upload_for(&node)` の拒否は同じ関数から出る 上限が 0 になる元の形 (W が上限の半分を超える) は `try_to_instanced_wgsl` が型付きの `InstancedGpuRefusal::BaseOverCeiling` (W を文面に含む) で拒否し、`to_instanced_wgsl` の module は作る所で拒否される `instance_upload` (元の形を受け取らない) は loop の無い元の形でだけ正しい: 保持している `CompiledSdf` は CPU の形で shader の loop が見えないため、GPU に渡す時は同じ木で `instance_upload_for` を使う (`gpu_instance_limit` が `MAX_INSTANCES` なら両者は一致) この crate の corpus で上限が `MAX_INSTANCES` 未満になる元の形は 173 中 9: stairs 14 / loft 70 / loft_curves 74 / loft_nofade 74 / loft_faded 30 / ellipsoid 1007 / helix 2339 / section_stack 1284 / smooth_section_stack 329 (以前はどれも 4096 で、1 回の評価の積は stairs で 16,785,409 だった)
- GPU で評価する木は 1 回の呼び出しの loop の積が `gpu_loop_bound::MAX_TRIP_PRODUCT` (2^16) を超えると拒否する (device を使う前に、型の付いた `GpuError::ShaderCompilation`、文面は `gpu_context::refusal::UNBOUNDED_SHADER_LOOP` で始まり、多角形の和の行数 × 最大の多角形の頂点数であることと、木を分けるか CPU の経路で評価することを書く) そうした木は CPU の経路でだけ評価する 実測の最悪は 4097 (この crate の corpus 全体、階段の上限) この機の 138 repository で GPU 評価を使うのは ALICE-LOL の試験だけで、その木に多角形は無い (行数 × 頂点数の最大 0) 以前は受け付けていた木 (例: 41 頂点の多角形 2000 個の和、82,000) は CPU の経路になる 利用者が渡す shader text (`GpuEvaluator::from_wgsl` / `from_glsl_compute`) は列挙できないので、作る所で device の前に検査する
- 試験 `test_gpu_lifecycle_oracle` が `src/gpu_context.rs` の外で禁じる呼び出しに adapter の要求・Metal の device・shader module の作成を足した
- `validity::prove_gaps` / `GapReport::verdict`: 隙間の合否 `GapVerdict` (`Pass` / `Fail` / `Undetermined`) 空気側の証明 `prove_gaps` は箱を再帰で分け、場の区間 (`eval_interval`) と区間の勾配 (`eval_interval_gradient`) から向き合う壁 (向きの内積が `FACING_DOT` = −0.5 未満) を探し、壁の点を表面まで進めて 2 点の距離 (隙間の上界) を証拠にする 証明の仕事量は木の評価回数 × node 数 (値 1、向き 2、区間 2、区間の勾配 3) で数え、`GAP_PROOF_WORK` (2³⁰) を超えたら止める (同じ入力で同じ所で止まる、止まった証明は合格にならない) verdict の順は `Fail` > `Undetermined` > `Pass`、`Pass` は証明が狭い空気を見つけず未判定の箱も残さない時だけで、`GapCertificate` は合格した範囲を持つ 不合格は厳密な場で確かめた証拠がある時だけ: 膜は面まで進めた点の奥が空気の時だけ `Fail(Sheet)`、そうでない膜の標本は `Undetermined(UnconfirmedSheet)` 証明は限界・範囲・形 (`diff::tree_hash`) が格子の読みと同じ時だけ使い、違えば `ProofForAnotherLimit` / `ProofForAnotherRegion` / `ProofForAnotherShape` 試験 `tests/test_validity_air_proof.rs` / `tests/test_validity_verdict.rs` / `tests/test_validity_small_features.rs` (2 本のピンの閉形式、床の上の箱、60° の V、cell より細い部品の間の 1.0、限界・範囲・形の違う証明、仕事量の上限) 例 `gap_widths` が溝の verdict を出す
- `prove_gaps` の材料の被覆: 場の値が材料までの距離より小さい所 (切り取りの刃が部品からはみ出すと刃の外面が値を決め、材料はずっと遠い) でも空気の箱を証明できるようにした 箱から `L/2` 以内の材料を場の符号だけで読む 8 分木 (証明 1 回に 1 つを共有) を近い順にたどり、材料を含み得る節の向き (箱から見た円錐、中心の向きと両側の半角) のどの 2 つも内積 `FACING_DOT` 未満の向きを取り得なければ、箱のどの点も向き合う 2 つの最近点を持たない (隙間の定義は module の文書に 1 か所) 円錐は中心でなく範囲で比べる 値の規則・勾配の区間・壁の点の証拠で決まらず、壁の点が届かず、箱の値の区間が正の時だけ使う (`max_depth` では 8 分割の 2 段下でも試す) 仕事量は評価に加えて cache と heap の操作も数える 試験 `tests/test_validity_distance_bound.rs` (板を貫く幅 1.4 の溝で刃が面から 0.1 はみ出す: `L = 0.5` は隙間なし・未判定 0、`L = 2.0` は溝の中に証拠、刃の面に材料を載せた 0.1 の層は隙間、溝と 40° の V で 1 単位あたりの時間の比が 4 以内) 変異 6 種 (円錐の中心だけで比べる・`FACING_DOT` を緩める・場の値を距離として読む・材料の上界で絞らない・cache と heap を数えない・被覆を使わない) がそれぞれ red 隙間を含む箱は被覆まで届かないという主張 (証明でなく試験中の主張、根拠と未実施の探索を module の文書に書いた) を置き、被覆はそれが破れても健全なように自前の試験を持つ (1 枚の壁の上の箱は分割で消える・40° の V と薄い板の間は消えない・円錐の比較・乱数 400 場面で保持した円錐が材料の上界以下)
- CI: `semver-checks.yml` は Rust の toolchain を固定した外部 action でなく、`rust-toolchain.toml` の channel を読んで `rustup toolchain install` する run step で入れる (action の branch が動くと固定した sha に届かなくなるため、channel を読めない時は step を落とす)
- バイナリ `.asdf` の本体と ASP の I-packet の木を、bincode 2 の legacy config でなく alice-serial の `bincode1` (bincode 1 の layout) で書き読みする 書く bytes は同じ (`tests/test_bincode1_fixtures.rs` が、変更前の encoder が書いた corpus の全場面 (100 を超える variant) と 500 段の union の鎖の `.asdf` を固定し、今の writer の bytes・読み込んだ木・ASP の本体が一致することを確かめる) 読み込みは 2 点で厳しくなった: 入れ子の深さは 1024 まで (`ASDF_MAX_DEPTH`、左に深い union の鎖は 1 段 2 levels、500 段は読め 520 段は `Serialization` の Err、測った最も深い木は text-to-print の preset 44 / LOL の文書 27 / LOL の panel 35 / Figure の humanoid 32) と、木の後ろに残る byte の拒否 (writer は残さない、bincode 2 の reader は無視していた) 長さは全部、残りの byte と 256 MiB の上限で照合してから確保する 書き込みは本体を 1 度メモリ上の byte 列にしてから CRC と一緒に書く (以前は流しながら書いていた) feature `asdf` は bincode でなく alice-serial を引き、bincode はどの feature の組でも依存の graph に無い (`scripts/bincode_reach_check.py` を 4 通りの組で「bincode に届かない、alice-serial は asdf がある時だけ届く」に向け直した、`bincode1::` を使う file は `src/asp_bridge.rs` と `src/io/asdf.rs` の 2 つ) library の clippy 設定 (G8) は alice-serial の `bincode1::from_slice` / `from_slice_with_depth` / `from_slice_prefix` / `from_slice_prefix_with_depth` も保存形の素の読み込みとして禁止し、canary が 4 つとも捕まえる 試験 `the_declared_order_is_the_encoders` と fuzz の `fuzz_bincode_roundtrip` (再 encode した bytes の一致を足した) も bincode1 に移した
- 木をたどる関数の loop (K 段を超えた部分): 2 項の node の最初の値 (`eval` の距離、Lipschitz の上界、評価 stack の深さ) を別の stack に積んで後で取り出す形をやめ、その値を合成を待つ項目 (`Pending::Combine` / `LOwed::Bin` / `DepthOwed::Two`) が持つ 取り出す時の `expect` が無くなる bytecode の compiler は 2 項の演算を node から読み直さず、`open` が node の腕で読んだ演算 (`BinOp`) を持ち回って全ての演算に網羅的に対応する命令を作る (node を受けて対応の無い種類に `unreachable!` を置いていた関数をやめた) 出力は同じ (bytecode・Lipschitz・評価器の golden と、ループと再帰の差分試験が bit で一致) 命令数 (arm64、release、1 回の呼び出し): eval の 24 部品の rack 14606 → 14606、深さ 256 の鎖 69056 → 65903、compile の rack 25746 → 25298、深さ 256 の鎖 162188 → 168107 (+3.6 %、ループの項目が演算の値を持つため)
- `eval` の木をたどる再帰 (K 段まで): 1 つの node を 1 回の match で処理する (これまでは `descend` が node の種類で分けて子を返し、`combine` / `finish` が同じ種類でもう一度分けていた) 2 項の node は `combine` と同じ law の関数を、1 項の node は `descend` / `finish` を呼ぶので law は 1 箇所のまま 再帰の部分は `scripts/gen_eval_rec.py` が `combine` と `descend` から書き出し (CI の Format job と preflight が `--check` で書き出しと file の一致と、`SdfNode` の全種類が 2 項・1 項・葉のどれか 1 つに入ることを確かめる、試験 `scripts/test_gen_eval_rec.py`) 結果は bit で同じ (`src/walker_drivers_tests.rs` の差分試験と境界試験、bytecode と Lipschitz の golden) 命令数 (arm64、release、1 回の `eval`): 24 部品の rack 14606 → 13566 (約 7 %)、深さ 256 の鎖 66261 → 64353 (約 3 %) fd8f5612 の rack 11870 に対して 1.14× で、目標の 1.06× (深さの検査は残す) には届いていない 残りは葉の 2 回目の match と各腕の node の読み直しで、葉を同じ match に入れる次の段で測る 各腕の関数は自分の種類を match で読み、他の node は一般の経路 (`descend` / `combine` / `finish`、どの node も正しく評価する) に渡すので `unreachable!` を持たない (`unreachable!` は 29 から 1、bit は同じ、eval の命令数は rack 13566 → 13553、深さ 256 の鎖 64353 → 62672、最適化なしの build の `eval_rec` の frame は 592 B のまま)
- bincode (RUSTSEC-2025-0141、保守終了、修正版なし) を新しい feature `asdf` の後ろに置く `asdf` は既定で有効で、`cli` / `asp` / `ffi` / `python` も有効にするので、これらの build での `.asdf` の読み書きは変わらない `default-features = false` でこれらを有効にしない build (glsl だけの利用側など) は bincode を解決せず、`save_asdf` / `load_asdf` / `load_asdf_unverified` / `save_asdf_with_provenance` が無く、`.asdf` の path への `io::save` / `io::load` は feature の名前を書いた `IoError::InvalidFormat` を返す (`.asdf.json`・`AsdfHeader`・`io::get_info` は使える) 試験 `io::tests::test_binary_needs_asdf_feature` (拒否・何も書かない・JSON の往復、拒否を JSON の書き込みに変える変異で red) binary .asdf を使う試験と例 (`test_io_round_trip` / `test_provenance` / `provenance_check` / `bake_assets`) は `required-features = ["asdf"]`、他の試験の .asdf の部分 (RepeatCells / 退化入力 / stored variant の encoder 比較) は `asdf` の cfg の後ろ (`--no-default-features` でも試験が build できる)
- preflight: `docs/oracle-status.md` と `docs/wiring-status.md` の生成器に `--check` を足し (生成した表を commit 済の版と比べ、違えば差分を出して exit 1、何も書かない)、preflight はこの形で呼ぶ これまでは生成して書くだけで exit 0 だったので、試験を足して表を再生成し忘れた commit も build なしの事前検査を通り、表を比べる workflow (Oracle Status / Wiring Status) で初めて止まっていた 試験は `scripts/test_gen_status.py` (古い表は exit 1 で書き換えない・無い表は作らない・一致は書かない・`--check` なしは書く)
- 依存: alice-zip を 0.12 に (展開の上限が必須になった版、この crate は Law の識別子の hasher だけを使い展開を呼ばない) alice-zip の識別子は動かず、同じ main の alice-det-math は関数を足しただけで `SEMANTICS_ID` が同じ bits なので、この crate の識別子も動かない
- CI (Unreal): 1 台の Windows runner が UE の版ごとに約 50 分ずつ直列に build するので、ci/ の push は変更が版に依存する経路 (plugin / C header / HLSL か USF の text を作る src の全 file / Unreal corpus の example / この workflow、`.github/unreal-engines-both.txt`) に触る時だけ全版、それ以外は最新の版だけを build する main への取り込み後と週次 (新設の schedule) は常に全版 選び方は `scripts/unreal_engines.py` (試験 `scripts/test_unreal_engines.py`、根の一覧が空・不正なら失敗) HLSL を作る file の一覧は `scripts/hlsl_emitters.py` が src から検出して照合し、一覧に無い emitter と検出 0 件で失敗する (試験 `scripts/test_hlsl_emitters.py`) 弱まる点: HLSL を作らない変更が古い版だけを壊す場合は ci/ では見えず、取り込み後の main か週次の run で検出する Unreal workflow の発火条件も job の実際の入力に絞った (`tests/**` / `benches/**` / `examples/**` → `tests/common/corpus.rs` / `examples/unreal_corpus_oracle.rs` / `examples/support/**`)
- CI: 共有の `scripts/lock_sources_check.py` と試験を ALICE-Edge と同じ新しい bytes にした 追跡している全ての Cargo.lock の間で git から取る alice-* の source が同じかも見る
- **Breaking** `SDF_SEMANTICS_ID` が `dca9b092…` になり、`PREVIOUS_SDF_SEMANTICS_IDS` は空 (`d2d2f0df…` / `72277bd6…` / `0f6ffc20…` / `0f6c58d0…` / `ad04549c…` はどれも `Mismatch`) heightmap displacement の面の境目の法則を変えたため (下の Fixed) 既存の golden の行 `heightmap_displacement` の bits が動いた 違うのは面の境目から主成分の 1/16 以内の点の heightmap の値だけで、他の行は同じ bits (`tests/sdf_semantics_id.rs` が今の表から足した行を除き heightmap の行を旧 hash に戻すと各旧 id に畳めることを示す) 旧 id を刻んだ保存物は `Mismatch` として読まれる 利用側: alice-sdf の識別子を pin する crate (識別子の表に `alice-sdf` の値を持つもの、書き出しの主の識別子に使うもの) は lock を上げる時に pin を更新する
- **Breaking** `GpuError::NodeDataTooLarge { bytes, limit }`: 木の node data が device の storage binding の上限 (wgpu `max_storage_buffer_binding_size`、Metal `max_buffer_length`) を超える時、buffer や pipeline を作る前にこの error を返す (`GpuEvaluator` の全 constructor、volume bake、GPU marching cubes)
- GPU volume bake (`gpu_bake_volume` / `gpu_bake_volume_with_normals`)・GPU marching cubes (`gpu_marching_cubes`)・`GpuEvaluator::new_async` は木のデータ (loft・section stack・高さ map・格子・多角形) を node data buffer から読む 実行時の index で定数配列を読む形をやめたので、配列全体を読むたびに写す driver で大きな木が遅い・pipeline が作れない経路がなくなった marching cubes は SDF を評価する 2 つの pass (格子と頂点) で自分の binding の次の番号 (3 と 5) に buffer を置く `GpuEvaluator::from_shader_async` は node data のある shader を受け付ける (従来は Err) `WgslShader::to_volume_shader` と `mesh::gpu_mc_shaders` の格子・頂点の shader は node data のある shader に buffer の宣言を持つ (node data の無い shader の text は変わらない) 書き出す text (`WgslShader::transpile`、FFI、`InstancedSdf::to_instanced_wgsl`、`MslShader::transpile`) は従来どおり自己完結 CI の lavapipe の job が `tests/test_node_data_pipelines.rs` (GPU と CPU の突合 7 本) と node data の単体試験 (5 本以上で通る) を走らせる
- `SDF_SEMANTICS_ID` を `72277bd6…` から `d2d2f0df…` にした (golden の表に SmoothBlend の 9 行を足しただけで、既存の行の bits は同じ `72277bd6…` は `PREVIOUS_SDF_SEMANTICS_IDS` に入れ、その表から足した行を除くと元の pin に戻ることを `tests/sdf_semantics_id.rs` が確かめる)
- 出典の表記: `THIRD-PARTY-NOTICES.md` を「自前の実装 (原理 "Don't send data, send the law" = ALICE-Zip の手続き的な法則から発展)、同じ方法は Inigo Quilez の記事・hg_sdf・Perlin の "Improving Noise" でも知られる」に書き換え、doc comment の "Based on …" を "Method also known from …" に統一 (src の該当箇所すべてと docs・tests・VRChat の shader の comment) `src/` に第三者のコードが無いことを file ごとに確かめた結果を notice に記載 (hg_sdf の関数の呼び出し 0 件、Perlin の参照実装の permutation 表 0 件) code の変更なし
- CI: lavapipe の module 配列の chunk 試験 (`tests/test_module_array_chunks.rs`、llvmpipe で約 16 分) は shader の生成器と GPU 評価 (`src/compiled/**`)・その試験と補助・`Cargo.lock` が変わった時だけ走らせ、週 1 回 (schedule) はこの lavapipe の job (gpu-parity) だけを走らせ、他の job は走らせない
- `asp_bridge`: git の main の libasp は `AspPacket::to_bytes` (FlatBuffers) で I-packet の region を運ぶので、その経路でも scene が届く 試験 `flatbuffers_wire_format_drops_the_scene` (運ばれない制約を固定していた) を、FlatBuffers の bytes から読み戻した packet が送った scene と同じ場を返すことを見る `i_packet_survives_the_flatbuffers_wire_format` に替え、module の doc の transport の説明を直した
- 定数の幅で切る `chunks_exact(N)` / `chunks_exact_mut(N)` を `as_chunks::<N>()` / `as_chunks_mut::<N>()` に替えた (src・試験・example、MSRV 1.88 で clippy の `chunks_exact_to_as_chunks` が有効になる) 端数を読む 3 か所 (BVH の 8 三角形の束、Alembic の 2 つの hash) は tuple の 2 つ目を使う 走査の順と端数の扱いは同じで、出力の bits は変わらない
- MSRV を 1.87 から 1.88 に上げた (`rust-version`、CI の `msrv` job、preflight、README) git の main から引く libasp (feature `asp`) が 1.88 を宣言する (その alice-sync と alice-identity が要る) `msrv` job は `--features asp` も check する
- 依存: `libasp` (feature `asp`) を crates.io の 1.0 から git の main (1) に替え、alice-cache の lock を main (alice-crypto を git の main から引く版) に進めた これで alice-* と libasp はすべて git から来る CI (package integrity の job と preflight): 追跡する Cargo.lock の alice-* と libasp が、この repository 自身の package か git から来るものだけで、alice-det-math が高々 1 つであることを `scripts/lock_sources_check.py` (試験 `scripts/test_lock_sources_check.py`、比較 0 件は exit 2) で検査する `deny.toml` の `allow-git` に Physics / Codec / Cache / Crypto / Streaming-Protocol を足した
- CI (GPU parity lavapipe): runner を `ubuntu-latest` から `ubuntu-24.04` に固定した `ubuntu-latest` が 26.04 に移り、その mesa の lavapipe が GLSL の実行 parity で SIGSEGV になる bit 一致を見る lane は runner の版を固定し、26.04 は確かめてから移す
- CI (共有の写し): `.github/actions/alice-siblings/action.yml` を足した (`scripts/test_alice_siblings_check.py` がこの action を読む、ALICE-Analytics の bytes と同じ)
- CI (ALICE-Law G11 (c)): `.github/shared-files-pin` と `.github/g11-table-pin` を ALICE-Law 99dd3df4 に上げ、共有の写し (`scripts/release_baseline.py` と試験、`scripts/test_id_move_check.py`) をその版が計画した bytes にした README の ALICE-Law の節をその版で生成し直した
- CI (ALICE-Law G11 (c)): `.github/shared-files-pin` と `.github/g11-table-pin` を ALICE-Law 5c33e32e (package_integrity と試験の目標を新しい bytes に付け替え、package_git_patches からこの repo を外した表) に上げ、README の ALICE-Law の節をその版で生成し直した
- CI (package integrity): 公開される .crate の検査を共有の `scripts/package_integrity.py` (と試験、`scripts/alice_siblings_check.py` / `scripts/id_move_check.py` とそれぞれの試験) に置き換え、`scripts/package_git_patches.py` と試験を外した 旧検査は `branch` で取る git 依存に lock の commit の patch を当てられず、展開した crate が `alice-physics` を main の新しい commit から解決していた
- **Breaking** (識別子): `SDF_SEMANTICS_ID` は `alice-det-math` 全体の識別子でなく、この crate が呼ぶ 37 関数 (`DET_MATH_FUNCTIONS`) の識別子 (`DET_MATH_PINS`、`alice_det_math::assert_function_pins` で compile 時に照合) を `det-math <関数>` の名前で golden の表と 2 つの規則と一緒に畳む `0f6c58d0…` から `0f6ffc20…` に 距離の golden の表は 1 行も動いていない (`tests/test_det_golden.rs`) ので、`0f6c58d0…` は `PREVIOUS_SDF_SEMANTICS_IDS` に入れ (先頭、`ad04549c…` の前)、`tests/sdf_semantics_id.rs` が golden と規則の項にその版の det-math 全体の項を足して畳み戻す `SDF_SEMANTICS_BY_DET_MATH` は det-math 全体を畳んでいた世代の表として残す **Breaking**: その表を引く `sdf_semantics_id_for` は外した (この build は表を引かない) `DET_MATH_FUNCTIONS` / `DET_MATH_PINS` を crate の root から出す
- 依存: `alice-det-math` を `branch = "main"` (0.6.1、Cargo.lock は 8c4c9132) で取る `alice-det-math` 自身の識別子 (`alice_sdf::SEMANTICS_ID` として再 export) は `a2a11b9b…` から `6fc214e9…` に (`tests/test_det_golden.rs` の pin を書き換えた) `alice-zip` と (feature `physics` の) `alice-physics` も `branch = "main"` (Cargo.lock は ad06e53c と 30c9d462、alice-physics は関数ごとの pin に移った版で `PHYSICS_SEMANTICS_ID` は `c82742de…`) で取り、Cargo.lock の `alice-det-math` は 1 つ
- 依存: feature `codec` の `alice-codec` と feature `sdf-cache` の `alice-cache` を crates.io から git の `branch = "main"` に移した (`alice-codec` は 0.1 → 0.2、Cargo.lock は 3fdfd712 と 8f7855fb) Cargo.lock の alice-* に crates.io のものは無い 連携の試験 (`codec_bridge` / `cache_bridge`) は変わらず通る
- CI (ALICE-Law G11 (c)): `.github/shared-files-pin` と `.github/g11-table-pin` を ALICE-Law 5b19cf68 に上げた その版の表で目標が決まっている共有の写し 9 本 (`scripts/package_git_patches.py` と試験、`scripts/id_move_check.py` と試験、`scripts/release_baseline.py` と試験、`scripts/semver_gate.py` と試験、`scripts/test_libm_dependency_guard.py`) を目標の bytes にした `package_git_patches.py` は `rev` の無い git 依存 (`branch`) を Cargo.lock が解決した commit で patch する 共有の写しは 50 件で指摘 0、README の ALICE-Law の節はその版で生成し直した
- `GpuEvaluator::from_shader` の説明: `WgslShader::transpile` (Hardcoded) の shader は木のデータ配列 (loft・stack・高さ map・格子) を module の定数に持ち、定数配列を実行時の index で読むたびに配列全体を写す driver では大きな配列が遅いか pipeline が作れない (300 × 300 の高さ map が NVIDIA の Vulkan driver で作れない) `GpuEvaluator::new` は従来どおりデータを node data buffer に置く (挙動の変更なし、大きな木が buffer に行き、データの無い木は buffer を持たず、Hardcoded の shader は text にデータを持つことを単体試験で固定) `tests/test_glsl_array_form.rs` の const と変数の配列の比較は loft(2, 4) で行い、const の形の pipeline 作成・初回の dispatch・1024 点の dispatch をそれぞれの上限 (60 / 180 / 60 s) で測って表示する (loft(3, 6) は llvmpipe で 300 s を超えた)
- `GpuEvaluator::from_shader` の説明: `WgslShader::transpile` (Hardcoded) の shader は木のデータ配列 (loft・stack・高さ map・格子) を module の定数に持ち、定数配列を実行時の index で読むたびに配列全体を写す driver では大きな配列が遅いか pipeline が作れない (300 × 300 の高さ map が NVIDIA の Vulkan driver で作れない) `GpuEvaluator::new` は従来どおりデータを node data buffer に置く (挙動の変更なし、大きな木が buffer に行き、データの無い木は buffer を持たず、Hardcoded の shader は text にデータを持つことを単体試験で固定) `tests/test_glsl_array_form.rs` の const と変数の配列の比較は、const の形の pipeline 作成・初回の dispatch・1024 点の dispatch をそれぞれの上限 (60 / 180 / 60 s) で測って表示する llvmpipe は const の形を初回の dispatch で compile し、配列の数で時間が跳ぶ (配列 2 本の section stack で 0.15 s、12 本の loft(2, 4) は 890 s で終わらない) ので、Linux の GPU レーンは section stack で比べ、loft(2, 4) は pipeline 作成時に compile する macOS レーン (wgpu の Metal) で比べる (他では ignore、macOS の step は走った件数 0 で失敗)
- `GpuEvaluator::new` / `WgslShader::transpile_with_node_data` / `WgslShader::transpile_with_rest_point` の `sdf_eval` は、最上位の和集合の被演算子を外接球で省く形になった GPU 上の値は通常の shader と bit で同じ (試験 `the_viewer_shader_skips_on_the_gpu_and_keeps_the_plain_bits`)
- `SDF_SEMANTICS_ID` を `0f6ffc20…` から `72277bd6…` にした (関数ごとの det-math の pin で畳む形のまま、golden の表に loft の 4 行と section stack の 2 行が増えたため) 以前の行はすべて同じ bit なので、`0f6ffc20…` を `PREVIOUS_SDF_SEMANTICS_IDS` の先頭に入れて `VerifiedPrevious` で読む (試験 `the_0f6ffc20_rows_are_unchanged` が増えた行を除いた表を `0f6ffc20…` に畳み直す) `0f6c58d0…` / `ad04549c…` / 6e98f0be の試験も増えた行を除いて比べる heightmap の固定 file は今の識別子で書き直し、以前の版を `heightmap_stamped_0f6ffc20.png` に残した
- GPU 評価の node data buffer は長さの決まった storage 配列 (`array<f32, N>`) で宣言し、Metal engine (`msl`) も bind する `GpuEvaluator::new` は両 engine で node data を使う loft・stack のデータも buffer に入れるので、WGSL の配列 constructor の上限 (32767 要素) に当たらない buffer の読み出しは読み出しごとの範囲に clamp し (`GridWarp` などは node の範囲)、データから回数を読むループには出力時に確かめた定数の上限を付ける (値は範囲内で変わらない)
- CI: 検査器の `SDF_SEMANTICS_ID` の記述と Unreal の corpus oracle の生成物を新しい識別子と loft の行に合わせた

- CI: `scripts/scip_reach.py` は `#[serde(deserialize_with / serialize_with / with = "path")]` の文字列が名指す関数を、属性を囲む定義 (型・variant・field) から届くものとして数える (derive の展開は索引に参照を残さないため、その関数が L0 に見えていた) 解決できない path は失敗にする この辺は到達性の判定にだけ使い、呼び出しの graph (`reach_calls`) には入れない ので、`scripts/api_boundary_parsers.py` は型を名指すだけの関数が読み手に届くとは判定しない (読み込みは serde_json / bincode に bytes を渡す呼び出し側で数える) `GridWarp` は `Deserialize` を実装せず、`SdfNode::GridWarp` の `warp` が `transforms::grid_warp::deserialize_warp` で読む (型を使う code が手書きの読み手に届く経路を無くした、読み込みの検証は同じ) 試験 `scripts/test_scip_reach.py` (属性が名指す関数の到達・`with` の module・comment の中の属性・解決できない path・呼び出しの graph に入らないこと、変異 5 個で red)
- `SDF_SEMANTICS_ID` を `0f6c58d0…` にした (golden の表に grid warp と pose の行が増えたため) 以前の行はすべて同じ bit なので、`ad04549c…` を `PREVIOUS_SDF_SEMANTICS_IDS` に入れて `VerifiedPrevious` で読む (試験 `the_ad04549c_rows_are_unchanged` が増えた行を除いた表を `ad04549c…` に畳み直す、行の hash を 1 桁変える・増えた行を一覧から外すとそれぞれ red) 6e98f0be の試験は増えた行を除いて比べる
- CI (ALICE-Law G9 / G11): 識別子の移動の検査器 (`scripts/id_move_check.py` と試験) を共有の新しい bytes にし、新しく足した associated const を受けるようにした 他の共有の file も ALICE-Law 40973a8a の表が計画した bytes にし、shared-files と G11 の表の pin を上げた
- CI: self-hosted の Unreal / Unity の job が使う 1 回ごとの作業の dir と、log を置く dir を中立な名前 (`E:\ci-work\ue5-<run>`、`E:\ci-logs`) にした (`scripts/ci-log-retain.ps1` の使い方の例と試験の path も同じ) build の cache の dir も中立な名前 (`E:\ci-cache\target-sdf`) に移した (移した後の最初の run は cache 無しで build する)、`scripts/unreal-ue5-ci.ps1` と `docs/UNREAL_ENGINE.md` の手元の例も `E:\ci-work\ue5` に
- **破壊的変更:** 依存を alice-det-math 0.5.2 (2d01c63f、`sin` / `cos` の `|x| ≥ 2¹³` を `sin64` / `cos64` で求め、`powf` の負の底、`powf64` (fdlibm `e_pow`)、`hypot` の両方 subnormal の bit が変わり `erf` が加わった版) / alice-zip 19f6f2c1 / alice-physics (physics feature) b672ff2e に上げた `SDF_SEMANTICS_ID` は `6e98f0bed3f8691ca470ae2fe2c404c893856a3e3f6a9cda9d67528ae8074b37` から `ad04549c331ec33377ef1d4419c0c6756cef6a852520e470a53f642257da4938` に動いた (ALICE-Law G6) golden の表 (`tests/test_det_golden.rs`) に変更の境の窓を 4 行足した: twist した平面の `y` が `8128..8192` と `8192..8256`、半径 0 の無限円柱の正規数 64 点と subnormal 64 点 39507d1b と比べて動いたのは `twist_plane_from_2_13` と `infinite_cylinder_r0_subnormal` の 2 行だけで、既存の行は 1 つも動かない `PREVIOUS_SDF_SEMANTICS_IDS` は空にした この crate は利用者の座標で `sin_cos` / `hypot` を呼ぶ (twist / bend / noise / 円柱と円錐の族) ので、その点の距離は以前のどの世代とも bit が違う `6e98f0be…` / `151079595…` (7.0.0) / `85e08846…` / `135c407d…` を刻んだ data は読み込み時に拒まれる (`SemanticsMismatch` / `MeaningMismatch`、両方の識別子を示す) `6e98f0be…` の pin は `tests/sdf_semantics_id.rs` に凍結し、その識別子が拒まれる理由が上の 2 窓だけであることを試験する 各保存形式の試験は旧識別子を拒むことと、共有の判定 (`provenance::check` / `Stored::judge`) に旧識別子を渡すと `VerifiedPrevious` になることを確かめる 規則は `check_sdf_semantics_against` (crate 内、以前の識別子の一覧を引数に取る) の 1 か所に置き、`check_sdf_semantics` と読み込みの判定 (`sdf_load_verdict` / `stored_verdict`) はそれを呼ぶ crate 内の試験で一覧を与えて `VerifiedPrevious` への対応を確かめる `examples/bake_assets` の判定も `check_sdf_semantics` を呼び (規則の写しを持たない)、試験は 4 つの識別子でその判定と `check_sdf_semantics` が一致することを確かめる
- **破壊的変更:** 依存を alice-det-math 0.5.2 (39507d1b、clamp を G2 の順に揃えた版、crates.io の 0.5.1 から git の rev へ、`[patch.crates-io]` は外した) / alice-zip 8065587c / alice-physics (physics feature) を e09295ea に上げた Cargo.lock の alice-det-math は 1 つ `SDF_SEMANTICS_ID` は `151079595c1e8d8fc661909bac7ea0dde0ba5a8b3ef500019d01c6af64defb69` から `6e98f0bed3f8691ca470ae2fe2c404c893856a3e3f6a9cda9d67528ae8074b37` に動いた golden は 1 つも動かず (det-math の clamp はこの crate では `metric::smoothstep` の bound 0 と 1 からだけ届き、2 つの clamp が違う唯一の入力 `-0` も `t * t * (3 - 2 t)` で `+0` になる)、動いたのは fold の det-math の入力だけなので `151079595…` を `PREVIOUS_SDF_SEMANTICS_IDS` に入れた 7.0.0 が書いた file (識別子そのものを持つ形式) は `VerifiedPrevious` でその識別子 `151079595…` を返す 新しい値は toolchain の外で文書の手順から計算し、同じ計算が `151079595…` と `d44898f9…` を再現する
- CI (ALICE-Law G11): `.github/shared-files-pin` と `.github/g11-table-pin` を ALICE-Law 9cb423c9 に上げ、ALICE-Law の `scripts/g11_self_check.py` を pin の revision で wiring-guard job (ubuntu / macOS / Windows) と preflight で走らせる README の ALICE-Law の節を 9cb423c9 から作り直した 共有の写しの bytes は同じ
- 試験 `tests/test_g8_example_text.rs`: examples が書いた file を読み終えるまで一時 directory を保つ (一時 directory を drop で消すようにした変更の後、file の一覧を返した時点で directory が消え、読む時に NotFound になっていた)
- CI (ALICE-Law G11 (c)): ALICE-Law の pin (`.github/shared-files-pin`・`.github/g11-table-pin`) と README の block の版を `0e8c14ec` にし、`scripts/id_move_check.py` とその試験 (表の目標の bytes) を置いた
- **破壊的変更**: rust-version 1.85 → 1.87 (保存形式の意味の識別子に使う alice-zip が 1.87 を要求する) CI の MSRV の job と preflight も 1.87 で確かめる 1.87 で使える `const fn` と `is_multiple_of` への書き換え (clippy の `missing_const_for_fn` / `manual_is_multiple_of`、godot の `#[func]` は const にできないので理由付きの allow) は挙動を変えない
- 破壊的変更: `Stamp::tagged` を外した (stamp を受ける書き手はすべて意味の識別子を書くので、形式ごとの `Stamp::tagged_for` を使う)
- 破壊的変更: `provenance::read` / `from_bytes` は `Provenance` でなく `Stored` (形式・保存した 32 bytes・読んだ場所) を返し、`read_with_producer` / `from_bytes_with_producer` は `(Stored, Option<Provenance>)` を返す 判定は `Stored::judge` か `check` / `check_sdf` で行う 上の 7 形式の書き手が書く bytes は変わる (意味の識別子)
- Licence: `Apache-2.0` → `LicenseRef-Proprietary`
- `.github/dependabot.yml`、`CONTRIBUTING.md` を削除した
- Licence of the Unity integration (`unity-sdf-universe/`) and the VRChat package (`vrchat-package/`): ALICE Community License 1.1 → `LicenseRef-Proprietary` `LICENSE-COMMUNITY` is removed, `vrchat-package/LICENSE.md` holds the `LICENSE-Proprietary` text and `vrchat-package/package.json` declares `LicenseRef-Proprietary`
- Every manifest (Cargo.toml, package.json, pyproject.toml) declares `LicenseRef-Proprietary`; the npm packages (`npm/`, `bindings/threejs/`) are `private` Each package directory holds a byte-identical copy of `LICENSE-Proprietary` (`scripts/license_copy_check.py`); `scripts/license_check.py` fails on any other declared licence or on a `LICENSE-MIT` / `LICENSE-APACHE` / `LICENSE-COMMUNITY` file, and on 0 declarations read
- CI: `scripts/default_dependency_licenses.py` checks that every dependency of the default build has a licence the crate's declared licence takes, reading the declaration and the dependencies with `cargo metadata --locked`: a permissive declaration (`Apache-2.0`, `MIT`) takes permissive dependencies only, `LicenseRef-Proprietary` takes what `deny.toml` allows (its `allow` list, the crate's `[[licenses.exceptions]]`, `[[licenses.clarify]]`) or `LicenseRef-Proprietary`, another declaration fails; reaching nothing or a root without a licence is still exit 2 (before: permissive dependencies only, whatever the declaration)
- **破壊的変更** (feature `physics`): `alice-physics` を 4 系へ上げた 依存は git の commit (`4a05357053e6e1e362e5d6ef5c9031d1b0e8ad0d`) に pin し、版の要求は `4`
- **破壊的変更** (ALICE-Law G7 / G8): `LiveSdf` の participant の payload を version 3 にした SDF の意味の識別子の後に、modifier を進めた `alice-physics` の識別子 (`PHYSICS_SEMANTICS_ID`) を置く `check_state` / `read_state` はこの build の `PHYSICS_SEMANTICS_ID` でも `PREVIOUS_PHYSICS_SEMANTICS_IDS` のどれでもない識別子 (`alice-physics` の world snapshot の header と同じ規則) と、Physics の識別子を持たない version 2 の payload を拒む modifier の payload は `alice-physics` が書き識別子を持たないので、これまで別の Physics の算術で進めた状態を検出できなかった 試験 `tests/test_live_sdf_oracle.rs` (識別子の 32 byte をそれぞれ反転して拒む、以前の識別子は bit 一致で復元、world の復元でも拒む)
- ALICE-Law G7: `scripts/api_boundary.toml` の未決 (pending) が 0 件になった (`LiveSdf` の `check_state` / `read_state` を handshake に) `alice-law-conformance.toml` の G7 を pass に
- CI: package integrity job が git の rev に pin した依存を `[patch.crates-io]` (`scripts/package_git_patches.py` が Cargo.toml から作る `--config`、この job の中だけ) で解決して展開した crate を build し、解決した `Cargo.lock` の source が pin した rev であることを照合する (`scripts/package_git_patches.py verify`、試験 `scripts/test_package_git_patches.py`、ALICE-Physics と同じ file) pin した repository と rev の source を持つ package は pin 済み (`alice-physics` 4 の窓口が path で引く `alice-physics-core` も同じ source になる)、別の repository の同じ rev と同じ repository の別の rev は失敗 preflight にも試験を足した
- CI: `deny.toml` の license 例外を `alice-physics` と `alice-physics-core` (`alice-physics` 4 の本体) の `LicenseRef-Proprietary` にした
- `RustSource` (`compiled::rust`) の生成した Rust は先頭のコメントの塊に `// alice:semantics_id=<64 桁の 16 進>` (再現する意味の識別子、`provenance::from_bytes` が読む) を書く 出力の bytes が 1 行変わる (関数の中身と評価の結果は同じ)
- `unreal-plugin/Shaders/CorpusOracle/SdfCorpusOracle.usf` は先頭に意味の識別子の行を持つ (entry point を持つ全体の shader)
- ALICE-Law G3: GLSL / HLSL の出力は浮動小数の局所変数をすべて HLSL では `precise`、GLSL では `ALICE_PRECISE` 付きで宣言し、計算した値は一度その局所変数に入れてから返す・out 引数に渡す・比較する (if / while の条件の積和も局所変数に移す) 対象: `GlslShader` の `source` / `get_eval_function` / `to_compute_shader` / `to_vulkan_compute_shader` / `to_fragment_shader` / `to_unity_custom_function` / `export_unity_shader_graph`、`HlslShader` の `source` / `get_eval_function` / `to_compute_shader` / `to_unity_custom_function` / `export_unity_shader_graph` / `to_ue5_custom_node` / `export_ue5_material_function`、`texture::generate_shader` の HLSL と GLSL、`io::nanite::export_nanite_hlsl_material`、手書きの補助関数と `HASH_NOISE_GLSL` / `HASH_NOISE_HLSL` GLSL の `ALICE_PRECISE` は source の先頭の preprocessor の区画で GLSL 4.00 以上と GLSL ES 3.20 以上なら `precise`、それより古い版では空 `HASH_NOISE_GLSL` は区画を自分で持つので単独で貼っても compile できる 約束しないもの: `to_fragment_shader_full` / `render_pipeline::build_full_shader` の空・天気・照明の局所変数と `npr::shader_glue` / `npr::scene_composer` の出力は修飾せず、積和の融合は driver 次第のまま (決定論や bit 一致を謳っていない) render_pipeline は既定の GLSL ES 3.00 では `ALICE_PRECISE` も空で、`glsl_version` を 310 / 320 にすると SDF の部分は 320 で `precise` になるが、template の局所変数は修飾されないまま GLSL 3.30 と GLSL ES 3.00 を選んだ時も修飾は空 試験 `tests/test_shader_precise_temporaries.rs` が corpus の全 node・2 つの mode・上の全出力について、修飾の無い局所変数、計算した値を直接返す `return` や out 引数への代入、if / while の条件の積和、波括弧の無い if / else / loop の本体が宣言だけの形を探す (出力ごとに比較 0 件で失敗、新しい公開の出力が一覧に無ければ失敗、GLSL は glsl の GPU の step、HLSL は HLSL の値の step で走る) HLSL の値の試験の C++ の shim は `precise` を空として定義する (翻訳単位全体を `-ffp-contract=off` で compile している)
- CI (ALICE-Law G3): compiler が precise を読むことを出力で確かめる `tests/test_glsl_glslang_precise.rs` は corpus の全 node の GLSL の出力 (compute の入口で包んだ `source`、`to_compute_shader`、`to_vulkan_compute_shader`、`to_fragment_shader`) を glslang (16.6.0、SHA-256 で固定) で SPIR-V にし、加減算が読む乗算 (`FMul` / `VectorTimesScalar`) のすべてと、その加減算に `NoContraction` があることを確かめる (出力ごとに乗算と加減算の組 0 件で失敗、`ALICE_PRECISE` を空にした同じ unit には `NoContraction` が 1 つも無い) 版の区画: `HASH_NOISE_GLSL` は 450 と ES 3.20 で `NoContraction` を持ち、330 と ES 3.00 で compile できる `tests/test_hlsl_dxc_compile.rs` は HLSL の全出力 (各利用者の包み) と Nanite の material function の DXIL で、`fmul` / `fadd` / `fsub` のどれにも `fast` / `contract` / `reassoc` の印が無いこと (driver が融合できない、`fneg` などを経て加減算に届く乗算も含む) と `FMad` が無いことを確かめ、加減算が読む乗算の組を出力ごとに 1 件以上読む `precise` を外した同じ unit には出力ごとに印の付いた演算が有ることを確かめる (dxc 自身は別々の `fmul` と `fadd` から `FMad` を作らない、融合は driver が行う) `.github/workflows/hlsl-dxc.yml` は `ci/**` でも shader の text に関わる path が変わった時に走り、glslang の step を持つ (dxc の step が落ちても glslang も測る) (preflight は compiler の無い host で skip を明示) `scripts/unreal-abi-check.sh` は UE の corpus の生成物を消してから作り直し、0 件で失敗する (書かなくなった file は削除として出る)
- **Breaking** `io::export_alembic` は Alembic の Ogawa 形式で書く (Alembic 1.8 の並び: 16 byte の header と frozen byte、`u64` の group と data block、その上の AbcCoreOgawa の object / property の header、各 sample の前の 16 byte の digest (MurmurHash3 x64 128)、object / property の hash (SpookyHash V2)、time sampling、metadata の索引) static な PolyMesh の object `mesh` 1 つに `P` / `.faceIndices` / `.faceCounts` / `.selfBnds` と、設定に応じて頂点ごとの `N` / `uv` を置く (頂点の無い mesh では置かない) 面は Alembic と同じ時計回りで、mesh の三角形 `(a, b, c)` を `(a, c, b)` と書く 意味の識別子は archive の metadata の `alice:semantics_id=<64 hex>` で、`_ai_Application` と `_ai_DCC_FPS` (`AlembicConfig::fps`) を並べる 7.0.0 以前の `.abc` は `Ogawa` で始まるがこの crate 独自の並びで、Alembic の library と tool (Maya / Houdini / Blender / Nuke / Katana) では開けなかった (module doc と USAGE の互換の記述は誤り) `provenance::read` / `from_bytes` は Ogawa の archive の metadata から識別子を読み、他のプログラムが書いた識別子の無い archive は `Missing`、7.0.0 以前の並び・終わっていない archive・別の版・切れた archive・読めない値・2 つの値は `Unreadable` 移行: 7.0.0 以前の `.abc` は書き直す 試験: `tests/test_alembic_oracle.rs` が Alembic の library で読んだ値 (位置・面・法線・UV の bit、識別子) を mesh と比べ、同じ mesh を library 自身が書いた archive と object / property の hash、sample の digest (保存値と library の再計算) と property の定数の印まで一致することを確かめる frozen byte・header の版・sample の digest・property の header の bit・property の hash・object の hash・面の向き・SpookyHash の語の取り方・bounds の 0.0 と -0.0 の tie の取り方 (最小と最大)・頂点の無い mesh の bounds の初期値 (最小と最大)・頂点の無い mesh の N と uv の変異 14 件はすべて失敗する (tie は library と同じく頂点の順に厳密な比較で先のものを残す、それを見る 1 三角形の mesh を試験に置く 頂点の無い mesh は library と同じく bounds を空の箱 (最小が f64 の最大の有限値、最大がその負) で書き、N と uv を書かない、空の mesh も library が書いた archive と比べる) `tests/test_provenance.rs` (library が書いた識別子の無い fixture `alembic_foreign.abc` は `Missing`)、hash の単体試験は library の値と比べる `skills/implicit-cad/scripts/export.sh` の存在しない feature (`alembic` / `fbx` / `usd`) の記述を消した
- CI: `scripts/scip_index.sh` が本 crate の索引を 3 つ目として `aarch64-apple-darwin` (native と同じ feature) でも作り、`scripts/scip_reach.py` は 3 つの索引 (`CRATE_INDEXES`) の定義を合わせて数える native の索引は `x86_64-unknown-linux-gnu` 固定なので、`cfg(target_os = "macos")` の module を足すとその pub item は索引に無いと扱われ、到達を検査できない (現在の main にそうした module は無く、macOS の索引は native と同じ件数) rust-analyzer は cfg を指定した target で評価するだけで build しないので、Linux の CI でも macOS の索引を作れる (macOS 限定の module を加えた tree で、target の std の有無にかかわらず Linux と macOS が同じ索引を作ることを実測) macOS の索引が `src/` の pub item を 1 件も定義しなければ失敗する この条件は macOS の索引が native と同じ間は自明に満たされ、macOS 限定の module が索引に入ることは試験の fixture が示す 索引ごとの文書数と定義数を `compared:` の行に出す `scripts/scip_index.sh --configs-only` は rust-analyzer の設定だけを書いて止まる (試験 `scripts/test_scip_reach.py` が target と feature を確かめる)
- CI (ALICE-Law G7 / G8): `scripts/api_boundary_parsers.py` と `scripts/provenance_writers.py --index` は呼び出しの graph を native と wasm の索引だけから作っていたので、macOS でだけ compile される入口と書き手を辿っていなかった どちらも `scripts/scip_reach.py` の `crate_index_paths` (native / wasm32 / macOS の 3 つ、欠けているか空なら失敗) から読む 現在の main では件数は変わらない (G7: 714 entries、0 problems / G8: 64 writers、85 entries reach a write sink)
- CI: `scripts/scip_reach.py` は wasm の索引も `src/` の pub item を 1 件も定義しなければ失敗する これまで wasm の索引の空は `scripts/scip_index.sh` の空 file の検査でしか止まらず、`src/wasm.rs` などの wasm32 限定の code が索引に無いまま比較が通りえた `scripts/test_scip_reach.py` の fixture は wasm の索引を空で作っていたので、各文書を native / wasm / macOS の 3 つの索引に入れる形に改めた
- **Breaking** `examples/bake_assets` (ALICE-Law G8): `law.bytecode` を `ASDFBC02` にし、magic の後に意味の識別子 32 byte を置く (以降の配置は `ASDFBC01` と同じ) `manifest.json` は top-level に `alice:semantics_id` を持ち、manifest の `format` は `alice-sdf-bake/2` `verify` は両方の識別子を確かめ、この crate のものと再現する以前の識別子だけを受け、別の識別子・識別子の無い `ASDFBC01`・識別子の無い manifest を拒む (別の識別子は両方を名指す) 書き手と読み手は `examples/bake_assets/stored.rs` にまとめ、試験 `tests/test_bake_stored_forms.rs` (識別子の読み戻しを module の読み手を使わずに確かめる、以前の識別子は `VerifiedPrevious`、識別子を比べない・識別子を書かない・`ASDFBC01` を受けるの変異 3 件は失敗する) `scripts/bake_teeth.sh` に `bytecode-id` / `bytecode-unpinned` / `manifest-id` を足し、6 通りすべてで `verify` が狙った検査で失敗することを確かめた 移行: 以前の bake の出力は `verify` を通らないので bake し直す
- ALICE-Law G3: feature `msl` を有効にした macOS では `GpuEvaluator` (`new` / `from_shader` / `from_wgsl` / `new_dynamic` と async 版、`eval_batch` / `eval_batch_pooled` / `eval_batch_full` / `update_params`) が WGSL の kernel を wgpu でなく `MslShader` の MSL (`#pragma METAL fp contract(off)`) として `MslShader::REQUIRED_COMPILE_OPTIONS` (fast math off) で Metal に compile して実行する wgpu 24 は Metal の既定 (fast math on) で compile し変更の手段が無く、`a * b + c` が 1 回の丸めになり (2 回なら 0 の入力で 2^-24)、零の符号も落ちていた 試験 `tests/test_gpu_fma_contraction.rs` が 3 形の 2 回丸めの値と零の符号を確かめる (Metal の無い環境と wgpu の経路では既知の残りとして ignore) CI の macOS の test job と preflight が `ALICE_SDF_REQUIRE_METAL=1` で Metal の device の上で走らせ、device が無い時と走った件数 0 で失敗する GPU と CPU の差の最大は GPU の parity 試験 57 件で 8.144e-5 (blobby_cross) から 6.218e-7 になった 公開 API と `GpuError` は変えない (Metal の device が無い時も `GpuError::NoAdapter`) `from_glsl_compute`、GPU の marching cubes と volume bake は引き続き wgpu を通る 依存 `metal` は `scripts/api_boundary.toml` の `[not_parser_crates]` に分類する (受け取る bytes はこの crate が naga で作る MSL の text だけで、library は `new_library_with_source` でのみ作る) `tests/test_metal_library_from_source_only.rs` は `src/` に data / file / URL から library を作る呼び出し・default library・binary archive が現れるか、`new_library_with_source` が無くなると失敗し、macOS では lock した `metal` の `Device` の library と binary archive を作る method と selector を数え上げて、一覧に無いものがあるか、default library・data・dynamic library・binary archive のどれかが数え上げに無いか、method と selector がそれぞれ 7 件未満なら失敗する `scripts/integration-baseline.txt` の新しい行 `target-only: macos.scip src/compiled/wgsl/gpu_metal.rs` により、`scripts/scip_reach.py --check-baseline` は Metal backend の pub item 11 件がすべて macOS の索引に定義され、他の索引には無いことを確かめる (file が無い・pub item が 0 件・索引名が誤りの時も失敗し、`--write-baseline` はこの行を残す)
- **Breaking** ALICE-Law G8: Nanite の書き出しが意味の識別子を書く `.nanite` を版 4 にし、32 byte の header の直後に識別子 32 byte を置く (以降は版 3 と同じ配置、この 32 byte を飛ばせば版 3 と同じに読める) JSON manifest (`export_nanite_json`) は top-level の `"alice:semantics_id"`、HLSL の material (`export_nanite_hlsl_material`、feature `hlsl`) は先頭のコメントの塊に `// alice:semantics_id=<64 hex>` を書く `export_nanite_with_provenance` / `export_nanite_json_with_provenance` / `export_nanite_hlsl_material_with_provenance` は呼び出し側の識別子を書く `provenance::read` は `.nanite` (版 1-3 は識別子なし、知らない版と切れた header は読めない) と `//` で始まる shader text の先頭のコメントの塊を読む docs/UNREAL_ENGINE.md の material の例を実際の引数 (SDF の木と書き出し先) に直した 試験: `tests/test_provenance.rs` (書き出し 4 本の読み戻しと呼び出し側の識別子、版 1-3 / 知らない版 / 切れた header、shader text の識別子なし・値の誤り・2 つの値・コメントの塊の外の key)、`tests/test_io_format_oracle.rs` と `tests/test_lod_nanite_meshlet_oracle.rs` は版 4 の配置に合わせた ci.yml と preflight に feature hlsl の material の試験を足した (1 件未満で fail)
- **Breaking** ALICE-Law G8: shader の全体の文字列が意味の識別子を書き、shader を compile する 4 つの読み手が確かめる 書き手: WGSL (`to_compute_shader` / `to_compute_shader_with_normals` / `to_volume_shader`)、GLSL (`to_compute_shader` / `to_vulkan_compute_shader` / `to_fragment_shader` / `render_pipeline::build_full_shader`、`to_fragment_shader_full` は後者を経由)、HLSL (`to_compute_shader`)、MSL (`MslShader::source`) は先頭のコメントの塊に `// alice:semantics_id=<64 hex>` を書く GLSL は `#version` の次の行に書く (GLSL ES は `#version` の前にコメントも空行も受けない: glslang 16.6.0 は `#version: statement must appear first in es-profile shader; before comments or newlines` で拒否する、ES の tag 付き文字列は glslang で compile を確認) host の file に貼る断片 (`source` / `transpile_material` / `to_ue5_custom_node` / `to_unity_custom_function` / `export_unity_shader_graph` / `export_ue5_material_function` ほか) には書かない 読み手: `GpuEvaluator::from_wgsl` / `from_wgsl_async` / `from_glsl_compute` と `MslShader::from_wgsl` は `Checked<Self>` を返す (この crate の文字列は `Current`、key の無い文字列は `Unpinned`) device を要求する前に、別の識別子を `SemanticsMismatch`、壊れた識別子・2 つの値・コメントの塊の外の key を `InvalidFormat` で断る `*_pinned` (`from_wgsl_pinned` / `from_wgsl_async_pinned` / `from_glsl_compute_pinned` / `MslShader::from_wgsl_pinned`) は `Unpinned` も断る `GpuError` と `MslError` に `SemanticsMismatch` / `Unpinned` / `InvalidFormat` を足した MSL は元の WGSL の識別子を引き継ぐ (識別子の無い WGSL からの MSL には書かない) `provenance::from_bytes` は GLSL の version 行で始まる文字列を shader text として version 行の後の塊から読み (先頭の `#` 行に OBJ の形の key を持つ OBJ は従来どおり OBJ)、コメントの塊の外の key を unreadable にする (以前は無視して識別子なしと読んだ) 同じ bytes に対して from_bytes と 4 つの読み手は同じ判定を返す (unit test `from_bytes_and_the_shader_readers_agree_on_glsl_like_text`) 移行: `GpuEvaluator::from_wgsl(src)?` は `GpuEvaluator::from_wgsl(src)?.into_parts().0` (識別子の状態も使うなら `into_parts()` の 2 番目)、この crate の文字列だけを受けるなら `GpuEvaluator::from_wgsl_pinned(src)?`、他の 3 つの読み手も同じ 試験: `tests/test_shader_text_provenance.rs` (全体の書き手、読み手の判定、OBJ の comment を GLSL と取り違えないこと、Nanite の形、文字列を返す公開関数の分類)、`tests/test_glsl_glslang_precise.rs` (ES と desktop の tag 付き文字列を glslang で compile、`#version` の前の tag や文は拒否)、unit test `verdict_runs_before_any_device_request` (断る文字列は engine の build を 1 つも始めない)
- ALICE-Law G8: `InstancedSdf::to_instanced_wgsl` (`@compute` を持つ全体の WGSL)、`BlinkScriptShader::to_kernel` (Nuke の BlinkScript node にそのまま入れる kernel) と `SceneShaderBuilder::build` / `try_build` (graphics API に渡す NPR の shader) と `mesh::gpu_mc_shaders` の公開 5 本 (`generate_sdf_grid_shader` / `generate_classify_shader` / `generate_vertex_shader` / `generate_prefix_sum_scan_shader` / `generate_prefix_sum_propagate_shader`、GPU marching cubes の compute shader、Pass 1 と Pass 3 は SDF の `sdf_eval` を含む) と crate 内の 2 本 (Pass 2b / Pass 4) も先頭のコメントの塊に `// alice:semantics_id=<64 hex>` を書く (GLSL は `#version` の次の行) 識別子の読み手は保存形式を厳密に読む: 値は小文字の 16 進 64 桁で、その後は text の終わりか英数字と `_` 以外の文字 (binary FBX は文字列 property の終わり) 大文字の 16 進・65 桁目・桁の後に続く文字・64 桁に足りない値は、識別子の無いものとしてでなく読めないもの (`ProvenanceError::Unreadable`) として断る この crate の書き手は小文字の 64 桁だけを書くので、この crate が書いた file の読み戻しは変わらない 試験: `tests/test_shader_text_provenance.rs` が文字列を返す公開関数の分類 (WHOLE / FRAGMENT) を出力だけから決める (entry point を持つ出力は WHOLE で識別子を持つ、持たない出力は FRAGMENT、全体の text を識別子なしで返す第 3 の分類は置かない)、`whole_gpu_mc_shaders_carry_the_identifier` が GPU marching cubes の 5 本の識別子と naga の parse を確かめる、`tests/test_provenance.rs` が上の 4 通りの値を OBJ / shader text / ASCII STL / ASCII FBX / binary FBX で確かめる CI と preflight の shader text の step は feature に `blinkscript,texture-fit` を足し、走った試験が 14 件未満なら失敗する
- **Breaking** ALICE-Law G8: UE5 と Unity の mesh の書き出しが意味の識別子を書く binary (`export_ue5_mesh_binary` の `ALUE`、`export_unity_mesh_binary` の `ALMB`) を版 2 にし、16 byte の header の直後に識別子 32 byte を置く (以降は版 1 と同じ配置、この 32 byte を飛ばせば版 1 と同じに読める) JSON (`export_ue5_mesh` / `export_ue5_mesh_with_lods` / `export_unity_mesh`) は mesh の object と並べて top-level に `"alice:semantics_id"` を書く (mesh の object の中身と JSON の version は変わらない) 各書き出しに呼び出し側の識別子を書く `*_with_provenance` を足した FFI の `alice_sdf_export_ue5` / `alice_sdf_export_ue5_binary` / `alice_sdf_export_unity` / `alice_sdf_export_unity_binary` と Python の `export_ue5` / `export_unity` は既定の書き出しを通るので識別子を書く `provenance::read` は `ALUE` / `ALMB` を読む (版 1 は識別子なし、知らない版と切れた header は読めない) 試験: `tests/test_provenance.rs` (書き出し 5 本の読み戻しと呼び出し側の識別子、版 1 / 知らない版 / 切れた header)、`src/io/ue5_asset.rs` と `src/io/unity_mesh.rs` の unit test は版 2 の配置に合わせた
- **Breaking** ALICE-Law G8: texture fit の結果を意味の識別子付きで保存する `texture::save_texture_fit` / `save_texture_fit_with_provenance` と、識別子を確かめて読む `texture::load_texture_fit` (識別子の無い文書は `IoError::Unpinned`) / `load_texture_fit_unverified` (`Unpinned` として読む) を足す 文書は `TextureFitResult` の field に `"format": 1` と `"alice:semantics_id"` を並べた JSON で、`provenance::read` も識別子を読み戻す fit の値は noise の法則の下で計算した値なので (1.14.0 より前の fit は sin の hash で作られ作り直しが要る)、識別子なしの読み込みを既定にしない `TextureFitResult` / `FittedOctave` から serde の `Serialize` / `Deserialize` を外す (識別子を確かめずに読み書きできる経路を残さない) `TextureFitResult` / `FittedOctave` に `PartialEq` を足す CLI の `texture-fit --output` は `save_texture_fit` で書く (以前は serde_json で識別子なしに書いていた) 試験 `tests/test_texture_fit_oracle.rs` (識別子の読み戻し、bit 一致、以前に公開した識別子は `VerifiedPrevious`、他の識別子・識別子なし・片方だけ・未知の format の拒否、一時 file は process ごとの directory)
- **Breaking** ALICE-Law G8: `LiveSdf` の snapshot の payload を版 2 にし、版の直後に意味の識別子 (`SDF_SEMANTICS_ID`、32 byte) を置く `check_state` は識別子を `check_sdf_semantics` で判定し、この build の識別子と `PREVIOUS_SDF_SEMANTICS_IDS` を受け、それ以外と識別子を持たない版 1 を `StateError::InvalidValue` で拒む `read_state` も同じ decode を通るので、確かめていない識別子の状態は読まない modifier の payload (alice-physics が書く) は Physics の算術の識別子を持たないので、別の Physics の算術で計算した modifier の状態はまだ確かめない (`check_state` / `read_state` は G8 の pending に残す) 版 1 の payload (この変更より前の `LiveSdf` が書いた world の snapshot) はこの版では復元できない 試験 `tests/test_live_sdf_oracle.rs` (payload の配置、識別子の 32 byte のどれを変えても拒むこと、`read_state` も識別子の違う payload を適用せず panic すること、版 1 を拒むこと、以前の識別子で bit 一致に復元すること、world の `restore_world` が識別子の違う形を `ParticipantState` で拒み形を変えないこと)
- ALICE-Law G8: `io::export_alembic` は archive の metadata (2 番目の data node の JSON) に意味の識別子 `"alice:semantics_id":"<64 hex>"` を書く 識別子を指定する `io::export_alembic_with_provenance` を足し、`provenance::read` / `from_bytes` が Ogawa の node をたどって metadata の識別子を読み戻す (識別子の無い archive は `Missing`、途中で切れた archive・64 桁の hex でない識別子・2 つの識別子・metadata の位置に別の種類の node は `Unreadable`) `io::save` は拡張子で `save_asdf` / `save_asdf_json` に振り分けるだけで、どちらも識別子を書くので書き出し関数の未対応の一覧から外す (`scripts/provenance-not-writers.txt` に委譲として載せ、両方の拡張子を試験 `io_save_stores_the_identifier_for_both_extensions` で確かめる)
- **Breaking** ALICE-Law G8: mesh の importer (`import_stl` / `import_obj` / `import_ply` / `import_fbx` / `import_fbx_full` / `import_glb` / `import_glb_bytes` / `import_usda`) は `Checked<Mesh>` (FBX full と USDA は `Checked<ImportedFbx>` / `Checked<ImportedUsda>`) を返す 書き手が置く意味の識別子を同じ bytes から読み、この crate のファイルは `Current` (再現する以前の識別子は `VerifiedPrevious`)、識別子の無いファイル (他のプログラムのもの) は読んで `Unpinned` とし、別の SDF の算術の識別子を持つファイルは `IoError::SemanticsMismatch` で拒む 識別子の key (binary STL ではこの crate の header の magic) があるのに値が読めない時は `IoError::InvalidFormat` (この crate の binary STL header で知らない版、または版 2 で予約 byte が 0 でないものも、`provenance::read` は識別子の無いものとせず拒む) 識別子の無いファイルも拒む `*_pinned` (`import_stl_pinned` など 8 個) を足した Python の `import_glb` / `import_glb_bytes` は `(vertices, indices, status)` を返す `IoError::Unpinned` の文言は importer にも当てはまる形にした `Mesh` / `Vertex` / `Triangle` / `Aabb` は `Deserialize` を残す (型の field の並びで、保存形式の読み手ではない、crate の中の素の serde の読み込みは library の clippy 設定が禁止する)
- **Breaking** ALICE-Law G8: 画像の読み手が意味の識別子を確かめる `Heightmap::from_image` / `from_image_bytes` と `texture::fit_texture` は `Checked` を返し、画素を decode する前に同じ bytes から識別子を読む PNG は `tEXt` chunk (keyword `alice:semantics_id`、値は 64 桁の hex、chunk の CRC を照合)、JPEG は SOS より前の comment segment `alice:semantics_id=<hex>` 識別子の無い画像 (描画ツールのもの) は読んで `Unpinned`、この crate の識別子は `Current`、再現する以前の識別子は `VerifiedPrevious`、別の識別子は `IoError::SemanticsMismatch` (両方を名指す) で拒む 値が不正・key の chunk が 2 つ・`zTXt` / `iTXt` に key・chunk や segment が file の末尾を越える・`IEND` や SOS の前で終わる画像は `IoError::InvalidFormat` (識別子の無い画像としては読まない) 識別子の無い画像を拒む `Heightmap::from_image_pinned` / `from_image_bytes_pinned` / `texture::fit_texture_pinned` を足した 新しい書き手 `Heightmap::to_png` / `to_png_with_provenance` は 16 bit grey の PNG を書き、識別子の `tEXt` chunk を画素の前に置く (高さ `h` は `round(h · 65535 / height_scale)` を 0..=65535 に丸める) 読み手は 16 bit の画像を `p · height_scale / 65535` で読む (8 bit は従来どおり `p · height_scale / 255`、これまでは 16 bit も 8 bit に落としていた) 移行: `Heightmap::from_image(_bytes)` の error は `std::io::Error` から `IoError` に、`fit_texture` の error は `String` から `texture::TextureFitError` (`Io` / `Fit`) に変わる、値は `into_parts` で取り出す 依存: `png` 0.18 を `image` feature の直接の依存にした (`image` が既に使う版、`tEXt` の書き込みのため) 試験: `tests/test_provenance.rs` の `heightmap_images_carry_and_check_the_identifier` と `texture_fit_checks_the_image_identifier` (fixture は `heightmap_plain.png` / `.jpg` と書き手の出力を固定する `heightmap_stamped.png`)
- CI: `.gitattributes` に `* text=auto eol=lf` を置き、text の file を保存も checkout も全 OS で LF にした (共有 file は ALICE-Law の表と byte で比べるので、Windows の CRLF の checkout ではずれになる) binary と既存の行はそのまま、`git add --renormalize` で commit 済みの中身は変わらない (`*.bat` は CRLF で commit 済みなので `-text` で触らない)
- **Breaking** ALICE-Law G8: codec の decoder が意味の識別子を確かめる `mesh::mesh_codec` は版 2 にし header (40 byte) に識別子 32 byte を置く `decode_indices` / `decode_positions` はこの crate の識別子か再現する以前の識別子だけを読み、別の識別子は `CodecError::SemanticsMismatch` (両方を名指す)、識別子の無い版 1 は `CodecError::Unpinned` で断る 新しい `decode_indices_unverified` / `decode_positions_unverified` は版 1 も読み `Checked` を返す、`encode_*_with_provenance` は呼び出し側の識別子を書く `codec_bridge` の圧縮 stream は flag 0x10 と header の後の識別子 32 byte を持ち、`try_decode_sdf_volume` は同じ判定で `DecodeError::SemanticsMismatch` / `DecodeError::Unpinned` を返し、`decode_sdf_volume` / `decompress_sdf` はそれらで panic する (両方の識別子を名指す)、`try_decode_sdf_volume_unverified` は 7.0.0 以前が書いた識別子の無い stream も読む、`encode_sdf_volume_with_provenance` meshoptimizer の codec (`meshopt_vertex_codec` / `meshopt_index_codec`) は既定の encoder / decoder がこの crate の印付きの形 (`ASMO` + 識別子 + meshoptimizer の bytes) を書き読みし、meshoptimizer と互換の素の bytes は名前で選ぶ `*_raw` だけが書き読みする (`decode_*_raw` は `Unpinned` の `Checked` を返す、既定の decoder は素の bytes を `CodecError::Unpinned` で断る) glTF の `EXT_meshopt_compression` の writer は素の bytes を書き続け、識別子は glTF の `asset.extras` が持つ 移行: `CodecError` と `DecodeError` に variant を追加、`decode_sdf_volume` / `decompress_sdf` は識別子の無い stream で panic する、meshoptimizer の素の bytes を読む呼び出しは `*_raw` に替える src の試験以外の呼び出し元は `io::meshopt_gltf` の encoder (`*_raw` に替えた) だけで、decoder の呼び出し元は無い (ALICE-* の他の repo の main にも無い、検索で 0 件) 試験: `tests/test_provenance.rs` (6.1.0 が書いた buffer の fixture 5 本、識別子の 3 通り、`*_raw` が印付きの形を読まない)、`tests/test_mesh_codec_oracle.rs` と `tests/meshopt_reference_vectors.rs` は版 2 と `*_raw` に合わせた
- **Breaking** ALICE-Law G8: `.abm` を版 2 にし、header (32 byte) の直後に意味の識別子 32 byte を置く (`.asdf` 版 2 と同じ形) `load_abm` / `load_abm_with_lods` はこの crate の識別子か再現する以前の識別子 (`PREVIOUS_SDF_SEMANTICS_IDS`) だけを読み、別の識別子は `IoError::SemanticsMismatch` (両方を名指す)、識別子の無い版 1 の file は `IoError::Unpinned` で断る 新しい `load_abm_unverified` / `load_abm_with_lods_unverified` は版 1 も読み、`Checked` で `StoredSemantics` を返す `save_abm_with_provenance` / `save_abm_with_lods_with_provenance` は呼び出し側の識別子を書く `provenance::read` / `check_sdf` が `.abm` を読む (版は完全一致で判定し、知らない版は読まない) FFI の `alice_sdf_load_abm` と Python の `load_abm` は同じ確認を通る `ChunkedMeshCache::load_chunk` は別の識別子や版 1 の chunk を「cache に無い」として扱い作り直す (壊れた file は従来どおり error) 移行: `AbmHeader` は field `semantics_id: Option<[u8; 32]>` を持ち、`to_bytes` は `Vec<u8>` (版 2 で 64 byte)、`from_bytes` は `&[u8]` を取る 6.1.0 以前が書いた `.abm` は `load_abm_unverified` で読み、`save_abm` で書き直すと版 2 になる ALICE-* の他の repo の main に `.abm` の API の呼び出しは無い (検索で 0 件) 試験: `tests/test_provenance.rs` (6.1.0 が書いた版 1 の fixture 2 本、識別子の 3 通り、版の完全一致)、`tests/test_binding_oracle.rs` (FFI)、`python/tests/smoke.py`
- **Breaking** ALICE-Law G8: LOD chain の 2 つの部分がどちらも意味の識別子を持つ (`.abm` は版 2 の header、`.abm.meta.json` sidecar は `"format": 2` と top-level の `"alice:semantics_id"`) sidecar は計算した値 (AABB、縮小率) を持つため `load_lod_chain` は両方を確かめ、どちらかが別の識別子なら `IoError::SemanticsMismatch`、識別子が無ければ `IoError::Unpinned` で断る 新しい `load_lod_chain_unverified` は両方の部分を読み、弱い方の状態 (`StoredSemantics::weaker`、Unpinned < VerifiedPrevious < Current) を `Checked` で返す `save_lod_chain_with_provenance` / `save_lod_chain_metadata_with_provenance` は呼び出し側の識別子を書く 知らない sidecar の format、format 2 で識別子が無いもの、64 桁の hex でない識別子は読まない FFI の `alice_sdf_load_lod_chain` は同じ確認を通る 移行: `load_lod_chain_metadata` は `Checked<LodChainConfig>` を返す (設定値は人が書いたものなので識別子の無い sidecar も `Unpinned` として読み、別の識別子は断る) `LodChainPersist` / `LodLevelPersist` は `Deserialize` を実装しない (保存した chain は識別子を確かめる `load_lod_chain` で読む、ALICE-* の main と この crate の中に serde での読み込みは無い) 6.1.0 以前が書いた chain は `load_lod_chain_unverified` で読み、`save_lod_chain` で書き直すと両方が版 2 になる 試験: `tests/test_provenance.rs` (6.1.0 が書いた chain の fixture、2 つの部分の識別子の組み合わせ、sidecar の format の完全一致)、`tests/test_binding_oracle.rs` (FFI)
- **Breaking** ALICE-Law G8: NSDF (`NeuralSdf::save` の重みの file) を版 2 にし、版の直後に意味の識別子 32 byte を置く (版 1 = alice-sdf 6.1.0 以前は持たない) `NeuralSdf::save` はこの crate の識別子、`NeuralSdf::save_with_provenance` は渡された識別子を書く `NeuralSdf::load` は `Result<_, io::IoError>` を返し、この crate の識別子か再現する以前の識別子なら読み、別の識別子は `IoError::SemanticsMismatch` (両方の hex)、識別子の無い版 1 は `IoError::Unpinned` で拒む `NeuralSdf::load_unverified` は版 1 も読み `Checked<NeuralSdf>` (`StoredSemantics::Unpinned`) で返す magic の後で版や識別子が切れている file は `IoError::InvalidFormat`、知らない版は `IoError::UnsupportedVersion` (識別子の無い file として読まない) `provenance::from_bytes` / `read` も NSDF の識別子を読む 試験は crates.io の 6.1.0 が書いた `tests/fixtures/provenance/neural_v1.nsdf`
- **Breaking** ALICE-Law G8: `io::vdb` の密 grid (feature `openvdb`、この crate 独自の `ALICEVDB` 形式で OpenVDB ではない) を版 2 にし、magic `ALICEVDB2` の直後に意味の識別子 32 byte を置く (`ALICEVDB1` = alice-sdf 6.1.0 以前は持たない) `bake_to_vdb` はこの crate の識別子、`bake_to_vdb_with_provenance` は渡された識別子を書く `load_dense_grid_from_vdb` は `Result<_, io::IoError>` を返し、別の識別子を `IoError::SemanticsMismatch`、識別子の無い版 1 を `IoError::Unpinned` で拒む `load_dense_grid_from_vdb_unverified` は版 1 も読み `Checked` (`Unpinned`) で返す 知らない版と magic の後で切れた header は `IoError::InvalidFormat` `provenance::from_bytes` も読む 試験は crates.io の 6.1.0 が書いた `tests/fixtures/provenance/grid_v1.alicevdb` (CI の openvdb job で件数つき)
- **Breaking** ALICE-Law G8: `svo::SvoChunk` の wire 形式を版 2 にし、magic `ASVC` + 版 (u32 = 2) + 意味の識別子 32 byte を版 1 の本体の前に置く (版 1 = alice-sdf 6.1.0 以前は magic も識別子も持たない) `SvoChunk::to_bytes` はこの crate の識別子、`to_bytes_with_provenance` は渡された識別子を書く `SvoChunk::from_bytes` は `Option` でなく `Result<_, io::IoError>` を返し、別の識別子を `IoError::SemanticsMismatch`、magic の無い bytes (版 1 か chunk でないもの) を `IoError::Unpinned` で拒む `SvoChunk::from_bytes_unverified` は版 1 も読み `Checked` (`Unpinned`) で返す magic の後の知らない版、切れた header や本体は `IoError::InvalidFormat` (版 1 として読まない、chunk_id が magic と同じ bytes の版 1 の chunk も拒む) `provenance::from_bytes` も読む 試験は crates.io の 6.1.0 が書いた `tests/fixtures/provenance/chunk_v1.svoc`
- **Breaking** ALICE-Law G8: `io::vox::save_vox` は MagicaVoxel の `.vox` の `MAIN` の子に独自 chunk `ALSD` (layout 版 u32 = 1 + 意味の識別子 32 byte) を足して書く MagicaVoxel など知らない chunk を飛ばす reader はそのまま読める `save_vox_with_provenance` は渡された識別子を書く `load_vox` は `std::io::Result<VoxModel>` でなく `Result<provenance::Checked<VoxModel>, io::IoError>` を返す 他の program の file は識別子を持たないので `Unpinned` として読み、新しい `load_vox_pinned` はそれを `IoError::Unpinned` で拒む 別の識別子は両方とも `IoError::SemanticsMismatch` `ALSD` chunk が切れている、長さや子や layout 版が違う、2 つある時は `IoError::InvalidFormat` (識別子なしとして読まない) 読み込みは `MAIN` の子の大きさが file の残りと一致すること、どの chunk も file の外へはみ出さないことを確かめ、切れた file は識別子の有無にかかわらず `IoError::InvalidFormat` (以前は途中までの voxel を返していた) `provenance::from_bytes` も読む 試験は crates.io の 6.1.0 が書いた `tests/fixtures/provenance/model_v1.vox`
- **Breaking** ALICE-Law G8: `.splat` は識別子を置く場所が無いので、`io::splat::save_splat` は `<path>.semantics` に `alice:semantics_id=<64 hex>` と `alice:content_sha256=<.splat の SHA-256>` の 2 行を書く (`.splat` の bytes は変えない) `save_splat_with_provenance` は渡された識別子を書く `load_splat` は `std::io::Result<Vec<Splat>>` でなく `Result<provenance::Checked<Vec<Splat>>, io::IoError>` を返し、sidecar の無い file (viewer など他の program のもの) を `Unpinned` として読む 新しい `load_splat_pinned` はそれを `IoError::Unpinned` で拒む 別の識別子は両方とも `IoError::SemanticsMismatch` sidecar が読めない (行の形、知らない key、重複、hex でない) か、SHA-256 が file と違う (sidecar の後に file が書き換えられた) 時は `IoError::InvalidFormat` (識別子なしとして読まない) `provenance::read` も sidecar を既定で SHA-256 付きの形として読み (file と照合し、違うか行が無ければ `ProvenanceError::Unreadable`)、識別子だけの sidecar は raw volume の書き出し (`provenance::PLAIN_SIDECAR_EXTENSIONS` = `raw` / `dds`) にだけ認める `sha2` を dev-dependency から dependency に移す `Splat::to_bytes` は 32 byte の 1 record の codec で識別子は持たない (server の HTTP の `.splat` 応答は sidecar を伴わない) `Splat::from_bytes` は公開 API から外す (record は識別子を持たないので、sidecar を確かめる `load_splat` / `load_splat_pinned` からだけ読む) 試験は crates.io の 6.1.0 が書いた `tests/fixtures/provenance/cloud_v1.splat`
- **Breaking** ALICE-Law G8: Python の `bake_to_vdb` は Rust の `io::vdb::bake_to_vdb` に委ね、その bytes (`ALICEVDB2`、意味の識別子 32 byte、格子: `u32` 解像度、`f32` min、`f32` max、解像度^3 個の `f32` 距離) をそのまま返す 以前は `volume::bake_volume` で bake し、`ALICEVDB1` と 3 byte の 0、`[f32; 3]` の min と max の 40 byte の header を自前で組んでいた (識別子なし、`io::vdb::load_dense_grid_from_vdb` はこの形を読めなかった) 標本の位置も変わる: 各軸で `min + i * (max - min) / (resolution - 1)` (両端を含む、x が最も速く変わる) feature は `volume` でなく `openvdb` Nuke の `export_asdf_as_volume` の説明と `pyproject.toml` の注記、Nuke の README (build に `openvdb` が要る、出力は `ALICEVDB2`)、`docs/INTEGRATIONS*.md` (出力を `ALICEVDB1` とし、呼んでいない `vdb-rs` を実装の基盤としていた) も直す `resolution` 1 は `min` の 1 標本 試験 `python/tests/vdb_roundtrip.py` (CI の `python-smoke` と preflight、`--features python,openvdb` で build、独立の parser で識別子を JSON の stamp と比べ、全標本を |p| - 1 と比べる)
- ALICE-Law G8 の書き手の検査 `scripts/provenance_writers.py` は候補を 2 つの走査から出し、すべてを分類させる (1) 文字の走査 (全 OS): `src/` 全体の `pub fn` のうち、書き手の名前 (`export*` / `save*` / `write*` / `bake_to*` / `encode*` / `serialize*` / `persist*` / `dump*` / `to_bytes` / `to_vec`)、書き込み先 (引数の `Write` / `BufWriter` / `File`、本体の `File::create` / `create_new` / `options`、`fs::write` / `copy` / `rename`、`OpenOptions`)、保存形式の戻り値 (`Vec<u8>` / `[u8; N]` / `&[u8]` / `Box<[u8]>`、`to_*` / `as_*` の `String`)、`_with_provenance` / `_with_stamp` の接尾辞 (その元の関数も名前によらず候補) を持つもの (2) `--index` (CI の scip job と preflight): SCIP の呼び出しの graph で std の書き込み先 (std::fs の作成と書き込み、`Write` の method) に届く pub item と trait 実装の method 候補は `tests/` のどれかの試験の表 (識別子を書いて読み戻す)、`scripts/provenance-pending.txt`、新しい `scripts/provenance-not-writers.txt` (理由付き) のどれか 1 つに載っていないと失敗する 理由 `delegates to <fn>` は本体がその書き手を呼ぶこと (`use … as` の別名も追う、同じ名前の関数が複数あれば全部) を確かめ、他の理由は 5 語以上 新たに見つかった書き手: `io::vdb::bake_to_vdb`、`io::json::to_json_string`、`asp_bridge::create_sdf_i_packet` (識別子を書く、試験の表に載せる)、mesh / meshopt の buffer の encoder 7 本と `codec_bridge::encode_sdf_volume` (pending)、Python の `bake_to_vdb` (`ALICEVDB1` の bytes を自前で組み、`io::vdb` と別の header の形、pending) Python の書き出し関数 11 本と `ChunkedMeshCache::persist_dirty` は識別子を書く書き手に委ねることを検査で確かめる
- ALICE-Law G8: `provenance::StoredSemantics::weaker` を追加 (2 つの状態の弱い方、別の識別子の `VerifiedPrevious` どうしは受け手のもの) `provenance::read` は glTF でない JSON 文書の top-level の識別子を `JSON` の名で読む (LOD chain の sidecar を含む)
- **Breaking** ALICE-Law G8: `.asdf.json` は木の field と並べて top-level に `"alice:semantics_id"` (64 桁の hex) を持つ (`save_asdf_json` / `to_json_string` はこの crate の識別子、`*_with_provenance` は呼び手の識別子) `load_asdf_json` / `from_json_string` / `io::load` は識別子の無い文書 (6.1.0 以前が書いたもの) を `IoError::Unpinned`、別の識別子を `IoError::SemanticsMismatch` で拒む 識別子の無い文書は `load_asdf_json_unverified` / `from_json_string_unverified` が読み、`Checked<SdfTree>` で状態とともに返す
- **Breaking** ALICE-Law G8: ASP の I-packet は最初の 32 個の coefficient に識別子を持ち、parameter `alice_semantics_v` = 2 と `asdf_offset` = 32 で示す (`create_sdf_i_packet_with_provenance` は呼び手の識別子) `decode_sdf_i_packet` は識別子の無い packet と別の識別子を拒み、`decode_sdf_i_packet_unverified` は識別子の無い packet を状態とともに返す `estimate_packet_size` の合計は識別子の 32 個を含む
- **Breaking** ALICE-Law G8: `llm_schema::validate_sdf_json` は `Checked<SdfTree>` を返す モデルの答えは識別子を持たないので `StoredSemantics::Unpinned` として読み、別の識別子を持つ文書は拒む Python の `from_json` は `(node, semantics)` を返す (`"current"` / `"verified_previous"` / `"unpinned"`、`server/services/sdf_service.py` と `python/alice_sdf/alice_sdf.pyi` を合わせた)
- CI: `scripts/preflight.sh --quick` が scip の job (L0 の ratchet と `docs/integration-status.md`) を、scip の入力 (src/ と、呼び出し元として数える examples/ / benches/ / fuzz/ / server/ / mobile/ / bindings/、Cargo.toml、台帳と baseline、台帳を作る script) が origin/main と違う時 (commit 済みでも未 commit でも、rename も、origin/main が無い時も) に走らせる 台帳は呼び出し元で決まるので、公開 item の増減だけでは見えない 判定は `scripts/scip_scope.sh` (試験 `scripts/test_scip_scope.py`)、入力に触れない差分の時は飛ばして理由を出す 従来の `--quick` は scip を走らせず、台帳の古さが CI で初めて落ちていた
- **Breaking** ALICE-Law G11 (cell は fail-known のまま: 共有 file の表でこの crate の 6 行が pending): Law の max / min (`law_max_f32` ほか 4 つ) を写しから alice-det-math の `max` / `min` / `max64` / `min64` を呼ぶ形にした 2 つとも NaN の時は正規の quiet NaN (`0x7fc00000`) になる (従来は 2 つ目の payload を返していた) f32x8 の法則も同じ値にした これらは const fn でなくなるので、const の文脈で呼んでいた公開関数 18 個 (`operations::sdf_union` / `sdf_intersection`、`Aabb::union` / `intersection`、`Instruction` の constructor 9 個、`Interval::intersect` / `hull` / `min` / `max`、箱の `hull`) から `const` を外した alice-det-math の max / min が const fn になった時に戻す 識別子 `SDF_SEMANTICS_ID` は max / min の規則の文と golden 表の 3 行の追加で `15107959…` (det-math 0.5.1) に変わった
- **Breaking** ALICE-Law G13: `SdfMetadata::custom` と `FbxAnimClip::bone_curves` を `HashMap` から `BTreeMap` にした (`.asdf` / JSON に書く順と反復の順が実行ごとに変わっていた) library の hash collection は `src/unordered.rs` の `UnorderedMap` / `UnorderedSet` だけにした lookup / 挿入 / 削除 / 大きさと、key の順に辿る集計 (数、整数の和、各値の更新、最大、最小の key、key 順の entry) だけを持ち (callback に副作用があっても毎回同じ順に見える)、`iter` / `IntoIterator` / `Deref` が無いので、反復する code は compile しない (試験 `tests/test_unordered_no_iteration.rs`、rustc で `for` / `into_iter` / `iter` / 内側の field を拒否し、許す method の control は通る) library の clippy (`.github/clippy-lib/clippy.toml`) で `HashMap` / `HashSet` とその iterator の型と反復する method を禁止し、許すのは `src/unordered.rs` だけ `scripts/order_guard.py` (ALICE-Zip と同じ file、試験 `scripts/test_order_guard.py`) と `scripts/order_allowlist.toml` が `HashMap` / `HashSet` と rayon の 138 行を数と行の SHA-256 と理由で固定する G10 の文字列の層として `scripts/entropy_guard.py` (OS の乱数と時計は CLI の計時だけ) も CI と preflight で動かす 公開型 `ChunkCoord` と `MeshCacheKey` に `PartialOrd` / `Ord` を足した (field の順)
- CI: ALICE-Law G1 clippy の全ての feature を lint する clippy job の `LINT_FEATURES` を Cargo.toml の feature すべて (`default` と、wasm32 の step で見る `wasm` を除く) にした 従来は `aaa` / `all-shaders` / `cli` / `font` / `godot` / `image` / `msl` / `python` / `unity` / `unreal` が どの clippy run でも compile されず、clippy.toml の禁止 (libm 等) がその code に届いていなかった wasm32 の step も `-D warnings` にした feature の網羅を `scripts/clippy_feature_coverage.py` (試験 `scripts/test_clippy_feature_coverage.py`) が確かめる (clippy job と preflight、比べる command 0 件で失敗)
- CI: `scripts/clippy_lib_gate.py` の canary を path で判定するようにした (ALICE-SDF / ALICE-Physics / ALICE-LOL で同じ file、repository ごとの library 専用の禁止と canary の形は `scripts/clippy_lib_gate.toml`) これまでは canary の各行に何らかの禁止の診断があれば通したので、同じ行で別の禁止が出ると、消した禁止の行も通っていた (ALICE-SDF で `RandomState::new` の禁止を消しても green だった) 形ごとにその形の path の診断を要求し、どの形にも当たらない診断、2 回以上または 0 回現れる形の文字列、形が 0 件、clippy の exit 0、何も指さない設定の path (clippy の `does not refer to` の警告) で失敗する library 専用の禁止はどれも、それを名指す形を canary に持つ (method の path の打ち間違いは clippy が警告しないため) 表示は「形の数 / 期待した数」 (102 / 102、足した形 30: 型を書く helper の 5 行、形の無かった 17 の禁止と 7 の stored form の入口、Value::deserialize の 1 行) stored form の再 export の 4 項目 (`serde_json::from_str` / `from_slice` / `from_reader` / `from_value`) は定義側の path (`serde_json::de::*` / `serde_json::value::from_value`) と同じ関数を指し診断には定義側しか出ないので外した (別名からの呼び出しは引き続き診断される)
- CI: ci.yml の変更検出に `lint` (clippy.toml / `.github/clippy-lib/` / `scripts/clippy_lib_gate.*` / `scripts/clippy-lib-canary/`) を足し、clippy job がそれでも走るようにした これまでは lint の設定や gate だけを変えた commit では clippy job (canary を走らせる job) が飛んでいた
- **動作の変更:** `BvhTriangle::closest_point` (と `MeshBvh` の距離の問い合わせ) は、計算した面積が 0 の三角形 (`(v1 − v0) × (v2 − v0)` が 0) で 3 辺 (v0v1、v1v2、v2v0 の順) の最寄りの点を返す 以前は辺の領域の判定の式で求めていたので、その三角形に限り点が ulp の差で動くことがある 面積のある三角形の値は変わらない
- **動作の変更:** `MeshBvh::closest_point` と `MeshBvh::unsigned_distance` は `MeshBvh::closest_triangle` と同じ木の歩きを通る 距離がちょうど等しい三角形が複数ある時、`closest_point` は入力の index が最小の三角形の点を返す (以前は木の歩きが先に見た方) 距離の値は変わらない `ExteriorFloodFill` の符号は帯の中で最寄りの点から外へ歩くので、同距離の点でだけ歩く向きが変わりうる `MeshBvh::signed_distance` は別の歩きのまま

### Deprecated
- `InstancedSdf::instance_upload`: 元の形の loop を見ないので、loop を持つ元の形では shader の上限を超える数を受け付ける GPU に渡す時は `instance_upload_for(&node)` を使う 元の形に loop が無い時 (`gpu_instance_limit(&node)` が `MAX_INSTANCES`) は従来どおり正しい
- `InstancedSdf::add_instance` / `add_at`: `try_add_instance` / `try_add_at` を使う (`MAX_INSTANCES` を超える追加を拒否する) この変更では挙動は変えず、超えた instance は WGSL では評価されない
- `ShaderLang::for_loop_int`: どの emitter も使っていない 後の破壊的な変更で除く
- `SdfNode::stairs`: `SdfNode::try_stairs` を使う (上限を超える段数を拒否する) この変更では挙動は変えず (panic しない)、`Result` を返す形は後の破壊的な変更で

### Removed
- `npm/index.d.ts`: package に含まれず (`package.json` の `files` は `dist/` と README、型は wasm-pack が生成する `dist/alice_sdf.d.ts`)、宣言した 23 関数のうち 17 はどこにも存在しなかった

### Fixed
- `SdfNode::Ellipsoid` (`sdf_ellipsoid_exact`) の値が、最小の半径の軸に直交する中央の面のすぐそば (面から半径の約 1e-3 以内) で真の距離からずれていた 面に近いほど大きく、最小の半径の 1e-7 より近いと半径の数割か `-inf` 根を `t − 1` の形で探していて、小さい `t` の桁が f32 に残らなかったため `t` のまま探すようにした 面の上の値も、半径がほぼ等しい (差が 1e-6 ほどの) 楕円体では同じ理由でずれていた 離れた場所の値は f32 の丸めの範囲で変わる CPU と WGSL / GLSL / HLSL の写しを同じ形に揃えた 試験 `tests/test_ellipsoid_middle_plane_oracle.rs`
- shader の文が無い node (`ProfiledBar` / `BentSectionStack` / `JoinAround` / `BranchJoin` / `TwistStop` / `RotationByHeight` / `AddByPlace`) を持つ木で、`Result` か `Option` を返す関数が panic していた 拒否を返すようにした: `MslShader::transpile` (`MslError::Refused`)、`InstancedSdf::gpu_instance_limit` / `try_to_instanced_wgsl` / `instance_upload_for` (`InstancedGpuRefusal::NoShader`)、`GpuEvaluator::new_dynamic` (`GpuError::InvalidFormat`)、`SceneShaderBuilder::try_build` (`None`、`build` の panic は feature が無いのか木が拒否されたのかを書き分ける)、`export_nanite_hlsl_material` / `export_nanite_hlsl_material_with_provenance` (`IoError::Serialization`、file を作る前に拒否するので壊れた file が残らない)、C ABI の `alice_sdf_to_wgsl` / `alice_sdf_to_hlsl` / `alice_sdf_to_glsl` (`Unknown` でなく `CompileError`、`alice_sdf_last_error` に node の名前) `WgslShader::transpile_with_rest_point` は拒否の理由に、点の動かし方でなく shader の文が無いことを書く 試験 `tests/test_node_backend_matrix.rs` の `every_way_that_can_refuse_refuses_a_tree_without_shader_text` (31 の関数 × 7 つの node × 根と子)
- `GlslShader::transpile_with_scale` / `transpile_with_live_pull` は、shader の文が無い node の値を黙って `0.0` と書いていた node の名前を出して panic するようにし、拒否を返す `try_transpile_with_scale` / `try_transpile_with_live_pull` を足した **動きの変更**: 手で組んだ (構築関数を通さない) `Loft` / `LoftCurves` / `SectionStack` / `SmoothSectionStack` で、読む場所が配列の範囲に収まると証明できない木は、この 2 つの関数で panic する (`try_` の形は拒否を返す) これまでは配列の外を読みうる shader を返していた 構築関数で作った木は変わらない `WgslShader::transpile_union_skip_count` も、union の連なりでない木で同じく名前を出して panic する (これまでは node を見ずに 0 を書いていた) 試験 `tests/test_node_backend_matrix.rs` の `every_plain_way_names_a_node_without_shader_text` (文を直接返す 14 の関数 × 7 つの node × 根と子)
- `interval::eval_interval` が `ProjectiveTransform` の行列を読まず、子を元の箱のまま評価して上限で割っていた 平行移動・伸び・遠近のある行列では、箱の中の値が区間の外に出た 箱を行列で写してから子を評価し、`eval` と同じ係数 `min(|1/w|, bound)` の範囲を掛ける 箱の中で `w` が 0 になりうる時と、行列か上限が有限でない時は全区間を返す 点の値 (`eval`) と Lipschitz の上限は変わらない 試験 `tests/test_projective_interval_oracle.rs` (f64 で書いた式との突き合わせ 80,000 点、球を手で動かした区間との一致、`w = 0` をまたぐ箱、有限でない入力)
- CI: Three.js の型検査 job が lockfile の無い `npm install` で、その日の npm registry が解決する版を入れていた 2026-12-14 に `@react-three/fiber` 8 の optional な peer から `react-dom` 19 が入り、React 18 と食い違って ERESOLVE で落ちるようになった (変更していない Rust だけの commit でも落ちる) `bindings/threejs/package-lock.json` を置き (`react` / `react-dom` は 18、`.gitignore` から外した)、job を `npm ci` にした lockfile が無い時と `package.json` と食い違う時は install が失敗する
- `compiled::rust` の生成 Rust: 最小・最大を `f32::min` / `f32::max` でなく det-math の `min` / `max` で書く 解釈器 (`eval_compiled`) は Law の最小・最大 (`±0` の同値で符号が決まる) を使うが、`f32::min` / `f32::max` は `±0` の同値の符号を target に任せるので、x86_64 では穴を引く多角形の面上の点で生成 Rust が `-0`、解釈器が `+0` になった (aarch64 では一致) CSG・変形・primitive の 46 箇所を置き換えた 試験 `emitted_rust_calls_no_std_min_max` が生成した全ての source を走査して `.min(` / `.max(` / `f32::min` / `f32::max` があれば fail、走査 0 件・対応 opcode の欠けも fail (Subtraction を `f32::max` に戻す変異で赤)
- 自前 Windows runner の Unreal job: BuildPlugin の停止の判定を出力の有無から進捗に変えた UE 5.8 の build は action の行を build の最後にまとめて出すので、成功する build でも約 19 分 何も出さず、20 分の無出力で止める判定が動いている build を止めていた (止めた 2 回とも、止める 1 分前に新しい cl が起動していた) 進捗は 新しい行 / package の下の object file の追加・書き換え / cl・link の起動と終了 / compiler の CPU 1 秒ごとの増加 のどれか 20 分 進捗が無い時だけ止め、job の timeout は外側の上限のまま 進捗を 1 度も読めなかった時は失敗にする 試験 `scripts/test-ci-log-stall-watch.ps1` (出力なしで進捗が動く command は最後まで走る、進捗が動かない・読めない command は止まり標本 0、token は object file・compiler・CPU の 1 秒で動き 1 秒未満では動かない、変異 4 件が赤)
- CI (Unreal): hang 時の process の記録 (OnHang) が `CommandLine` の読み出しで失敗し、compiler の command line と状態が 1 行も残らなかった (Set-StrictMode Latest の下で、process 表の snapshot までに終了した process の行が無いと例外になり全体が止まる) 表の行の読み出しを `Get-ProcessRowField` に、compiler ごとの記録を `Get-ProcessDetailLines` (scripts/ci-log-stall-watch.psm1) にして、行の無い process・終了した process・読めない process をそれぞれ 1 行で記録し、他の process の記録を続ける build process の表も 1 行ずつ読む 試験は scripts/test-ci-log-stall-watch.ps1
- Unreal CI: 完了行 `TEST COMPLETE. EXIT CODE: 0` を `-abslog` の file でなく、全 log 行を載せた stdout の写しから読む 速い Quit では editor の log thread が file に末尾を書く前に process が終わり、2 試験とも Success でも完了行が無いとして red になっていた CEF / HTTP の検査は写しと abslog の両方に掛ける
- Python の `SparseVoxelOctree` (feature `svo`) は未定義動作だった: core の `SparseVoxelOctree` は 32 byte 境界 (`#[repr(C, align(32))]`) で、それを値で持つ pyclass の中身は CPython が確保する 16 byte 境界を超えていた (debug build は pyo3 が misaligned pointer で止まり、release は黙ってずれた address で動く) binding は `Box<SparseVoxelOctree>` で持つ core の型は変えない `src/python/mod.rs` で全 pyclass (6 型、feature で gate されるものは同じ feature で) に `align_of <= 16` の compile 時 assert CI の python-smoke は Python の版を固定せず runner の python3 で、`svo` / `terrain` / `destruction` も入れて debug で build し、`python/tests/smoke.py` が SVO を作って表面近くの距離を確かめる
- `prove_gaps`: 壁の 2 点が 1 本の共通の法線から `√(GAP_TOLERANCE·L)` 以内にある時だけ箱を決める 広がった組の弦は幅を読み過ぎ、1.8 の穴を軸方向に 0.7 ずれた組で 1.804 と読んでいた 広い組の箱は分けて読む
- 円錐の穴 (皿穴) で `prove_gaps` が予算を使い切る 傾いた壁の箱が決まらず約 1000 万箱が残る 試験は known defect として外し、証明の改修は別に行う
- `measure_gaps`: 貫通する差 (刃が本体を抜けて外に出る穴・切り欠き) を持つ形で、格子が刃の中の標本を「確認できない sheet」と読み verdict を `Undetermined(UnconfirmedSheet)` にしていた (LOL の普通の template 116 中 39 で「隙間未測定」) 刃の中では `body − cutter` の場が刃の項 (距離の下界) で、その勾配は最寄りの壁でなく空気中にある刃の端面を指すので、壁の点 `p − d n` が端面 (場 1、面上でない) に落ち、その後ろの本体の面を「材料なし」と読んでいた 壁の点は `p − d n` が面上 (場が `GAP_TOLERANCE` 以内) の時だけそれを使い、それ以外は `−n` へ march して壁を探す 届かない標本は壁が無いとして数え (`no_wall_samples`)、幅も sheet も読まない sheet は零等値面上の点でだけ判定する 試験: `tests/test_validity_through_cut.rs` の 4 形 (cable_clip / esp32_enclosure / card_tray / can_rack の縮小、修正前は未確認の sheet 142 / 257 / 1212 / 840) で sheet 0・壁の無い標本 > 0、貫通する穴の横の本物の sheet は確認された sheet のまま **既存の試験を反転**: `a_sheet_the_exact_field_does_not_confirm_is_undetermined` (cable clip を `UnconfirmedSheet` に固定していた、この不具合そのもの) を `a_bore_and_slot_through_a_clip_read_no_sheet` に書き換えた `UnconfirmedSheet` に届く試験は `a_sheet_in_a_field_slower_than_the_distance_is_unconfirmed` (z を 1/4 に潰した場の本物の sheet、後ろの場が probe の 1/4 で確認できない) `facing_pair` の注記 (壁の点は march が下界の場を越えないので空気側で止まる) を直した
- `prove_gaps`: 向き合う壁の証拠を幅 + `GAP_TOLERANCE` が上限より小さい時だけ作る 壁の点へ進む march は壁の手前 (空気側、許容差以内) で止まるので、2 点の距離は壁の間隔より最大で許容差だけ短く出る 幅がちょうど上限の溝が軸からずれた向きだと上限のわずか下に読まれ、隙間の証明として verdict が Fail にしていた (template の outdoor_enclosure 2 種と filament_spool_holder が幅 1.99999 で Fail) 許容差以内の箱は他の箱と同じく分割され、決まらなければ Undetermined になる (grid 側の幅が Fail になる条件と同じ余裕) 試験: 2 軸回した幅ちょうど上限の溝が Undetermined (修正前は ProvenGap 0.99999994)
- `prove_gaps` の材料の被覆: 円錐の比較が丸めで半角と軸の角を小さく読むと、120° に届く 2 つの円錐を向き合わないとして箱を消し得た (`f32` の比 `R/|C|` が 1 の数 ulp 手前だと asin が ½-Hölder なので半角が最大 7·10⁻⁴ rad 小さく出る) 円錐の幾何を `f64` で計算し、比は切り上げ (`14u`)・軸の余弦は切り下げ (`12u`、`u = 2⁻⁵³`) てから安全な側へ丸めて `f32` の asin / acos (全 `f32` 入力で 1 ulp 以内、alice-det-math の全数試験) に渡し、結果を格子 2 段上げる 増加 / 減少関数に偏らせた引数を渡すので上界は丸めの残りだけで決まり、組は `2·FRAC_PI_3 − 20u` 未満の和でだけ消える (導出は `cover_cone` / `cone_pair` / `CLEAR_BELOW` の文書、定数は試験が式から再計算) 試験: 120° に届く組を 4000 角度で消さない・1e-6 rad 手前は消す、原点を通る球の円錐 (正確に半空間) の半角が π/2 以上、丸めの向き 変異 7 種 (余白 0・格子の段なし・最近接への丸め 2 種・`f32` の幾何・偏り 0 の 2 種) がそれぞれ red
- shader の transpiler (WGSL / GLSL / HLSL 共通の `GenericTranspiler`) が、2 項演算の第 1 被演算子の連鎖を call stack でなく list でたどる 左に畳んだ長い union (n 個の形を並べた呼び出し、smooth union は結合則が成り立たないので左畳み) の深さで stack が溢れていた (128 個で 128 KiB の thread、1 万個は 8 MiB でも溢れた) 出力は以前と同じ文字列 (73 の形 × (3 言語 × 2 mode + GLSL の倍率付き 2 mode) = 584 件の SHA-256 を以前の実装で記録して照合) 試験 `tests/transpile_deep_tree.rs` (1 万個の連鎖が試験 thread で通る) 単項の連鎖と右に入れ子の木は再帰のまま
- shader の transpiler の walk 全体が待ちの list を持つ: 2 項演算は第 1・第 2 被演算子のどちらに入れ子でも、子の前に code を書く包み (translate / rotate / twist / repeat / mirror 等 14 種) と子の値の後にも書く包み (scale / round / onion / noise / taper / displacement / extrude 等 18 種) も call stack を使わない 出力は以前と同じ文字列 (包みの連鎖・右の連鎖・包みと演算の混ぜ合わせ 42 の形 x 8 出力の SHA-256 を以前の実装で記録して照合、`tests/transpile_deep_nest.rs`) 包みの 1 万段・右の 1 万段・混ぜ合わせ 9,000 段 (両方向) が試験 thread で通る 子を 2 つ持つ blend (SmoothBlend / MetricBlend) と SdfSkinning は再帰のまま
- `gpu_context::slot_guard::admit`: 受け入れた adapter を `eprintln!` で出さない (library の本番 code の出力として ALICE-Law の structural lint が新しい print の箇所に数え、公開 repository 全体の検査が red だった) 判定だけを返す adapter を出したい試験は自分で出す (`tests/test_gpu_guard_on_device.rs` は既に出している)
- `.github/semver-gate.toml`: 試験専用の feature `gpu-slot-guard` を `exclude-features` に理由付きで載せる (どの consumer set にも無く、`scripts/semver_gate.py` の coverage 検査が実行前に拒否していた) ALICE-Law `release-train.toml` の `[crate.alice-sdf]` と同じ内容を持つ
- `gpu_context::slot_guard::fallback_requested` / `admit`: `gpu-slot-guard` が無い build で `clippy::missing_const_for_fn` を許す (`scripts/preflight.sh` の x86_64 の clippy の行 (feature は glsl / hlsl / gpu / jit / ffi) が main で red だった) feature があると本体が環境変数を読むので `const` にできず、公開の signature を試験専用の feature で変えない
- `HexPrism` の `hex_radius` の説明を「軸から平らな辺までの距離 (apothem)」に直した (場・compile・JIT・各 shader・外接箱はすべて apothem として扱っており、doc の circumradius だけが違っていた) CPU の全 backend で閉形式と比べる試験 `tests/test_hex_prism_apothem.rs` を足し、CI と preflight で `jit,glsl,hlsl,gpu` を付けて走らせる (3 件未満で fail) shader の helper は文字列で確かめるだけで実行しない
- この crate の単体試験の build は crate を 2 度 link する (GPU slot guard を試験の build だけに入れる自分自身への dev-dependency) ため、名前を変えずに外へ出す関数 (ffi の `alice_sdf_*`、`#[gdextension]`、`#[pymodule]`) が重複して Linux / Windows で link できなかった 単体試験の build でだけ外へ出さない (`#[cfg_attr(not(test), no_mangle)]` と macro への `#[cfg(not(test))]`)、関数そのものは残るので単体試験は従来どおり呼べる 出荷する library の外へ出す symbol は変わらない `tests/test_unmangled_exports.rs` が新しい export の付け忘れを止める 確認: Linux では変更前に重複で link できず変更後は link して試験が通る (godot / ffi)、出荷する library の外へ出す symbol は 174 = 174 (差 0) Windows の link は同じ `cfg_attr` で構造上は覆われ、確かめたのは CI だけ (python は重複 0、残る未解決は拡張 module が libpython を link しない性質で変更前と同じ、CI の手順には無い)
- 新しい loop 検査が通すように、上限が読めなかった shader の loop を書き直した (値は変わらない): helix の helper (GLSL / HLSL / WGSL) の `dk` を -1.0 から始まる浮動小数の counter から整数の counter `di` (0..3、`dk = di - 1`) に、node data の多角形の頂点の loop は group の最大の多角形の頂点数を literal の上限にして頂点数で抜ける形に (関数はその上限ごとに `alice_poly_nd_<上限>`、`compiled::MAX_GPU_POLYGON_VERTICES` を超える多角形は共有の loop に入らず多角形ごとの形のまま)、NPR の bytecode の評価器 (`emit_wgsl_bytecode_evaluator`) の loop は `npr::compiled_color::MAX_NPR_PROGRAM_WORDS` (4096、1 歩で 1 語以上を読むので歩数の上限) の literal で上限し、`program_len` で抜ける形に、GPU marching cubes の prefix sum の scan は倍々の stride を pass の counter (log2(workgroup)、workgroup が 2 の冪であることを const assert) で数える形に 試験は helper / 多角形の上限が CPU 側の定数と一致すること
- 階段の段数に上限 `primitives::MAX_STAIR_STEPS` (4096) を置き、契約にした 4096 は宣言した上限で、実測の最大は 5、影響を受ける保存済みの file は 0 (この crate の corpus・golden・試験は最大 5 段、保存済みの木で階段を持つものはこの repository と依存する repository に無い) 上限を超える段数は木が入る所で拒否する: `SdfNode::try_stairs` (新規、`primitives::StairsError`)、保存された木の読み込み (`n_steps` の欄、`.asdf.json` / `.asdf` / I-packet / `io::load`)、compile (`CompileError::UnsupportedPrimitive`)、GPU の evaluator の構築 (`GpuEvaluator::new` / `new_checked` / `new_async` / `new_dynamic`、GPU marching cubes と volume bake、device を使う前に `GpuError::InvalidFormat`) CPU と GLSL / HLSL / WGSL の helper の段の loop も同じ上限で止まる (helper は整数の counter と literal の上限、以前は浮動小数の counter で 2^24 段を超えると増えなくなり loop が終わらなかった) 契約の内では届かない上限で、上限を超える `Stairs` の literal を直接 CPU で評価すると最初の 4096 段の値になる (契約の外) 4096 段以下の値は変わらず、意味の識別子も変わらない (golden 181 件を比較、`stairs` を含む) 新しい loop 検査が main の shader で見つけた唯一の上限のない loop 試験 `tests/test_stairs_contract.rs` と各言語の helper の上限が CPU の定数と一致すること
- 材質の読み出し `eval_material` が `ProjectiveTransform` / `LatticeDeform` / `SdfSkinning` / `MetricBlend` の下で常に 0 を返していた 点を写す 3 種は子の材質を写した点で読む (`eval` が子を読む点と同じ) `MetricBlend` は近い方の被演算子の材質を返す (補間する `Morph` と和集合と同じ規則) WGSL の材質関数 (`WgslShader::transpile_material`) も `MetricBlend` の両方の子の材質の部分木を拾うようにした (これまでは拾わず、材質がこの node の下だけにあると関数自体が出力されなかった) これらの node の下に材質を置いた木では、mesh の頂点 / cluster の材質 (`sdf_to_mesh` / `nanite`) と WGSL の材質関数の結果が変わる (0 から正しい id へ) 距離は変わらず、`SDF_SEMANTICS_ID` と golden は動かない (材質は id の対象外) 試験 `tests/test_material_under_maps.rs` (2 球の閉形式で近い方の id、写した点は `alice_sdf::transforms` の公開関数で計算) と `tests/test_gpu_eval_api_oracle.rs` の `material_function_reads_both_operands_of_a_metric_blend` (GPU と CPU の両方) 直す前に red、各 node の写像を外す変異と近い方の比較を逆にする変異でそれぞれ red
- `MetricBlend` の子 2 つの扱いが 2 か所で漏れていた: drop が子を平坦に外さず深い木で native stack を使い切っていた (256 KiB の thread で 100,000 段が overflow) / bytecode の stack の深さを子なしとして見積もっていた (二項演算と同じ `max(左, 1 + 右)` に直した) 併せて木の variant で場合分けする 11 か所 (評価・勾配の倍率・材質・bytecode の深さ・shader の材質収集・最適化・drop・LLM schema の検査) の `_` の腕を全 variant の列挙にし、variant を足すとこれらが compile error になるようにした 列挙は挙動を変えない 子を持つのに辿らない variant は列挙の中で分けて書いた (材質の読み出しは `MetricBlend` / `ProjectiveTransform` / `LatticeDeform` / `SdfSkinning` の下を読まない、最適化は 16 種の下を最適化しない) 試験 `tests/deep_tree_drop.rs` の `deep_metric_blend_chain_drops_in_small_stack` と `metric_blend_stack_depths_match_binary_operator` (直す前に red)
- **破壊的変更:** `repeat_finite` の奇数の count が、端に半分に切れた子を ±(count/2)·spacing の両側に描いていた (cell の添字を ±count/2 に clamp していて、奇数では整数にならない) 各軸の添字を ±floor(count/2) に clamp し、各軸の複製は 2·floor(count/2) + 1 個の丸ごとの子になる (count 0 と 1 は子 1 つ、2 と 3 は 3 つ、4 と 5 は 5 つ、偶数は従来と同じ) 木の評価器・bytecode (scalar / SIMD batch)・JIT (scalar / SIMD)・生成する Rust・GLSL / HLSL / WGSL / MSL・区間評価がすべて同じ式 count の欄の doc に式を書いた 試験 `tests/test_repeat_finite_copies.rs` (各経路で軸ごとに標本を取り、各複製が子の全幅で spacing の倍数を中心に原点対称に並ぶこと、奇数 1 / 3 / 5 / 7 と偶数 2 / 4 / 6、JIT は feature `jit`) `SDF_SEMANTICS_ID` を `d7389231…` から `443238e4…` にした golden の `repeat_finite` / `repeat_finite_tie_translate` / `repeat_finite_offset` の 3 行が動いたので以前の識別子は再現しない (`PREVIOUS_SDF_SEMANTICS_IDS` は空) `d7389231…` / `db7ff4a4…` / `dca9b092…` は不一致として拒み、`tests/sdf_semantics_id.rs` が今の表から追加行を除き動いた 3 行を旧 hash に戻して各識別子に畳み直す (動いたのがその 3 行だけであることを示す) 刻印付き heightmap の固定 file と Unreal の corpus を取り直し、以前の版を `heightmap_stamped_d7389231.png` に残した 移行: 端の半分の子は描かなくなる (前の形は再現しない) 端にも丸ごとの子を置くにはその軸の count を 1 つ増やし、ちょうど N 個は `RepeatCells` で作る
- `validity::validate_for_printing` の三角形ごとの肉厚: 測る向きを mesh の面の法線から、表面のすぐ内側 (深さ 1e-3) で読んだ SDF の勾配の逆向きにした remesh や修復を経た mesh には、縁の微小な三角形 (法線が 23° 内側に傾く) や SDF の勾配と逆を向く面があり、その法線に沿う ray が隣の面から数 µm で抜けて、1.7 mm の円板を 0.0047 mm、2 mm の板を 0.005 mm と測っていた 内側では厳密な SDF の勾配が最も近い面の法線なので、凸の縁でも片方の面の壁を測る 試験 `tests/test_validity_mesh_thickness.rs` (marching cubes の mesh で円板・板・球殻の全三角形が閉形式の厚さ以上、縁の微小な三角形と勾配と逆向きの面が円板 1.7 mm / 板 2 mm を測る、同じ面が 0.5 mm の板では薄いと出る、凸の縁の外の標本が 0.7 mm の slab を 0.7 mm と測る) 面の法線に戻す変異と、元の点の勾配を使う変異でそれぞれ red
- 木をたどる関数の stack: `eval`、`CompiledSdf::compile` (bytecode の生成、前段の検査、評価 stack の深さ)、`interval::eval_lipschitz` は木 1 段ごとに再帰し、最適化なしの build では 1 段あたり `eval` 約 43 KiB、bytecode の生成 約 17.5 KiB、検査 1.2 KiB、上界 1.1 KiB を使った (再帰する 1 つの `match` が全 node 種の腕を持ち、腕ごとに stack の枠を取る) ため、smooth union を 1 個ずつ畳んだ鎖が深さ約 50〜110 で 2 MiB の thread に収まらず、browser の background thread では `eval` が 994 段で止まった 各関数を 2 つの駆動にした: 最初の K 段は native の再帰 (1 段の frame は小さい)、それより深い部分木は heap に置く作業 stack の loop へ渡す (どちらも同じ node の読み取りと法則の関数を呼ぶので、法則は 1 箇所) 深さの上限は stack でなく heap になった K は 1 回の歩きの stack を 64 KiB に収めるよう実測の frame から決めた (`eval` と bytecode の生成 112 段、上界 256 段、評価 stack の深さ 512 段、arm64 release で 1 段 `eval` 416 B / 生成 約 447 B / 上界 128 B / 深さ 48 B) 検査は再帰しない loop 1 つ node は 1 回の分岐で読む: 上界は node から法則の小さな値 (`max` / `√2·max` / `hypot` / morph の重み / 子の上界への積と和) を取り出して積み、二項演算の命令は帰りに node から 1 回だけ組み立てる (64 byte の命令を持ち回らない) bytecode と上界と距離の値は従来と bit で同じ 速さ (命令数、Cortex-A78 の instructions:u、24 部品の rack と深さ 256 の鎖): `eval` は rack で fd8f5612 の 1.23 倍 (分割していた main の 0.70 倍)、鎖で 1.46 倍、compile 全体は rack 1.08 倍・鎖 1.09 倍、検査 0.56 倍 headless Chromium の background thread では `eval` も compile も深さ 2^20 (測定の上限) まで止まらない (従来の `eval` は 994 段) 試験 `src/walker_drivers_tests.rs`: 全ての歩きを loop だけ (K=0)・再帰だけ (K=∞)・出荷の K で共有 corpus、random な木 40 本、深さ 300 の鎖に掛けて結果が bit で同じ (比較 200 未満・K より深い木 10 本未満で fail) / K を超える深さ 2048 の鎖が base 128 KiB + K × 512 B の thread で終わる (再帰を続けると溢れる) `tests/test_compile_bytecode_golden.rs`: corpus 全 scene (172 件、拒否 5 件は拒否の文面) と深い鎖の bytecode の命令数と hash を従来の compiler で記録した値と比べる `tests/test_lipschitz_golden.rs`: 180 scene の上界を bit で比べる `tests/test_eval_stack_budget.rs` / `tests/test_compile_stack_budget.rs`: 深い鎖が 1 段 512 B の stack で動く (退行の歯止め) K 段より深い木は error も拒否も返さず、K 段目より下の部分木を loop が処理して同じ結果になる (`at_the_native_levels_and_one_past_each_walker_gives_the_same_result`: 4 つの walker それぞれで深さ K と K + 1 の鎖が K・loop だけ・再帰だけで bit 一致し、compiler は拒否しない) K は 1 回の walk の stack を 64 KiB に収めるよう、検査する全 build (native debug / release、wasm32) の最大の frame から決め、CI の `scripts/stack_budget.sh` が K × frame ≤ 64 KiB を全 build で測って確かめる (frame を読めない・0 byte・見つからない時も失敗、全 build を測ってから失敗する) `eval` の loop は木の深さ 96 (K) を超えた部分だけで、同梱の scene はそこに届かない (scene file 6 段以下、ALICE-LOL の stdlib の穴や格子は balanced fold で 98 穴が約 8 段、最も深い library の builder は `terrain::generate_cave_sdf` の線形 fold で文書の上限 density 1.0 で 82 段・例のように chamber と地形に合わせて 84 段、既定 0.3 で約 27 段 (いずれも構築の code から数えた値) density は 1.0 を超えても拒否されず、その時は 96 段を超えて loop が同じ値を返す)
- Unreal CI (self-hosted Windows): plugin の compile が途中で止まり (cl.exe は生きたまま CPU ほぼ 0、出力なし)、job が timeout-minutes の 90 分で cancel されていた (正常時は 21 action が約 13 分) Unreal Build Accelerator (UBA) を切って UBT の parallel executor にしても止まったので UBA は原因でない (原因は未特定) 対応: BuildPlugin は `scripts/ci-log-stall-watch.psm1` の下で走り、20 分出力が無ければ process tree ごと止めて HANG と最後の行を出して落ちる (自動の再試行はしない) / 止まった時の process tree、build 前から残っている build process、終了後も出力を握る process を log に出す / compiler の PDB server (mspdbsrv) に job ごとの endpoint を与え、job が起動した分は最後に止める / UBA は切ったまま (`UnrealBuildTool_BuildConfiguration__bAllowUBAExecutor=false`、`-NoUBA` と同じ、UE 5.7 は parallel executor で compile し、UE 5.8 は常に UBA の executor を使ってこの設定で detour を切る 設定が UBT に届いたかは UBT が書く環境設定 file を読み戻して確かめ、届いていなければ red) process は module が自分で起動し (引数はそのまま渡る)、stdout / stderr を共有で開いた 2 つの file に書く 終了後に孫 process が出力を握っていても待ち続けず落ちない (一定時間だけ流し切りを待ち、以後の行は数えて捨てる) 試験 `scripts/test-ci-log-stall-watch.ps1` (CI の全 OS、31 項目): 出力し続ける command は自身の exit code まで走る (stdout / stderr のみ)、黙った command は OnHang の後に止まり最後の行が返る、子 process も止まる (対照あり)、孫 process が出力を握ったまま残っても戻り値は 1 つで log は読める 変異 8 種 (hang を立てない・親だけ止める・exit code を捨てる・stderr を数えない・流し切りを無期限に待つ・待たない・OnHang を呼ばない・OnHang の出力を戻り値に混ぜる) がそれぞれ red
- bytecode の compiler (`CompiledSdf::try_compile`) が law の無い variant (Triangle / SectionStack / SmoothSectionStack / Bezier / Terrain / GridWarp / BellPull) を `unreachable!` で落とす経路を無くした: これまでは `validate_for_compile` が先に拒否する前提で compiler の中は panic していた 今は compiler 自身が拒否を `CompileError::UnsupportedPrimitive` として記録し、その node には何も出さず、`try_compile` がその error を返す (検証を通さなくても panic しない) 試験: 7 種それぞれ単独と union の中で `try_compile` が名前つきの error、検証を通さずに compiler を走らせても panic せず同じ error を記録 (変異: 検証の BellPull 行を外しても error のまま・記録を無くすと red・検証と `try_compile` の確認を両方外すと red) 本番の panic の site が 7 減る (unreachable 16 → 9)
- npm package の説明: `@alice-sdf/wasm` は npm registry に無い (`npm view` が E404) のに README と USAGE が `npm install @alice-sdf/wasm` を案内していた ⇒ `npm/` で `npm run build` してその folder を install する手順に直した USAGE の「74 primitive を全て」の記述も外し、package が出す API は `npm/README.md` の一覧を見るように変えた 併せて build 自体を直した: `npm run build` は crate 名 (`alice_sdf_wasm.*`) で出力していたが package.json は `dist/alice_sdf.js` を指しており、folder を install すると入口が無かった ⇒ 3 つの build script に `--out-name alice_sdf`、`module` を `--target web` の入口 `dist/alice_sdf.js` に (以前は `_bg.js` で入口ではない)、build の後に `npm/check-dist.mjs` が package.json の main / module / types と wasm の存在を確かめる (欠けたら fail、旧名の出力で red を確認) Node で folder を install して `require('@alice-sdf/wasm')` の球が原点 −1、x = 2 で 1 を返すことを確認
- `operations::smooth_blend_decode` は panic せず `Option` を返す: compiler が書かない核 / 演算の code を持つ `SmoothBlend` 命令 (BVH の命令は pub で書き換えられる) は、bytecode の refit が `RefitError::UnsupportedOpcode` で拒否し (bound を推測しない、`SdfNode` からの `refit_bvh` に戻る)、scalar / SIMD の評価は NaN を返す (核を推測した距離を返さない) 有効な code の結果は変わらない
- `heightmap_displacement`: 点が 2 つの軸で同じ大きさの所 (|x| = |y| 等、投影する面が替わる所) で値が不連続だった (面ごとの標本の差 × 振幅だけ跳ぶ、試験の map で 3.9e-2) 主成分の 1/16 以内にある軸の面を、主成分との差に比例した重みで混ぜる (`FACE_BLEND_BAND` = 1/16、重みは `max(0, |p_i| − (m − m/16))`) 境目で連続 (間隔 2e-5 で 2.2e-5)、帯の外は 1 面の値と bit で同じ、帯の中は混ぜた面の値の間 CPU / WGSL / GLSL / HLSL / bytecode で同じ法則 `eval_lipschitz` は従来どおり上界なし (変位した場は 1-Lipschitz でない) 試験 `tests/test_heightmap_tie_continuity.rs` (連続性、帯の外の bit 一致 17,548 点、帯の中の凸結合、tracing: 帯の中の |∇f| は面の上と同程度で、1/4 の step では面を越えない)、golden に帯を標本する行 `heightmap_face_tie_band` を足した (帯の幅を半分にする変異でその行が動く) Unreal の corpus を作り直した
- node data form の多角形 (頂点 9 以上の `Polygon2D`) の輪郭が module の定数配列のまま残っていた (`WgslShader::transpile_with_node_data` でも `alice_poly_v_*` を module に置いていた) 他の data と同じく node data buffer の範囲から読む 書き出す自己完結の text は従来どおり輪郭を text に持つ (同じ輪郭の多角形は 1 本の配列を共有する)
- GLSL の full render pipeline の主光源の影: 2 点だけ標本を取る近似 (`shadowProxy`、`N·L` を `pbrDirect` と二重に掛けていた) を、CPU の `raycast::soft_shadow` と同じ法則の `sdf_soft_shadow` (64 step の半影の推定) に置き換えた GLSL は `raycast::SOFT_SHADOW_GLSL` の 1 か所に置き、pipeline はそれをそのまま含める 試験 `tests/test_soft_shadow_glsl_parity.rs` (GPU と CPU を同じ 3721 本の光線で比べ最大差 1e-5 以内、照らされる・影・半影の各類が下限以上ある時だけ比較成立、半影の `k` を落とす変異で red、pipeline が共有の関数を呼ぶことの確認) を lavapipe の GPU parity step と preflight に追加
- `tests/test_shader_read_ranges.rs` の縮約差の測定: x86-64 では C++ を `-march=x86-64-v3` で compile し、`-ffp-contract=fast` が image の既定 target に依らず積和を融合するようにする (Ubuntu 24.04 の gcc の既定では融合せず差は 0、26.04 では融合して `big_smooth_stack` で 2.28e-7) その x86-64 の測定で `big_smooth_stack` の予算を 4 倍の規則のまま 9.1e-7 から 9.2e-7 にする CI は compiler と既定の target を表示する

- WGSL の module-scope 配列を 2047 要素ごとに分けて書く (W3C WGSL § 2.4 Limits の「配列の値構築式の要素数の上限 2047」、従来は全 dialect 共通の 16384) GLSL / HLSL は SPIR-V の命令長の上限による 16384 のまま 定数配列を実行時の index で読むと読む配列全体が関数変数へ写されるので、小さい chunk は 1 回の読みの写しも小さくする `tests/test_wgsl_array_constructor_limit.rs`: corpus の全木と 300 × 300 の高さ map の全 WGSL 形を naga で読み、配列の値構築式の要素数の最大が 2047 以下 (2048 で red) `tests/test_wgsl_chunk_ulp.rs`: 分け方の変更で GPU と CPU の差の最大が木ごとに増えない (wgpu の Metal では高さ map と loft の一部の点が 1 ulp 動く、Metal engine の経路では bit 一致) 分ける前の形 (16384 要素までの配列を 1 本の定数に書き、実行時の index で読むたびに naga が配列全体を写す) は llvmpipe で CI の時間に収まらないので (corpus の loft_faded 1 本で 19.5 分、高さ map で hosted runner が停止)、この比較は macOS レーン (wgpu の Metal) で行う (他では ignore、走った件数 2 未満・行が無い・比べた木 0 件で失敗) Linux の GPU レーンは要素数の上限の検査と `tests/test_module_array_chunks.rs` (分けた配列を GPU で読む) を走らせる
- `GpuEvaluator::new_dynamic` (wgpu と Metal): Dynamic mode の loft の行・stack の断面などのデータを module-scope の定数配列でなく node data buffer (binding 4) から読む 定数配列を実行時の index で読む形は llvmpipe で curve loft 1 本の compile に 12 GB 超を要した (node data buffer の形では 317 MiB) `update_params` の形の比較は shader の source に加えて node data を含める 和集合の外接球による飛ばしは parameter の更新で被演算子が動くので Dynamic mode では使わない (従来どおり) `tests/test_gpu_compile_memory.rs`: 子 process ごとの最大常駐メモリで、多角形を 4 から 16 に増やしても node data buffer の形は伸びず、node ごとの形は 1 から 2 で同じ数の node data buffer の形の 10 倍以上伸びること (計測が両者を見分けられることの確認、llvmpipe で node ごとの多角形は 1 / 2 / 4 個で 266 / 795 / 2889 MiB)、Dynamic の curve loft 1 本が job のメモリ予算 (3 GB) に収まることを確かめる (lavapipe の CI で測る、`/proc` の無い環境では測らない) Dynamic の shader が定数のデータ配列を宣言しないことは単体試験で固定する loft / stack の行は 1 呼び出し箇所化の後まで既知の欠陥として ignore
- GPU の結果を CPU が読む時、Vulkan で最初の読みが別の dispatch の古い値を返すことがあった問題: wgpu 24 は map した buffer に GPU の書込みから CPU の読みへの依存を記録しない ある device (Vulkan、driver 540.4.0) で 1 dispatch 16,384 点以上の時、64 byte 単位で別の batch の値が読めた `GpuContext::before_host_read` がその依存を evaluator / marching cubes / volume bake の読み戻しの前に記録する (wgpu が記録するようになったら外す) 試験 `tests/test_gpu_readback_volume.rs` (`ALICE_SDF_VOLUME_READBACK=1` の device lane)
- GPU 評価 (`GpuEvaluator::new` の node data buffer 形式): 和集合の押し出し多角形 (`Polygon2D`、unroll しない頂点数) を多角形ごとの配列と関数でなく 1 つの loop と 1 つの関数で評価する 400 個の和集合は多角形ごとに関数を持ち、Orin で pipeline 作成に 643 s、llvmpipe で 7.6 GB を使っていた (hosted CI runner が停止する) 葉ごとの値と変換・境界は buffer から読み、loop と葉ごとの呼出しは同じ bit 以前の literal の形とは ulp の差 (Metal で最大 6e-8、CPU との差は増えない) lavapipe レーンで多角形 oracle の peak RSS を 3 GiB 以下に保つ (`scripts/peak_rss.py`) loft と stack は従来の形のまま (別途)
- WGSL / GLSL / HLSL の module-scope 配列: 65532 要素を超える配列 (全身規模の loft は約 85000 値) を 1 つの定数で書いていたため、SPIR-V の 1 命令の word 数 (16 bit) が溢れて無効な module になり、Vulkan では device が失われていた (lavapipe で確認、naga は error を出さない) 16384 要素以下の配列に分け、1 つの関数で読む 値と読み出しの順は同じ `tests/test_module_array_chunks.rs` が SPIR-V の word 列を検査し、CI の lavapipe レーンで spirv-val を通す
- CI: `scripts/workflow_pipefail.py` (試験 `scripts/test_workflow_pipefail.py`、他の repo と同じ中身) が、pipe する `run` step が pipefail で走るかを全 workflow で確かめる server smoke と NPR benchmark の job、bake の Summary、ALICE-Law の block の step を `shell: bash` にした
- CI: `scripts/check_pipe_grep_q.py` を CI と `scripts/preflight.sh` で走らせる 該当 8 行 (`ci.yml` の server smoke 3、`preflight.sh` 4、`build-xcframework.sh` 1) は pipe をやめて here-string で読む pipefail の下で `grep -q` が先に終わると前段が SIGPIPE になり、見つかった行を無いと読むことがあった
- `GpuEvaluator` の wgpu 経路: 小さい workgroup size で device の dispatch 上限 (既定 65535 workgroup) を超える点数は validation の panic だった 新しい `GpuError::DispatchTooLarge` を返す
- `GpuEvaluator::from_wgsl` (`from_wgsl_async` / `from_glsl_compute` も) が wgpu 経路で workgroup size を 256 と決めて dispatch していた問題: shader の宣言が小さいと点の一部が評価されず 0 のまま `Ok` で返っていた (64 で 1000 点なら 256 点だけ) shader の宣言を読む (override は既定値、読めない・`main` が無い時は `GpuError::ShaderCompilation`)
- GPU の device を複数 thread で作成・破棄すると、ある driver (Vulkan / EGL) の内部で永久に止まる問題: `wgpu::Instance` を process に 1 個にし、device の作成と破棄を 1 つの lock で直列化 (`src/gpu_context.rs`、`tests/test_gpu_lifecycle_oracle.rs`)
- shader (WGSL / GLSL / HLSL / MSL / BlinkScript の共通出力) の twist: 角 `strength · y` を象限で `[−π/4, π/4]` 付近に縮約してから native の `sin` / `cos` を呼ぶ (WGSL は誤差を `[−π, π]` でだけ 2⁻¹¹ に抑える) `|strength · y| ≤ 2¹⁶ · π/2` で縮約後の角は `[−π, π]` の内側、回転は長さを `√2 · 2⁻¹¹` の内側で保つ (導出は出力の隣)
- 試験の台帳 `docs/oracle-status.md` は、実行される試験の 1 つの腕だけが既知の欠陥を許容する印 (`// KNOWN-DEFECT-ARM: known defect: <id>: …`) を「Known defect in one arm」として数えて載せる (`scripts/gen-oracle-status.py`、試験 `scripts/test_gen_status.py`)
- CI: Unreal の self-hosted job の作業 dir を matrix の job ごとに分けた (`E:\ci-work\ue5-<run_id>-<job-index>`) 同じ run の UE 5.7 と 5.8 の job が同じ dir を使い、片方の後片付けがもう片方の作業を消しうる形だった
- `MeshBvh::closest_triangle` / `closest_point` / `unsigned_distance`: 細長い三角形 (計算した外積は 0 でないが 3 点がほぼ一直線) で、最寄りの辺より遠い点を返すことがあった (単位の大きさの入力で距離² が最寄りの辺の 2.8 倍、誤った Voronoi 領域で答えていた) 領域を決める行列式が自分の丸め誤差の上界 (2^-19·(S·S' + S''·S''')、導出は `REGION_DET_ERR` の doc) 以下の時と、面の重みが点を動かしうる量が辺の式の量を超える時は、面の点 (重みがすべて 0 以上の時) と 3 辺の点の最寄りを返す どの答えも最寄りの辺の距離に 2^-19·(|ap|₁ + |bp|₁ + |cp|₁) を足した値を超えない (試験 `tests/mesh_bvh_sliver.rs`: 最悪の 3 例、200,000 件、高さ 2^-1 … 2^-40 の縦横比の掃引、細長い三角形の内側への問い合わせ 100,000 件) よく条件付けされた三角形 200,000 件の答えは 7 件が bit で変わる (境界のごく近くで、面の点と辺の点が ulp で入れ替わる)
- SIMD JIT (`JitSimdSdf` / `JitSimdSdfDynamic`) の `sin` / `cos`: `|x| ≥ 2¹³` の有限の lane は alice-det-math の scalar `sin` / `cos` (2d01c63f から double precision で還元) を呼び出して、その lane だけ置き換える これまでは det-math の単精度の還元を IR に写した式を全 lane に使い、det-math 2d01c63f の `simd::sin_cos` と遠い lane で bit が違った (twist の `y = 10⁴` で 1 ulp、`2²⁴` で別の値、`3·10³⁸` で NaN) 呼び出し先は法則そのもので写しを持たない (関数の address を `call_indirect` で呼ぶので、`JitCompiler` に渡す利用者の `JITModule` に symbol を足す必要はない) 試験 `tests/test_jit_sincos_det.rs` (呼び出しを外す変異と境を `2¹⁴` にする変異で red)
- scalar JIT (`JitCompiledSdf` / `JitCompiledSdfDynamic`) の twist / bend の `sin` / `cos`: SIMD JIT と同じ det-math の emitter (遠い lane は scalar の法則を呼ぶ) を splat した角度に使い lane 0 を取る これまでは `nearest` で 2π を引いた後の 9 / 8 次の Taylor 級数 (最大絶対誤差 4e-6 / 3e-5) で、法則の bit になる角度は無かった 試験 `the_scalar_jits_emit_det_math_sin_cos_bit_for_bit` (tree と bit 一致、2¹³ 以上の角度を含む、Taylor に戻す変異で 189584 件の不一致) scalar JIT の build は SIMD の flag を有効にする
- 試験が一時 directory を残さない Rust の試験は `tests/common/temp.rs` の `TempDir` / `TempPath` (drop で中身ごと消す、panic の unwind でも消える、process id と連番で毎回別の directory) を使い、`scripts/test_*.py` の 7 本は作った directory を interpreter の終了時に消す 以前は per-process の directory を消さずに残し (Rust 8 本、Python 7 本 1 回の実行で計 300 個以上)、失敗した試験は file も残した 共有の写し (ALICE-Law の表の行) の試験 5 本はこの repo では変えない
- ALICE-Law G3: WGSL / GLSL / HLSL の二次ベジェの閉形式 (`sweep_bezier` の template と bezier の helper)、VRChat package の `AliceSDF_Include.cginc`、Unreal の corpus の shader は `sqrt(-p)` (`p = ky - kx * kx`) の代わりに `sqrt(kx * kx - ky)` を書く GPU の driver が積和を縮約すると以前の形は積和の結果全体の符号反転になっていた 縮約しなければ bit は同じ (`tests/test_gpu_law_parity.rs`・`tests/test_msl_metal_oracle.rs`) `scripts/shader_fma_guard.py` (src/ の全文字列 literal と、repo が配る全 shader file) と `tests/test_shader_no_fused_multiply_add.rs` (全 backend の出力) は、積和の結果全体の符号反転 (直接と、積和を代入した名前の符号反転) も検出する G3 を pass にした
- 文書: `vrchat-package/README.md` と `README_JP.md` のライセンスの link を同梱の `vrchat-package/LICENSE-Proprietary` に向けた (存在しない `LICENSE.md` を指していた) `docs/USAGE_JP.md` の v1.3.0 の変更点から以前のライセンス名の行を外した
- CI: `tests/test_metal_library_from_source_only.rs` は `cargo metadata --locked --offline` を読み、全 platform の依存を解決するので、cache に無い crate (Windows だけの `anstyle-wincon` 等) があると落ちていた main でも潜在しており、cache が温かい時だけ通っていた test job (全 OS) と mobile job は `cargo test` の前に `cargo fetch --locked` を走らせ、preflight にも同じ step を足した Linux の test job は空の cargo home で offline の lookup が失敗し、fetch の後に成功することを確かめる
- CI: `scripts/test_public_text.py` の `Planted` は、pin が設定 (`.public-text.toml`) を承認する 3 行目 `config-sha256` を持つ repo で 4 件失敗していた (pin を写したが設定を写さず、検査器が「config-sha256 が合わない」と報告した) `Planted` は pin から検査器 (`rev` と `sha256`) だけを取り、repo の設定は写さない (設定は repo 自身の file の行を名指すので、別の tree では成り立たない) 新しい `SettingsApproval` が 3 行の pin と自前の設定を置き、承認された設定は 0 件、承認と違う設定・無い設定は finding、`Planted` の形は検査器だけを残すことを確かめる (設定の有無によらずどの repo でも走る)
- `io::vdb` の密 grid の読み込みで、file の解像度から求める cell 数と byte 長を桁あふれ検査付きで計算する 解像度が約 1.6e6 を超える header は debug で panic、release で長さが巻き戻って大きさの検査を通り buffer の外を読んでいた 今は `IoError::InvalidFormat`
- `svo::SvoChunk` の本体の読み込みで、bytes の node 数から求める長さを桁あふれ検査付きで計算する 32 bit の target (wasm32) では node 数が 2^27 以上の時に長さが巻き戻って大きさの検査を通り、node の配列の外を読んで panic していた 今は `IoError::InvalidFormat` (`SVO chunk: truncated body`) CI と preflight は SVO chunk の識別子の試験 (`svo_chunk`) を feature `svo` で別に走らせ、3 件未満で失敗する
- JIT (scalar と f32x4) が union / intersection / subtraction と各 primitive の max / min を Cranelift の `fmax` / `fmin` にしていたため、片方が NaN の時に NaN を返し (Law はもう一方)、subtraction では符号つきの NaN (`0xffc00000`) を返していた `src/compiled/jit/law_ops.rs` で Law の規則を出す 試験 `tests/test_law_nan_operands.rs` (tree / bytecode / f32x8 / 両方の JIT の bit を比べる) と corpus の NaN の 3 行 (golden と parity) / `scripts/det_math_guard.py` の canary 試験 `scripts/test_det_math_guard.py`
- texture-fit の f64 の和 2 つ (`spectrum` の行と列の spectrum の和、`fitting` の cost の chunk ごとの誤差の和) が rayon の分割の仕方に依存し、thread 数で最後の bit が変わっていた 並列に計算した値を index の順に集めてからその順に足す (試験 `the_energy_sums_are_in_index_order_on_every_thread_count` / `the_cost_is_summed_in_chunk_order_on_every_thread_count`、1 / 2 / 3 / 8 thread を順の和と bit で比べる)
- GPU の unit test 6 本 (`gpu_eval` の `test_gpu_eval_*`、`gpu_marching_cubes` の `test_gpu_mc_*`) が adapter の有無しか見ず、adapter はあるが device を作れない環境 (`Parent device is lost`) で `unwrap` が panic していた device の作成まで試す `src/lib.rs` の `gpu_test_support::gpu_ready` で判定し、走ったか飛ばしたかを `gpu-test: ran` / `gpu-test: skipped` の行で残す 飛ばした test も libtest では `ok` なので、CI の lavapipe の job は `ALICE_SDF_REQUIRE_GPU=1` で飛ばしを失敗にし、`scripts/gpu_test_count.py` (試験 `scripts/test_gpu_test_count.py`) で 6 本が走ったことを数える 他の runner では走った数と飛ばした数を log に出す
- python / godot / wasm の binding に、どの clippy run も compile していなかったため残っていた lint を直した (`Self` の使用、`const fn`、doc の無い wasm の関数、不要な `to_vec`) godot-rust の macro が展開する code の lint は理由つきで `src/godot/mod.rs` で許可した
- CI: `fuzz.yml` / `hlsl-dxc.yml` の on.push から paths filter を外し、`scripts/changed_paths.py` (ALICE-Crypto と同一) と `.github/paths/<workflow>.txt` で実行可否を決める changes job と gate job に移した 新しい `ci/**` branch の最初の push で head の commit が対象 path に触れないと run が作られていなかった CI と preflight で `scripts/test_changed_paths.py` と `scripts/changed_paths.py sync` を実行する
- CI: 着地の可否を決める `oracle-status.yml` / `wiring-status.yml` / `security-audit.yml` を `ci/**` でも走らせる (main だけだったので、ci/ の commit は着地の前にこれらを通っていなかった) on.push の paths を外して changes job と gate job に移し、oracle-status / wiring-status には workflow_dispatch を足した security-audit の coverage は continue-on-error を job から step に移し、失敗を warning の注釈で出す self-hosted の runner で走る `unity-sdf-universe.yml` / `unity-vrchat.yml` / `unreal.yml` も `ci/**` で走らせるが、この repository への持ち主自身の送信だけに限る (changes job の判定と各 job の `if:` が repository / actor / triggering actor を要求する、workflow_dispatch は置かない、concurrency は workflow と ref ごとで走行中の run を打ち切らない) `scripts/self_hosted_guard.py` (試験 `scripts/test_self_hosted_guard.py`) が self-hosted の全 job にこの条件があることを CI と preflight で確かめる `scripts/workflow_concurrency.py` の self-hosted の例外は、changed_paths.py の changes job と gate job が hosted runner でも認める
- CI: `unity-vrchat.yml` / `unity-sdf-universe.yml` の changes job と gate job の shell を bash にした (workflow の既定の shell が pwsh で、changes job の判定の step が動かなかった)
- CI: `semver-checks.yml` を手動起動 (workflow_dispatch) だけにした changes job と gate を外し、`.github/paths/semver-checks.txt` を消した preflight の full 実行は同じ command を走らせる
- `mesh::dual_contouring` (全 topology): max 側の最後の格子の層の辺 (`x = res - 1` など、4 つの cell がそろう辺) の quad を作っていなかったので、max の境界から 1 cell 以内に来る形に穴が開いていた (半径 0.75 の球を (0.2, 0.2, 0.2) に置き ±1 / 解像度 8 で開いた辺 48) min 側と同じく作るようにした (DC-LAST-LAYER-001)
- npm package (`@alice-sdf/wasm`) の `npm/README.md` が `examples/wasm-demo` に無い API (`SdfEvaluator.sphere` / `to_mesh` / `to_wgsl` 等) を説明していた wasm-pack が build する `examples/wasm-demo` の `#[wasm_bindgen]` export (`SdfEvaluator` / `SdfType` / `Raymarcher` / `SoABuffer` / `generate_instanced_wgsl` / `benchmark_eval`) に書き直した 同 crate の `SoABuffer` の doc の例が存在しない `x_buffer()` を呼んでいたので `x_ptr()` と wasm の memory の view にした CI (wiring-guard、全 OS) と `scripts/preflight.sh`: `scripts/npm_readme_symbols.py` が README の JavaScript の例・API の節と crate の doc の JavaScript の例が使う名前 (import / `new X(` / `X.fn(` / method / enum の variant / 関数) を `#[wasm_bindgen]` の export と突合する (比較 0 件で fail、試験 `scripts/test_npm_readme_symbols.py` は 1 か所ずつ存在しない名前を植えて red を確かめる)

### Security
- bindings/bevy/alice-sdf-bevy: dev-dependency の bevy を既定の feature から example に要るものだけに絞る (3D の camera / light / mesh、窓、tone mapping の LUT) `bevy_text` (cosmic-text / fontdb 経由の ttf-parser、RUSTSEC-2026-0192) と `wayland` (winit の CSD 経由の ab_glyph / ttf-parser) と `zstd_rust` (ruzstd 0.8、RUSTSEC-2026-0344) が外れ、LUT の zstd 展開は `zstd_c` で行う Wayland は winit の `wayland-csd-adwaita-notitle` で残し、Linux の Wayland では窓枠の題名の文字だけが描かれなくなる lock は 113 package の削除と zstd / zstd-safe / zstd-sys の追加だけ、library 側の依存は変わらない
- serde / serde_core / serde_derive を 1.0.229 から 1.0.230 へ (1.0.229 が取り下げられた、Cargo.lock 8 個、他の依存は動かしていない)
- serde_json を 1.0.154 から 1.0.157 へ (RUSTSEC-2026-0649 / RUSTSEC-2026-0650、Cargo.lock 8 個すべて、他の依存は動かしていない)
- RUSTSEC-2025-0141 (bincode、保守されていない) の ignore を `deny.toml` / `security-audit.yml` / preflight の `cargo audit` から外した (bincode が依存の graph から消えた)
- `scripts/lock_audit.py` と試験を追加し、security-audit の audit job を root の lock だけの cargo audit から追跡している全 `Cargo.lock` (8 本) への cargo audit に置き換える 脆弱性と unmaintained / unsound の通知で fail、受け入れは `.cargo/audit.toml` の行だけ: paste 1.0.15 (RUSTSEC-2024-0436) を 2027-03-09 まで、basic-toml 0.1.10 (RUSTSEC-2026-0374) を uniffi-wrapper の lock に限り 2027-03-09 まで、bincode 2.0.1 (RUSTSEC-2025-0141) を clippy-lib-canary の lock に限り期限なし (canary が意図して呼ぶ) preflight も同じ手順に、path の一覧に全 lock と `.cargo/audit.toml` を足す
- `mobile/uniffi-wrapper`: uniffi を 0.28 から 0.33 へ (wrapper の Cargo.lock のみ、コードの変更なし) lock から bincode が無くなる basic-toml は uniffi_bindgen が使う askama 0.16 経由で残る Swift / Kotlin の binding は 0.33 の `uniffi-bindgen generate --library` で生成できることを確かめた

## [7.0.0] - 2026-10-17

### Migration (6.x → 7.0.0)
- library の内部で glam のベクトルの `min` / `max` / `clamp` / `min_element` / `max_element` を Law の規則 (大きさが同じ 0 は -0 < +0、NaN はもう一方を返す) に置き換えた 利用者の code の変更は要らないが、0 の成分や NaN を含む入力では bounds や距離の 0 の符号が 6.x と変わることがある
- `UvChart::uv_coords` は `BTreeMap` になった `HashMap` を前提に `entry` 以外の API を使っていた code は型を合わせる 反復は頂点番号の昇順になる
- `incremental::ParamId` は `Ord` を持つ (追加のみ)
- 保存した値や出力を alice-sdf の算術の識別子で照合する時は `SDF_SEMANTICS_ID` と `check_sdf_semantics` を使う 6.x の識別子は `PREVIOUS_SDF_SEMANTICS_IDS` に入っていて、`SemanticsCheck::VerifiedPrevious` を返す
- Law の経路で評価の cache を使う時は `ExactEvalCache` を使う `cache_bridge::SdfEvalCache` (feature `sdf-cache`) はそのまま使えるが、Law の保証の外 (格子に量子化し、追い出しの順が実行ごとに変わる)
- mesh の簡略化 / decimate / UV 展開 / manifold の修復 / chunk の cache の出力は、HashMap の反復順に依存しなくなったので 6.x と頂点や三角形の並びが変わることがある 並びを保存して比べていた場合は作り直す
- 書き出した file は意味の識別子を持つ (STL の header、3MF の metadata、FBX の `Creator`、OBJ / PLY / USD / STEP / IGES の comment か header、glTF の `asset.extras`、DDS の予約 dword、raw の volume は隣の `<path>.semantics`、`.asdf` は版 2 の header) byte で比べていた出力は変わる 識別子は `provenance::read` / `check_sdf` で読む 呼び出し側の識別子で書くには `*_with_provenance`、mesh を作った program の識別子をこの crate の識別子の横に置くには `*_with_stamp` (STL / 3MF / FBX、`provenance::read_with_producer` で両方を読む)
- `.asdf` は版 2 で書く `load_asdf` は 6.1.0 以前が書いた版 1 の file を `IoError::Unpinned` で拒む 読むには `load_asdf_unverified` を使い、返る `Checked` の `StoredSemantics::Unpinned` を確かめてから `into_parts` で取り出す 書き直すと版 2 になる
- `IoError` は `#[non_exhaustive]` になった `match` には `_` の腕を足す 新しい腕は `SemanticsMismatch` / `Unpinned`
- `AsdfHeader::to_bytes` は `Vec<u8>`、`from_bytes` は `&[u8]` を取る (版 2 の header は 48 byte、`ASDF_HEADER_LEN`)

### Changed
- 版を 7.0.0 にした (下の **Breaking** の各項目、移行は上の Migration) bindings (Cinema 4D / Houdini / Maya / Nuke の `__version__`、three.js と npm の package.json、Unreal plugin の VersionName) と文書の install 行を同じ版にした
- **Breaking** ALICE-Law G10: Law の経路の評価 cache は `ExactEvalCache` (`src/eval_cache.rs`、新規) 点の bit 列を key にするので別の点の値を返さず、順序付きの map で hasher も seed も持たず、挿入順 (FIFO) で追い出す 同じ操作列は同じ hit と中身になり、thread の割り込み方で値は変わらない `cache_bridge::SdfEvalCache` (feature `sdf-cache`、AGPL の alice-cache) は Law の保証の外と文書に明記した (格子に量子化するので別の点の値を返しうる、追い出しが alice-cache の乱数 seed に依存する) 既定の build の依存がすべて許容的な licence であることを `scripts/default_dependency_licenses.py` で確かめる (CI の wiring-guard job、preflight)
- **Breaking** ALICE-Law G6: alice-sdf 自身の識別子 `SDF_SEMANTICS_ID` (`src/semantics.rs`) を足した `tests/test_det_golden.rs` の golden 表 155 行の digest、max / min と 2 回丸めの `mul_add` の規則、`alice-det-math` の識別子を、`alice-det-math` と同じ手順で畳み込む det-math の世代ごとの表 `SDF_SEMANTICS_BY_DET_MATH` から引き、表に無い世代は compile が止まる 値は 15107959… (det-math 0.5.1) 6.1 までが自身の識別子として出していた det-math の識別子 (85e08846… / 135c407d…) は `PREVIOUS_SDF_SEMANTICS_IDS` に入れ、`check_sdf_semantics` は `VerifiedPrevious` と読む `SEMANTICS_ID` の再 export は `alice-det-math` の識別子として残す 距離を保存・識別する呼び手は `SDF_SEMANTICS_ID` を記録する
- **Breaking** ALICE-Law G2 / G13: glam のベクトルの `min` / `max` / `clamp` / `min_element` / `max_element` (lane ごとに `f32::min` / `f32::max` を呼び、同じ大きさの 0 の符号が target 依存) を library から外し、`LawMinMax` / `LawVec` (lane ごとに `law_min_f32` / `law_max_f32`、lane の畳み込みは lane の順) にした 96 箇所 (Linux の feature 一式で 92、`src/wasm.rs` の f32 で 4) library の clippy 設定は glam の 7 型の 5 method を禁じ、canary は 47 の形をすべて検出する wasm32 の library も同じ禁止で lint する
- **Breaking** ALICE-Law G13: 出力の順序を HashMap / HashSet の反復順に依存させない `mesh::simplify` の cluster、`decimate` の近傍と頂点ごとの三角形、`uv_unwrap` の chart の隣接を順序付きの集合にし、`UvChart::uv_coords` を `BTreeMap` にした `manifold` の境界辺、`ChunkedMeshCache::update_sdf_hash` / `cached_chunks` / `dirty_chunks` / `persist_dirty` は (x, y, z) の順に並べる `mesh_to_sdf` の辺の集合 (capsule と長さの和) を順序付きにし、`svo::streaming` の追い出しは同じ access 時刻を id で決める `ParamDependencyIndex` は `ParamId` の順 (`ParamId` に `PartialOrd` / `Ord` を足した) で、`dirty_instructions` の順は決まった 並列の bounding box (`compute_aabb`、lightmap) は Law の max / min で畳むので thread 数に依らない
- **Breaking** ALICE-Law G8: 書き出した file に、保存した bytes の意味の識別子 (32 byte、既定はこの crate の `SDF_SEMANTICS_ID`) を入れる 対応済みの形式の出力は byte が変わる: binary STL の 80 byte の header (`ALICESDF`、版 1、識別子、残りは 0 で `solid` から始まらない producer の識別子を渡した時だけ版 2 にして bytes 48..80 に置き、41..48 は 0)、ASCII STL の solid 名 (`solid alice:semantics_id=<64 桁の hex>`、producer があれば ` alice:producer_semantics_id=<hex>` が続く)、3MF の `3D/3dmodel.model` の名前空間つき metadata (`alice:semantics_id`、producer があれば 2 つ目の `alice:producer_semantics_id`、`xmlns:alice`)、FBX (binary と ASCII) の `FBXHeaderExtension` の `Creator` (`ALICE-SDF alice:semantics_id=<hex>`、producer は `Creator` と別の `ProducerSemanticsId`)、OBJ と付随する MTL の先頭の comment (`# alice:semantics_id=<hex>`)、PLY (binary と ASCII) の header の comment (`comment alice:semantics_id=<hex>`)、glTF (`.glb` / `.gltf` / meshopt で圧縮した `.glb`) の `asset.extras` (`{"alice:semantics_id": "<hex>"}`)、USD (`.usda`) の layer の `customLayerData`、STEP の `FILE_DESCRIPTION` の 2 つ目の文字列、IGES の Start section の 2 行 (`alice:semantics_id=` と 64 桁の hex、つなげて読む)、DDS 3D texture の header の予約 dword (tag `ALSD`・版 1・識別子)、header の無い raw の volume は隣の `<path>.semantics` (`alice:semantics_id=<hex>`) 残りの書き出し関数は `scripts/provenance-pending.txt` にあり、順に対応する
- **Breaking** ALICE-Law G8: `.asdf` を版 2 にした 16 byte の header の後に 32 byte の意味の識別子を置く (header は 48 byte、`ASDF_HEADER_LEN`) `AsdfHeader` に `semantics_id: Option<[u8; 32]>` を足し、`to_bytes` は `Vec<u8>` を返し、`from_bytes` は `&[u8]` を取る `load_asdf` は識別子を `check_sdf_semantics` で確かめ、この crate の識別子でも以前の識別子でもなければ `IoError::SemanticsMismatch` (両方の識別子を示す)、識別子の無い版 1 の file (6.1.0 以前が書いたもの) は `IoError::Unpinned` で拒む 版 1 は明示の `load_asdf_unverified` が読み、`Checked<SdfTree>` (値と `StoredSemantics::Unpinned` の組) で返す
- **Breaking** `IoError` を `#[non_exhaustive]` にし、`SemanticsMismatch` / `Unpinned` を足した
- **Breaking** `provenance::Accepted` を `StoredSemantics` (`Current` / `VerifiedPrevious` / `Unpinned`、他の ALICE crate の保存形式と同じ 3 つ) にした

### Added
- CI: README の ALICE-Law 節の検査 (law-readme-block.yml) を preflight でも同じに走らせる `scripts/law_readme_block_check.py` と試験 `scripts/test_law_readme_block_check.py` を足した (ALICE-DB と同じ中身の共有 file、workflow の check の引数と節の pin の生成器を使い、比較 0 件・件数の行なし・pin が無い・fetch の失敗は失敗、未 commit の入力は検査していないと表示) 試験は CI と preflight で走る
- 試験 `tests/test_law_minmax_ties.rs` (点から作る bounds が (+0, -0) / (-0, +0) で Law の符号、NaN の lane を飛ばす、1 / 2 / 3 / 8 thread で同じ bounds、lightmap の UV も thread 数に依らない、primitive の距離を 0 の成分の点で bit 固定)
- CI: ALICE-Law G4 / G5 / G14 `.github/workflows/release-profile.yml` が bit 一致の試験 (`tests/test_det_golden.rs` / `test_det_parity.rs` / `test_det_near_zero_parity.rs` / `test_det_near_zero_probe.rs`、jit の試験は jit feature で) と `tests/float_environment.rs`、Law の max / min の unit test を release profile で x86_64 と aarch64 に走らせ、各 log を `scripts/libtest_count.py` で最低件数と照らす fast-math・native CPU・x87 の flag を build 設定から探す `scripts/build_config_guard.py` (wiring-guard job、3 OS) と、rustc に実際に渡る flag を読む `scripts/build_flags_check.py` (release-profile.yml) を足した 2 本と試験、`tests/float_environment.rs` は ALICE-DB と byte 一致 preflight にも同じ step を足した
- `provenance` module (公開の追加はこの module と下の 4 関数): `Provenance` (`sdf()` はこの crate の `SDF_SEMANTICS_ID`、`new(id)` は呼び出し側の識別子)、`ProvenanceError` (`Io` / `Missing` / `Unreadable` / `Mismatch`)、`read(path)` / `from_bytes` (STL / 3MF / FBX から識別子を読む、3MF は圧縮していない entry だけを読み、圧縮された entry は `Unreadable`)、`check(path, &expected, previous)` (現在の識別子か、呼び出し側が確かめた以前の識別子の一覧 `previous` のどれかなら `Accepted::Current` / `Accepted::VerifiedPrevious`、どちらでもなければ `ProvenanceError::Mismatch` が両方の識別子を hex で示す)、`check_sdf(path)` (この crate の識別子 `SDF_SEMANTICS_ID` と、まだ再現する以前の識別子 `PREVIOUS_SDF_SEMANTICS_IDS`、`check_sdf_semantics` と同じ規則)、`Stamp` (`primary` は `*_with_provenance` と同じ欄、`producer` は別の欄、`sdf_with_producer(id)` / `new(primary, producer)`、producer の無い stamp は `*_with_provenance` と同じ bytes)、`read_with_producer` / `from_bytes_with_producer` (両方の識別子を返す)、`check_producer(path, &expected)` (producer の欄だけを比べ、無ければ `ProducerMissing`、違えば `ProducerMismatch` が両方を示す)、定数 `KEY` / `PRODUCER_KEY` / `NAMESPACE_3MF` / `STL_MAGIC` / `STL_HEADER_VERSION` / `STL_HEADER_VERSION_PRODUCER` 使用例 `examples/provenance_check.rs` (書き出した STL / 3MF の識別子を読んで確かめ、別の識別子の file を拒む) 書き出し関数 `export_stl_with_provenance` / `export_stl_ascii_with_provenance` / `export_3mf_with_provenance` / `export_fbx_with_provenance` / `export_stl_with_stamp` / `export_stl_ascii_with_stamp` / `export_3mf_with_stamp` / `export_fbx_with_stamp` / `export_obj_with_provenance` / `export_ply_with_provenance` / `export_glb_with_provenance` / `export_glb_bytes_with_provenance` / `export_gltf_json_with_provenance` / `meshopt_gltf::export_glb_meshopt_bytes_skinned_with_provenance` / `export_usda_with_provenance` / `step::export_step_with_provenance` / `iges::export_iges_with_provenance` / `validity::export_step_validated_with_provenance` / `volume::export::{export_raw, export_raw_with_mips, export_dds_3d, export_dds_3d_distgrad}_with_provenance` (従来の関数は `Provenance::sdf()` で呼ぶ) `provenance::sidecar_path` と `DDS_TAG` も公開する `save_asdf_with_provenance` / `load_asdf_unverified` / `AsdfHeader::with_provenance` / `provenance::Checked`、試験は 6.1.0 が書いた `.asdf` (`tests/fixtures/provenance/tree_v1.asdf`) を既定の読み込みが拒み、明示の読み込みが `Unpinned` で返すことを確かめる 試験は独立の glTF parser (`gltf`、dev-dependency) が `.glb` / `.gltf` を読むことも確かめる 試験 `tests/test_provenance.rs`: 各書き出し関数で識別子が読み戻せること、違う識別子を `check` が両方の値で拒むこと、この crate の importer と独立の STL parser (`stl_io`、dev-dependency) が file を読めること、3MF の metadata の名前空間の宣言と位置、stamp の 2 つの識別子が欄を入れ替えずに読み戻せること (両方の割り当て)、producer の無い stamp が `*_with_provenance` と同じ bytes になること、版 2 の binary STL header の配置と全 0 の producer が「無し」と区別されること、ASCII STL で producer の key だけの solid 名を識別子と読まないこと、`stl_io` / `fbxcel` が stamp の file を読めること
- CI (G8): `scripts/provenance_writers.py` (試験 `scripts/test_provenance_writers.py`) が `src/io` ・ `src/volume/export.rs` ・ `src/svo/streaming.rs` ・ `src/mesh/lod_persist.rs` ・ `src/validity.rs` の公開の書き出し関数 (現在 44) を数え、それぞれが `tests/test_provenance.rs` の往復の試験にあるか、未対応の一覧 `scripts/provenance-pending.txt` にあることを確かめる 関数の数は一覧の `expected-writers` で固定し、増減・往復の試験の無い新しい関数・一覧に残った対応済みの関数・0 件はどれも失敗 CI の wiring-guard job (3 OS) と preflight

### Fixed
- CI: `scripts/version_sync.py` と `scripts/readme_sync.py` が README の生成された ALICE-Law の block (`law-integration:begin` から `end` まで) の中の行を install 行として版を比べていた block は自動生成なので比べる対象から外す (試験は両方の `test_the_generated_law_block_is_not_an_install_line`)
- CI: `scripts/cargo_output_parser_check.py` が、escape 文字を名前に入れて (`ESC = "\x1b"` と `{ESC}[`) 色付きの出力を作る試験を色の sample が無いと誤って判定していた 名前を通した sample も数える (使われない名前だけでは数えない)
- binary FBX (`export_fbx` の `FbxFormat::Binary`) が仕様どおりの file でなかった: 入れ子の node の end offset を node の先頭からの長さのまま書いていた (FBX は全 node で file 内の位置を要求する、top level だけを直していた) のと、file 末尾の footer が無かった 独立の FBX parser (`fbxcel`、dev-dependency) が `FBXHeaderExtension/FBXHeaderVersion` で `NodeLengthMismatch` を返していた 入れ子の node も位置に直し (`absolutize_fbx_node`)、footer (ID・16 byte 境界までの 0・版・0 の 120 byte・magic) を書く 試験 `tests/test_provenance.rs` の `an_independent_fbx_parser_reads_the_binary_fbx` が file 全体と footer を読む (直す前は失敗、入れ子を直さない変異と magic を書かない変異でも失敗する)

## [6.1.0] - 2026-10-16

### Added
- `tight_aabb::analytic_aabb` が `PolarRepeat` / `Twist` / `Taper` / `IcosahedralSymmetry` / `OctantMirror` と primitive の `Diamond` / `HexPrism` / `Ellipsoid` を `Bounded` で返す (従来は `Unsupported` で interval 探索に落ち、歯車・花瓶・対称体の box が探索範囲いっぱいになった) `PolarRepeat` と `Twist` は Y 軸まわりの回転なので子の高さ範囲と軸からの最大半径 (回転体の子はその円板の半径、それ以外は box の最遠の角) の円柱の box `Taper` は子の box に高さ範囲での `1 - y·f` の最大・最小を掛け、`reach` を持つ時に限り水準が正の場合も評価器自身の cone / slab で覆う (特異面 `1 - y·f <= 0` が範囲に入る taper は `Unsupported` のまま) `IcosahedralSymmetry` は子の box の最遠の角の norm の立方体、`OctantMirror` は成分の最大絶対値の立方体 `PolarRepeat` の `count == 0` と有限でない `Twist` は `Unsupported` 回転は近似 `sin_cos` なので半径に相対 1e-4 の余裕を足す 試験は `tests/test_tight_aabb_fold_oracle.rs` (閉形式の box、格子と種入り乱数で解の全点が box 内、変異 24 件が赤)
- `alice-law-conformance.toml`: ALICE-Law の G1-G14 の各 gate の状態と根拠 (未達の gate は `fail-known` と箇所) README の ALICE-Law integration の表を同じ revision で再生成
- CI: libm を直接依存に足した時に G1 の禁止 (clippy.toml の `libm::` path と `scripts/libm_ban_check.py`) が無ければ失敗する検査 `scripts/libm_dependency_guard.py` (試験 `scripts/test_libm_dependency_guard.py`) を wiring-guard job (3 OS) と preflight に追加 (ALICE-DetMath と byte 一致)

### Removed
- Android sample (`mobile/samples/android-compose`): commit していた build 済みの `.so` 4 本と UniFFI の Kotlin bindings を外した (build した machine の path が入り、今の `build-aar.sh` が作る library 名とも食い違っていた) README の「ビルド方法」で作る (`cargo-ndk` と Android NDK が要る) 生成先は `.gitignore` 済み

### Changed
- 版を 6.1.0 にした `tight_aabb::analytic_aabb` が扱う形を広げた (上の Added) 追加だけで、`cargo semver-checks` は 6.0.0 に対して consumer の feature の組すべてで互換でない変更 0 件
- CI: self-hosted runner で動く `unity-sdf-universe.yml` / `unity-vrchat.yml` / `unreal.yml` から `workflow_dispatch` を外した main への push (path filter つき) では従来どおり走る 手動での再実行はできなくなった (再実行を戻すには必須 reviewer つきの environment を先に置く) `unreal.yml` の pull_request は fork からの PR を除く条件のまま
- Cargo.toml のコメントの文言を整えた
- CI: 公開する text の検査器の pin (`.github/public-text-pin`) を ALICE-Law の新しい revision に上げた
- CI (決定論 G10): `clippy.toml` で時計と OS 由来の乱数の読み取りを禁止した (`disallowed-methods` に `std::time::Instant::now` / `Instant::elapsed` / `SystemTime::now` / `SystemTime::elapsed` / `RandomState::new`、`disallowed-types` に `RandomState`) `elapsed` は `::now()` と同じく時計を読む `duration_since` は保持済みの 2 値の引き算なので対象外 `.github/clippy-lib/clippy.toml` を再生成し、`scripts/clippy-lib-canary` に 5 形を足して clippy が各々に診断を出さなければ失敗する CLI (`src/bin/main.rs`) と `examples/bake_assets` / `examples/gpu_eval` のタイミング表示、`tests/test_degenerate_input_oracle.rs` の時間上限は 1 呼び出しずつ理由付きで許可し (出力 byte には入らない)、`cmd_bench` の関数単位の許可は外して入力点の三角関数と計時を別々に許可した library のコードに時計・乱数の読み取りは無い ただし `alice-law-conformance.toml` の G10 は fail-known にした `sdf-cache` feature の公開型 `cache_bridge::SdfEvalCache` (`src/cache_bridge.rs:47`) が包む alice-cache 0.2.0 は hasher の seed を `ahash::RandomState::new()` で OS 由来の乱数から取るので、同じ入力でも追い出される key が実行ごとに変わり、同じ cell の別の点の値が返ることがある 根本の修正は alice-cache の seed を決定的にすること
- CI: root の Cargo.lock を追跡するようにした golden の試験は解決した alice-det-math の識別子を固定するので、依存の新しい版が出るたびに main の CI が黙って落ちないよう、記録した版で build する 利用者と同じく lock 無しで解決した場合は、Security & Hygiene の package integrity が展開した .crate から lock を外して `cargo check --all-features` し、alice-det-math が解決されたことを確かめる
- alice-det-math の要求を 0.5.1 に上げた Cargo.lock を追跡しないので CI は公開済みの 0.5.1 を解決し、`SEMANTICS_ID` が 135c407d… から 85e08846… に変わって `tests/test_det_golden.rs` の識別子の pin が落ちていた 識別子を記録し直し、0.5.0 の識別子が `PREVIOUS_SEMANTICS_IDS` に残ることを試験で固定した corpus の各 node の hash は変わらない
- CI: build した library と実行形式 (名前が `.so` / `.dylib` / `.a` / `.aar` / `.dll` / `.lib` / `.exe` / `.wasm` / `.node` で終わる (大文字小文字を問わない) か `.xcframework` の中にある、または ELF / Mach-O / PE / WebAssembly / `ar` のheader を持つ file) を tracked にしない検査 (`scripts/tracked_binaries.py`) を追加 例外は `.github/tracked-binaries.txt` に理由付きで書き、書いた path だけが例外になる 読めない tracked file と走査 0 件でも失敗する CI と preflight で走る
- CI: 公開する text の検査を ALICE-Law の検査器で行う `.github/public-text-pin` の revision の `scripts/public_text_check.py` を SHA-256 を確かめて取得し、全 tracked file の path と本文、送られた commit の message・追加行・追加 path を読む (`scripts/public_text.sh`、`.github/workflows/public-text.yml`、preflight) 比べる対象が無い時と pin・base が読めない時も失敗する
- `scripts/docs_lint.py`: 語の一覧 (作業の進め方の語の正規表現と SHA-256 で持つ非公開の名前) を外し、CHANGELOG の構造の検査だけを残した 同じ語は ALICE-Law の検査器がすべて検出する (正規表現の候補 58 件の入力をすべて検出し、名前の hash 31 件はすべて検査器も持つ) README の ALICE-Law integration の表 (G12) を再生成 語の検査は `Public text` workflow の ubuntu の job だけで走る (以前は docs_lint が test matrix の 3 OS で走っていた、検査は文字列の照合で OS に依らない)
- `TightAabbConfig::preset_large` の doc comment を、他の crate の関数名を挙げない書き方にした
- CI: 公開 API の互換性の検査を `.github/workflows/semver-checks.yml` (`scripts/semver_gate.py`、ALICE-Law / ALICE-DB / ALICE-Analytics / ALICE-Edge / ALICE-Zip / ALICE-Sync / ALICE-DetMath と同一) に置き換えた crates.io の最新の alice-sdf を baseline にし、組は ALICE-Law release-train.toml の [crate.alice-sdf] を `.github/semver-gate.toml` にそのまま写した (`python` 以外の 30 feature、`python` は cargo check) ほかに既定・既定なしの 2 組 どの組にも入らない feature があれば失敗する 版が公開済みの 6.0.0 と同じ間は次の最小の版 6.0.1 として検査する 旧 job (security-audit.yml、`font` / `godot` / `python` を外した 1 組で比較件数を読む) と、その件数の抽出を固定していた `scripts/test_semver_checks_count.py` は外した

## [6.0.0] - 2026-10-13

### Fixed
- SIMD / SIMD-JIT の内部 `sin_cos` の範囲還元を 0.5 に合わせて書き直した 最近傍整数を `trunc(t + copysign(0.5, t))` で求め (`x·2/π` が整数+½ になる量子化の境で `f32::round` と割れる既存の JIT の丸めの差を解消、この差は 0.5 以前から存在した)、`two_prod` + `PIO2_4` の 4 分割を使い、`±0` を素通しする これで scalar / SIMD / BVH / SIMD-JIT の 4 経路 (bit 一致は SIMD 系 JIT、スカラの tree JIT は許容差) が同じ木と同じ点に対し、**有限な超越関数の引数の範囲で** 同じ bit の距離を返す (非有限・極大角の端は README の「対象外」を参照)

### Changed
- CI: `workflow_dispatch` に `full` (既定 true) を足した true なら変更 path の判定を飛ばして全 job を走らせる (公開する commit が CHANGELOG だけの変更でも全 job の結果が揃う)
- **Behavior change:** library の残りの `f32` / `f64` / `wide::f32x8` の `max` / `min` (780 箇所と、libm の allow が付いた描画の関数の中の 29 箇所) を Law の min / max に通した 値は等しい 2 つのゼロの符号以外は従来と同じで、aarch64 では従来と同じ bit、x86_64 では等しいゼロの組だけが順序 (`-0 < +0`) の規則に揃う 距離・bound・mesh・保存する値に届かない NPR の色と陰影 (11 file 61 箇所) だけは platform の `max` / `min` を `raw_*` helper (`src/raw_minmax.rs`) 経由で使い、使う file と数を `scripts/raw_minmax_manifest.toml` に列挙する (`src/npr/` の外での使用・一覧外の使用・数の違いは CI で失敗) `Real::max` / `min` (`f32x8`) は lane ごとの比較と blend で計算するようになり、SIMD の batch 評価が速くなった (`eval_compiled_batch_simd` の box で 8.5 → 1.7 ns/点、aarch64)
- CI: library の code は `f32` / `f64` / `f32x8` の `max` / `min` を使えない (`.github/clippy-lib/clippy.toml` を `clippy.toml` から生成し、`scripts/clippy_lib_gate.py` が最新であることと canary の 7 つの禁止形すべてに診断が出ることを確かめる、`scripts/clippy_lib_hidden_check.py` は libm のために付けた関数単位の allow を一時的な写しで外して clippy を回し、その下に max / min が残っていないことを確かめる)
- **Behavior change:** min/max の符号付き 0 を全評価器 (tree / SIMD / bytecode) で 1 つの規則に揃えた IEEE-754-2019 の maximumNumber / minimumNumber (NaN は他方を返す、両方 0 なら順序 `-0 < +0` で max は片方でも `+0` なら `+0`・min は片方でも `-0` なら `-0`、`max(-0,-0) = -0`) `f32::max` は 0 の符号が移植性を持たず `0f32.max(-0.0)` が x86_64 で `-0`・aarch64 で `+0` になるため、純粋な比較で書いた Law helper に置き換え、tree の CSG 演算 (union / intersection / subtraction) と SIMD (`f32x8`) の `Real::min` / `max` をこれに通した JIT (Cranelift `fmax` / `fmin`) は元から順序付きで変更なし 種入りの非 tolerance oracle (重複境界で tree と JIT の `to_bits` 一致、格子で符号付き 0 の割れ無し、tree と bytecode の SVO 距離の bit 一致、変異で赤) を matrix 全 OS (x86_64 + aarch64) と preflight で走らせる 既知の残り (いずれも latent で現状の出力の意味は変わらない、follow-up で配線): `src/compiled/prim_table_simd.rs` の生 SIMD `max` / `min` 86 箇所は引数 `abs(p) - half` が `-0` を生まないため安全、6.1.0 で Law helper 経由に配線する WGSL / GLSL shader と Rust transpiler の出力 (`src/compiled/wgsl/transpiler.rs` / `src/compiled/rust/transpiler.rs`) は生の `min` / `max` を出すため符号付き 0 が GPU / 移植先で arch 依存になりうるが、GPU の出力は保存されず parity は許容差で比べるため latent、shader pass で explicit compare に配線する
- **破壊的変更:** `alice-det-math` を 0.4 から 0.5 に更新 0.5 は範囲還元を 3 分割から 4 分割に変え (`PIO2_4` の追加と `two_prod` による厳密な `k·PIO2_3`)、`sin` / `cos` / `sin_cos` が `k·π/2` 近傍と `x·2/π` が `n+½` になる角度で最終 bit を変える 値は決定的で全 platform で同じ
- **破壊的変更:** `alice_sdf::SEMANTICS_ID` の値が変わった (`alice-det-math` 0.5 の識別子を再公開しているため) この識別子を pin している利用側は更新が要る
- **破壊的変更:** `alice-physics` の要求を 2.2 から 3 に上げた (依存グラフの `alice-det-math` を 1 版にそろえ、0.4 と 0.5 が同時に入らないようにする)
- **破壊的変更:** 公開 API の `SdfNode::metric_ball` が受け取る `alice_det_math::metric::MetricWeights` は `alice-det-math` 0.5 の型 (major を上げる理由の 1 つ)
- **破壊的変更:** 依存の `alice-det-math` 0.5 の license は `Apache-2.0` のみ (0.4 は `MIT OR Apache-2.0`)
- License: `MIT OR Apache-2.0` → `Apache-2.0` (`LICENSE-MIT` を削除)
- npm (`alice-sdf`) と PyPI の listing 上の license 表記は、それぞれの package を次に publish した時点で `Apache-2.0` に変わる (manifest / package metadata は本 release で既に `Apache-2.0`)
- License: Unity / VRChat の subtree の ALICE Community License 1.0 → 1.1
- VRChat package (vrchat-package) の独自 LICENSE.md を root の Community License 1.1 の全文に統一 旧 10,000 MAU / USD 100 万 の独自閾値は root の定義に合わせて撤去 v1.0 で配布された copy は 1.0 のまま
- Community License 1.1 §3(d) に、large enterprise による VRChat ワールド等の作成・配布は販売の有無に関わらず商用ライセンスが要る旨を追記
- CI: branch への push で走る workflow の concurrency を揃えた GitHub-hosted の 6 本 (bake / ci / hlsl-dxc / oracle-status / security-audit / wiring-status) は main で commit ごとに group を分けて run を取り消さず、取り消すのは branch の古い run だけ 1 台の self-hosted runner で走る 3 本 (unity-sdf-universe / unity-vrchat / unreal) は ref ごとの group のまま (待機は最大 1 本、main の最新 commit は必ず走る) にし、main の走行中の run を取り消さない (unity-sdf-universe と unity-vrchat は main の run を取り消しており、unity-vrchat の group は ref を含まなかった) `scripts/workflow_concurrency.py` (試験 `scripts/test_workflow_concurrency.py`) が全 workflow をこの形か確かめ、self-hosted の例外は全 job が self-hosted で理由の comment がある時だけ認める CI と preflight で走る
- CI: fuzz の time-boxed run を gate にした (`continue-on-error` を外した) crash も、1 件も入力を実行しなかった run も red になり、target ごとの実行回数・秒数・結果を job summary に出す (`scripts/fuzz_runs.py`、試験 `scripts/test_fuzz_runs.py` を fuzz job で走らせる) crash の入力は artifact に残し、直したら `fuzz/seeds/<target>/` に置いて replay の gate に加える `ci/**` の push でも走らせ (同時 2 target まで)、job に上限時間 45 分を付けた

## [5.1.1] - 2026-10-10

### Fixed
- `ImpactContact::from_world` / `LiveSdf::apply_world_contacts`: body に付けた collider (`SdfCollider::new_dynamic`) の接触を、step 後の collider の姿勢で形の座標に戻していた world は substep ごとに collider を body の姿勢へ動かしてから接触を記録するので、動く collider では crater が表面から外れた位置にできた (8 substep・10 m/s で 0.06〜0.14) 記録が持つ接触時点の collider の姿勢 (alice-physics 2.2 の `SdfContact::collider_position` / `collider_rotation` / `collider_scale`) で戻すようにした `from_world` の `collider` 引数は読まなくなった (呼び出しはそのまま compile する) `alice-physics` の要求を 2.2 に上げた
- 試験: `tests/test_live_sdf_closed_loop.rs` に、動く collider (上向き 10 m/s / 下向き 6 m/s、x 軸まわりに傾けて scale 2) で変換した点が形の表面にあり (誤差の上限は文書に導出)、局所の法線が +y で crater がそこにできること、存在しない collider の index は全接触を受ける policy でも削らないことを足した 同じ速さの記録は最初のものを使う規則を module の試験で固定した

## [5.1.0] - 2026-10-10

### Added
- `LiveSdf::apply_world_contacts(policy, world, collider_index)`: world との接触 → crater の閉ループ `PhysicsWorld::last_step_sdf_contacts` (alice-physics 2.1) の記録を collider の姿勢で形の座標に直し、1 step に body ごとに最大 1 つの crater を削る (その body の最も速い記録、複数の substep にまたがる接触は 1 回の衝突) oracle `tests/test_live_sdf_closed_loop.rs` (原点から離し回転と scale を掛けた collider で、変換した点を f64 の逆姿勢と、crater の半径を衝突の則と、球が world 単位で crater の半径だけ沈むことを照合、遅い接触と別の collider では削らない)
- `ImpactContact::from_world(contact, collider)`: world の接触記録を形の座標に直す (平行移動・回転・scale の逆、深さと接近速度は scale で割る)
- `examples/bake_assets`: 代表的な 6 つの形 (球、箱、箱から球を引いたもの、smooth union、回転した帯、gyroid と球の交差) について、GPU marching cubes (`gpu-mesh`) と CPU marching cubes を同じ格子で作り、`.abm` (GPU / CPU)・`.glb`・`.nanite`・`.asdf` / `.asdf.json`・compiled bytecode・`manifest.json` (格子、mesh の頂点数と面数と AABB、コライダーのタイトな AABB・体積・重心・慣性テンソル、各 file の SHA-256、crate の版) を書き出し、書き出した file を読み直して検査する (水密、GPU と CPU の mesh の頂点から相手の面までの距離と面積差、頂点の |SDF| ≤ Lipschitz 定数 × 格子幅、球と箱の体積と慣性の閉形式、コライダーの AABB が mesh を含むこと、manifest と mesh の一致、検査した形が 0 件なら失敗) `verify` と、出力を 1 か所ずつ壊す `mutate` も持つ GPU が無い環境では GPU の mesh を飛ばしたことを明示し、`ALICE_SDF_REQUIRE_GPU=1` で失敗にする
- `tests/test_bake_mass_oracle.rs`: bake の質量特性 (Eberly の多面体積分) を手計算の閉形式 (直角四面体、ずらした箱) と marching cubes の球の収束で照合、裏返し・空の入力は `None`
- `scripts/bake_teeth.sh`: bake の出力を壊す 4 通り (GPU の頂点を半格子動かす / 面を 1 枚消す / コライダーの AABB を縮める / 形を 0 件にする) のそれぞれで `verify` が狙った検査で失敗することを確かめる
- `live_sdf` module (`physics` feature): `LiveSdf` は 1 つの形 (基底の `SdfNode` から球の crater を引いたもの + `PhysicsModifier` の列) を共有する handle で、clone はすべて同じ形を指す `SdfField` と `world_participant::Participant` を実装し、同じ handle を `add_sdf_collider` と `add_participant` に渡すと world の step だけで collider の形が modifier に従って変わる (従来は participant と collider の中の modifier が別の object で、step しても collider の形は変わらなかった) 形が変わるたびに世代番号を 1 上げ、変化が届く範囲 (`DirtyRegion`) を記録する snapshot (payload 版 1) で crater と modifier の状態を持ち運ぶ
- `live_sdf::LiveMesh`: `LiveSdf` を chunk 単位の marching cubes で mesh 化し、`sync()` で変化が届く chunk だけを collider と同じ距離関数から再 mesh する chunk の境界の頂点は大域格子の同じ点から canonical な補間で作るので bit 一致し、`merged()` の継ぎ目に穴が無い
- `live_sdf::LiveModifier` (thermal / phase change / pressure / erosion / fracture に実装): 形を決める状態と作用する範囲を返す trait fracture は crack の線分の箱を幅だけ広げた範囲を返す
- `live_sdf::FracturePolicy` と `ImpactContact`: 接近速度が閾値を超えた接触に `destruction_from_impact` と同じ則 (呼び出し) の半径の crater を足す `ImpactContact` の field は ALICE-Physics 2.1 で入る予定の SDF 接触の記録と同じ並び
- `live_sdf::wake_bodies_in`: 変化した範囲にいる休止中の body を起こす (world は休止した body の collider を引き直さないので、形を変えただけでは上に乗った body は動かない)
- `LiveSdf::gpu_mesh` (`physics` + `gpu`): modifier が無い時に `SdfNode` 形を組み立て直して `gpu_marching_cubes` で mesh 化する
- `examples/live_sdf.rs`: 落とした球の衝突で crater ができ、collider と mesh の両方に反映される流れを assert で自己検証する
- `tests/test_live_sdf_oracle.rs` (11 本): crater を掘った後の球の沈み込みが閉形式の半径と一致、world の step だけで collider の距離が `ModifiedSdf` を手で更新した参照と bit 一致し participant 無しでは変わらない、mesh の全頂点の距離が格子幅以下・crater の壁が閉形式の球面上、再 mesh した chunk の集合が閉形式の数え上げと一致し全 chunk が作り直した mesh と bit 一致、継ぎ目の境界辺 0 と除いた体積が半球の閉形式と一致、同じ編集で bit 一致、fracture の範囲、衝突則、snapshot の往復と拒否、不正入力 CI の test job と preflight に追加
- `tests/test_live_sdf_gpu_parity.rs`: GPU marching cubes と CPU の chunk mesh の頂点が双方向に 1e-4 以内で対応 CI の gpu-parity job と preflight に追加
- `tests/test_mc_shared_vertex_oracle.rs`: marching cubes (CPU の `marching_cubes` / `sdf_to_mesh` / `marching_cubes_compiled` / `sdf_to_mesh_compiled`、`gpu-mesh` の `gpu_marching_cubes`) を溶接なしで照合 球・箱・箱から球を引いた形 (種数 5)・回転した帯・格子点が表面ちょうどに来る整数半径の球 (整数格子と半整数格子) で、境界辺 0・非多様体辺 0・連結 1・Euler 標数が閉形式、整数球の頂点数が整数演算で数えた「符号の変わる格子辺」の数、面数が 2V − 4、隣接 cell が同じ格子辺に同じ頂点 (下端から補間した値と bit 一致) を参照、球の法線が `p / |p|` から 1e-3 rad 以内、球と箱の体積が閉形式から 1 % 以内、整数球で同じ位置の頂点の余剰数・組の数と面積 0 の三角形の数が閉形式 (余剰 Σ(k − 1)、組 Σ k(k − 1)/2、面積 0 は 2 Σ(k − 1)、k は表面上の格子点の内側の隣接点数) と一致し位置で併合しても閉じた種数 0、GPU と CPU の頂点数と面数が一致 CI の gpu-parity job と preflight に追加
- `alice_sdf::SEMANTICS_ID`: `alice-det-math` の `SEMANTICS_ID` (32 byte、依存の数値 kernel のどれかが同じ入力で別の bit を返すようになると変わる識別子) の再 export 距離場を焼いた結果や衝突の記録に識別子を付ける利用者が、評価に使った算術を識別子に含められる `tests/test_det_golden.rs` が 16 進で pin するので、`alice-det-math` を上げて算術が変わると CI の全 OS lane で red になる
- `clippy.toml`: platform libm の超越関数 (`f32` / `f64` の 50 項目、`ALICE-Zip` と同じ一覧) と `sin_cos`、`mul_add` を `disallowed-methods` にした CI の `clippy --all-targets -D warnings` で library / test / example / bench のすべてが対象になる 例外は理由付きの scoped `allow` で、描画用の色・光の計算 (`npr` / `gi`)、カメラ距離による LOD の選択、CLI の bench 入力、platform libm を独立の参照に使う test に限った `mul_add` は platform 間では正確だが、JIT / shader / Rust 出力の経路が `a * b + c` を 2 回丸めで計算するので経路間で bit を揃えるために禁止した (`Cargo.toml` の `suboptimal_flops` の説明もこの事実に合わせて直した)

### Fixed
- 古いままだった version 表記を crate の 5.0.0 に揃えた: Python の wheel (`pyproject.toml` の 0.1.0、今後は `dynamic` で Cargo.toml から取る)、`@alice-sdf/wasm` (0.1.0)、`@alice-sdf/threejs` (1.6.0)、Cinema 4D / Houdini / Maya / Nuke plugin の `__version__` (1.6.0)
- **Behavior change** marching cubes の頂点を格子の辺 (下側の格子点と軸) ごとに 1 つ計算し、その辺を使うすべての三角形が index で参照するようにした (CPU の `marching_cubes` / `marching_cubes_compiled` と `gpu_marching_cubes`) 従来は三角形の角ごとに別の頂点を返し、呼び出し側が位置で溶接していた GPU では隣の cell の同じ辺の頂点が末尾の bit で食い違い、res 64 の球を位置の完全一致で溶接すると境界辺 8,842 本、`deduplicate_vertices` でも 224 本残った 格子点が表面ちょうどにある時は距離で溶接すると非多様体の辺ができた (箱から球を引いた形を余白 3 cell で CPU 555 本 / GPU 642 本) いまは溶接なしで全 scene の境界辺 0・非多様体辺 0 `sdf_to_mesh` / `sdf_to_mesh_compiled` は `deduplicate_vertices` を呼ばない 値が iso と等しい格子点は全経路で外側 (`value < iso` だけが内側) で、その点に集まる辺の頂点は同じ位置の別の頂点として残る (面積 0 の三角形ができうる) そのため `sdf_to_mesh` の頂点数は従来の位置溶接より増える場合がある (例: 整数格子の半径 5 の球 res 16 で 390 → 414、箱から球を引いた形 res 64 余白 3 cell で 22,149 → 23,280) `marching_cubes` の返す頂点数は三角形の角の数 (例: res 64 の球で 92,184) から辺の数 (15,366) に減る
- **Behavior change** `marching_cubes_compiled` / `sdf_to_mesh_compiled` の頂点法線を、局所の辺の端点 e0 の格子勾配から、頂点位置での compiled の中心差分勾配に変えた 従来は同じ頂点に cell ごとに別の法線が付き (res 64 の球で 15,366 頂点中 10,240、箱の角で最大 103°)、法線を含めて重複を除く `sdf_to_mesh_compiled` の球に境界辺 32,528 本が残っていた (CLI の mesh 出力はこの経路) `compute_normals` が false の時の法線は、三角形ごとの面法線から隣接面の面積加重平均に変わる
- **Behavior change** `gpu_marching_cubes` は格子の座標を host で CPU と同じ式で計算して渡し (pass 1 の shader に `axis_coords` binding を足した)、辺ごとの頂点を一度だけ作る pass (2b / 3) と三角形の index を書く pass (4) を足した 頂点の順序は CPU と同じ (格子点、次に軸) で、両者の符号が一致する所では index buffer も一致する 頂点と index の buffer は数えた数で確保する (従来は概算で確保し、超えた分を黙って切り捨てていた) `max_vertices` が 0 でなく頂点数がそれを超える時は `GpuError::BufferMapping` を返す pass 4 は cell 数を 1 次元でなく 3 次元で dispatch する
- `tests/test_mesh_orientation.rs` の「頂点数 == 異なる位置の数」を「すべての頂点が三角形から参照される」に置き換えた (表面ちょうどの格子点では同じ位置の頂点が複数ある、頂点数は上の oracle が閉形式で固定する)
- `ProjectiveTransform` の compiled 評価器 (scalar / `f32x8` / BVH) が、子の距離に点ごとの `min(|1/w|, lipschitz_bound)` でなく定数の `lipschitz_bound` を掛けていた 単位行列以外では tree 評価器と値が違った (非単位行列の 1000 点で 1000 点とも不一致) push 時に lane ごとの補正を計算して pop で掛けるようにし、tree 評価器と bit 一致にした 単位行列 (`w = 1`) の場面は従来と同じ値
- `transforms::projective::projective_transform` が `mul_add` で積和を融合していた crate の他の law と同じく `a * b + c` を 2 回丸める式にした 融合の有無で最終 bit が変わる点があった (同じ 1000 点のうち 186 点) 単位行列では積が正確なので値は変わらない
- `tests/test_projective_unfused_oracle.rs`: 全 entry が 2 進で表せない非単位行列で、tree / compiled scalar / `f32x8` / BVH の 4 経路が独立に書いた融合しない参照式と bit 一致すること、その場面で融合と非融合の結果が 100 点以上で違うこと (歯の確認)
- `tight_aabb::compute_tight_aabb` (と `_with_config`) の二分探索が、表面を挟む区間 `[lo, hi]` の内側の端 (max 面は `lo`、min 面は `hi`) を返していた 返る箱が表面を含む保証が無く、区間評価の余裕で偶然含んでいた (半径 15 の球で preset medium の max が 14.999999 になる場合があった) 外側の端を返すようにした 箱は最大で二分探索 1 step 分外へ広がる 修正前は corpus 152 node のうち 151 node で箱が表面の内側に入っていた (平面の node では `min.y > max.y`) `tests/test_tight_aabb_cover_oracle.rs` が球と torus の閉形式の範囲を含むこと、corpus の全 node で `min <= max` を確かめる

- GLSL / WGSL / HLSL の transpiler (WGSL から作る MSL と HLSL の本体を使う BlinkScript を含む) が `ProjectiveTransform` を変換せず子をそのまま出力していた 単位行列以外では射影変換を無視した形が error 無しで描かれ、`shader_unsupported_nodes` は空を返していた tree 評価器と同じ law (w = 逆行列の第 4 行 · (p, 1)、q = 第 1〜3 行 × (1 / w)、子の距離 × min(|1 / w|, `lipschitz_bound`)、積和は 2 回丸め) で出力する 行列は literal で埋め込み、Hardcoded / Dynamic で同じ
- oracle: 全 entry が 2 進で表せず w が標本範囲で 0.79〜1.81 を動く非単位行列の `ProjectiveTransform` を、WGSL と GLSL は GPU で実行 (`tests/test_gpu_law_parity.rs`、相対 1e-4)、HLSL は C++ compiler で build して実行 (`tests/test_hlsl_blinkscript_parity.rs`、Hardcoded / Dynamic、`TIGHT_TOL` 1e-5) して CPU の評価と照合 各 test は先に CPU 側で、w の除算・距離の縮尺・定数の bound・転置・素通しの各誤りがその許容差を超えて区別できることを確かめる 修正前は 3 言語とも最大 3.555 ずれた
- `tests/test_node_backend_matrix.rs`: 子を 1 つ持つ variant について、CPU で距離を変える entry の transpile 結果が子だけの transpile 結果と byte 一致した (素通し) のに `shader_unsupported_nodes` が空なら失敗する また子を 1 つ持つ全 variant (距離を変えないと定義された `Animated` / `WithMaterial` を除く) に距離を変える entry があることを要求する (corpus の `projective_transform` は単位行列で、素通しでも正しく描けていた)
### Changed
- `docs/node-support.md` に glsl / wgsl / hlsl の列を足した (transpile 結果が子の素通しでないこと) 生成と照合の feature を `jit,msl,rust,glsl,hlsl` にし、CI の node backend support matrix step と preflight も同じ feature にした
- `LiveSdf` が `SdfField::generation` (alice-physics 2.1) で generation を返すので、crater や modifier で形が変わった次の step で world が休止中の body を起こす `live_sdf` example は接触の手検出と body の起床をしなくなった
- CI: `scripts/version_sync.py` が、crate の version を名乗る file (package.json / uplugin / DCC plugin の `__version__` / 下位の Cargo.toml 等) と、文書の依存行 (`alice-sdf = "X"` / `pip install` / `npm install`) を Cargo.toml の version と突き合わせる file ごとに「追従」か「独立 (理由つき)」を `scripts/version-sync.toml` に登録し、未登録の version 表記は失敗にする
- CI: release の wheel を build するだけでなく、install して `python/tests/smoke.py` を走らせる (aarch64 Linux は x86_64 runner での cross build なので除く) smoke は `version()` と install された distribution の version が Cargo.toml と一致することも確かめる
- CI: `.github/workflows/bake.yml` を追加 (`src/**` などを変える main への push と PR、`v*` tag、手動実行) lavapipe で bake と検査と `bake_teeth.sh` を走らせ、出力を artifact に残す (tag は 90 日、それ以外は 14 日) `scripts/preflight.sh` の full に bake の CPU 部分 (macOS では Metal の GPU 部分も) と `bake_teeth.sh` を足した
- CI: `bake.yml` の push の変更検出を `on.push.paths` (直前の push と比較) から、main で最後に Bake assets が success した commit との比較に変えた (`ci.yml` の changes job と同じ方式) 直前の push と比べると、新しい push に打ち切られた run の変更が bake されないまま残った tag と手動実行は常に bake する
- `examples/bake_assets`: GPU の mesh を距離で溶接せずそのまま使い、格子の余白を 3.5 cell から 3 cell にした GPU と CPU の mesh の頂点数・面数・面積 0 の三角形の数の一致を検査に加え (log に `gpu-vs-cpu: topology GPU … CPU …` を出す)、`bake_teeth.sh` に GPU の mesh に頂点を 1 つ足す変異 (`gpu-extra-vertex`) を足した
- CI: cargo / libtest / cargo-semver-checks の出力を読む parser を、workflow の `CARGO_TERM_COLOR=always` で出る色付き出力で試験する `GpuEvalFuture` doctest の件数は inline の `grep` から `scripts/libtest_count.py` (SGR と `\x1b(B` を除去してから `test result: ok. N passed` を読む、件数不足は `::error::` で理由を出す) に移した escape の除去は `scripts/ansi.py` 1 か所 (CSI / 文字集合の指定 / OSC) にまとめた 現状は libtest の出力が pipe 越しで無着色なので一致していたが、`--color always` で 0 件になることを実測した semver-checks の件数抽出 (`[0-9]+ checks: `) は色付きの実出力で 223 件一致することを `scripts/test_semver_checks_count.py` で固定した `scripts/cargo_output_parser_check.py` は、cargo の出力の文言を読む正規表現を持つ script に印を、その試験に色付き sample を要求し、対象 0 件で fail する ci.yml の python job と `scripts/preflight.sh` (`CARGO_TERM_COLOR=always`) で走らせる
- `physics` feature の `alice-physics` 要求を `"2"` から `"2.1"` に上げた 2.0.0 は `alice-det-math` 0.3 を要求し、0.4 に上げたこの crate と同じ build に 2 世代の算術が入る 2.1.0 は 0.4 を要求するので 1 世代に揃う
- `alice-det-math` を 0.3.1 から 0.4 に上げた 0.4.0 で bit が変わったのは `atan64` / `atan2_64` (`f64`) だけで、この crate の評価器はどちらも呼ばない (`f32` の `atan` / `atan2` と `simd` 版は係数が別で、0.3.x と同じ実装) `tests/test_det_golden.rs` の node ごとの hash と VRChat sample の golden 7 本 (全 21762 点) は 0.3.2 と 0.4.0 で bit 単位で一致した 変わったのは上の `SEMANTICS_ID` の値だけ
- `scripts/det_math_guard.py`: 対象に `src/transforms/` と `src/types/` を足した (`ProjectiveTransform` の law と `types::Aabb` がここにある) 走査した file が 0 件なら fail する (dir の移動や作業 dir の誤りで素通りしない) `types::Aabb::surface_area` は `mul_add` をやめて `2·(dx·dy + dy·dz + dz·dx)` を 2 回丸めで計算する
- 評価器と law の dir の外にあった platform libm の呼び出し 67 件を `alice-det-math` に移した 対象は区間演算と Lipschitz 定数 (`interval`)、前進微分 (`autodiff`)、`tight_aabb`、`validity`、`morphology`、mesh (`primitive_fitting` / `lod` / `nanite` / `optimize` / `quantization` / `meshopt_filter` / `uv_unwrap`)、`io::splat`、`neural`、`texture` (`fitting` / `spectrum`、`f64` は `log10_64` / `cos64`)、`destruction::debris`、`terrain::erosion` `powi(2)` は明示の積にした これらの出力は OS や CPU によらず同じ bit になる aarch64 の macOS で移行前後を比べた範囲 (corpus 全 node の区間・Lipschitz 定数・tight AABB、marching cubes / dual contouring / decimate / vertex cache / UV 展開 / lightmap UV / LOD / Nanite / primitive fitting、fbm と浸食後の heightmap、`test_det_golden` と VRChat golden) では bit が 1 つも変わらなかった (その platform の libm と一致していた)
- 評価器と law の dir の外にあった `mul_add` 365 件を、2 回丸めの `a * b + c` に展開した (入れ子は内側から評価順を保って展開、`x = a * b + x` は `x += a * b`) `mul_add` 自体はどの platform でも同じ bit を返す この変更の目的は、同じ式を scalar / JIT / shader の経路で同じ丸め順にすること 値の変化 (aarch64 の macOS で展開前後を比較): 区間評価 (`interval::eval_interval`) は corpus の 4 node (neovius / lidinoid / frd / fischer_koch_s) で端点が 1 ulp 動いた dual contouring・UV 展開・lightmap UV・decimate (一部の形)・decimate 付き LOD・fbm heightmap と浸食は出力が変わった tree 評価器 (`test_det_golden` の全 node hash) と VRChat golden 7 本 (21762 点)、marching cubes・Lipschitz 定数・tight AABB・Nanite・LOD・primitive fitting・vertex cache 最適化は bit 単位で変わらなかった
- `io::splat` の回転と `texture::noise_cpu` の回転を `alice_det_math::sin_cos` にした `compiled::real` の `f32` 用 `Real::mul_add` は融合する `f32::mul_add` を呼んでいたので、trait の約束と `f32x8` 実装に合わせて `a * b + c` にした (crate 内に呼び出し元は無い)

### Deprecated

- `live_sdf::wake_bodies_in`: `LiveSdf` の collider が変わると world が休止中の body を起こすので不要になった


## [5.0.0] - 2026-10-09

破壊的変更を含む major release 4.x から上げる時は下の移行方法を参照

**破壊的変更と移行方法** (5.0.0)

- `compiled::GpuEvalFuture` は `GpuEvalFuture<'a>` になり、生ポインタでなく `&'a GpuEvaluator` を持つ (4.x では評価器を drop してから `wait` / `resolve` を呼ぶと safe code で解放済みの memory を読んだ) `eval_batch_submit` の返り値は `GpuEvalFuture<'_>` 移行: 型を書いている箇所は `GpuEvalFuture<'_>` にし、評価器は handle を `wait` / `resolve` で消費した後に drop する handle を評価器より長く (別 thread や `'static` の場所に) 持っていた code は、評価器を `Arc` で共有してその thread で `eval_batch` を呼ぶ形にする `Send` / `Sync` は `unsafe impl` をやめて自動導出になった (`GpuEvaluator: Sync` の時に `Send + Sync`、native の wgpu では従来どおり成り立つ)
- `codec_bridge::SdfVolume::voxel_size` は `f32` から `Vec3` (軸ごとの格子間隔) になった 4.x は 3 軸の最小値を 1 つだけ持ち、格子間隔が軸で違う volume では `world_pos` の y / z がずれた 移行: 構造体を直接作る箇所は `voxel_size: Vec3::splat(step)`、値を読む箇所は `.voxel_size.x` など軸を選ぶ `voxelize_sdf` は軸ごとの `(extent - origin) / (n - 1)` を入れる (立方の格子では 3 成分とも従来の値)
- `codec_bridge` の bitstream に flags bit 3 (軸ごとの格子間隔、header の後に y / z の f32 が続く) を足した encoder は 3 軸の間隔が bit 単位で違う時だけ bit 3 を立てるので、立方の格子の stream は従来と byte 単位で同じ bit 3 の無い stream (4.x が書いたものすべて) は 3 軸とも同じ間隔として読む 4.1.0 以前の decoder は予約 bit を検査しないので、bit 3 の stream を誤読する (bit 2 と同じく前方互換は無い、この版の decoder は bit 4-7 を `DecodeError::UnknownFlags` で拒否する)
- `crispy` module を非公開にした (`alice_sdf::crispy` は無くなる) crate 内で使っていない `fast_recip` / `fast_recip_vec3` / `select_f32` / `branchless_min` / `branchless_max` / `branchless_clamp` / `branchless_abs` / `round_half_up_vec3` / `BitMask64` / `BloomFilter` は削除、使っている `round_half_up` / `fnv1a_hash` / `fast_inv_sqrt` / `fast_normalize_2d` は crate 内専用 移行: 1 行の式なので利用側に写す (`round_half_up(x)` は `(x + 0.5).floor()`、`branchless_min(a, b)` は `a.min(b)` (NaN の扱いだけ違う)、`fast_recip(x)` は `1.0 / x`) Bloom filter と bit mask が要るなら専用の crate を使う
- `compiled::Vec3x8` の未使用 method 12 件 (`zero` / `length` / `length_squared` / `normalize` / `dot` / `abs` / `max_zero` / `max` / `min` / `clamp` / `max_component` / `min_component`) と `compiled::Quatx8::splat` / `inverse` を削除した (型と field、`from_vecs` / `splat` / `new` / `to_array` / 演算子、`Quatx8::mul_vec3` は残す) 移行: field (`x` / `y` / `z` / `w` は `wide::f32x8`) に `wide` の演算を掛ける (例 `v.length()` は `(v.x * v.x + v.y * v.y + v.z * v.z).sqrt()`、`q.inverse()` は `Quatx8 { x: -q.x, y: -q.y, z: -q.z, w: q.w }`)
- `compiled::jit_simd` module と `JitSimd` を削除した (1.9.2 から `#[deprecated]`、`JitSimdSdf` に委ねるだけの wrapper) 移行: `JitSimd::compile` は `compiled::jit::JitSimdSdf::compile`、`eval(px, py, pz, out)` は `eval_8_raw`、`eval_soa` は同名
- `primitives::eval_primitive_unchecked` を削除した (呼び出し元が無く、doc の「compiled evaluator の内側専用」も実態に合わなかった) 移行: 形ごとの `primitives::sdf_*` 関数 (例 `sdf_sphere`) を直接呼ぶ
- `primitives::PrimitiveType` と `primitives::eval_primitive` を削除した (crate 内にも利用側にも呼び出し元が無かった、評価は `SdfNode` と compiled evaluator が担う) 移行: 形ごとの `primitives::sdf_*` 関数を直接呼ぶ
- `mesh::bvh::Aabb` を `types::Aabb` に統合した (同じ `min` / `max` の箱が 2 つあった) `mesh::Aabb` / `mesh::bvh::Aabb` は `types::Aabb` の再 export になり、`types::Aabb` に BVH 側の `empty` / `expand_point` / `expand_aabb` / `surface_area` / `longest_axis` / `signed_distance` を足した 移行: 型の名前を書いている箇所はそのままで compile する 両方の型を受ける impl (trait の impl など) を書いていた場合は 1 つにまとめる `mesh::Aabb` は `Serialize` / `Deserialize` を持つようになった
- `mesh::bvh::Triangle` を `BvhTriangle` に改名した (`mesh::Triangle` は index の 3 つ組で、名前が同じなのに別物だった、`mesh::BvhTriangle` の再 export 名と揃えた) 移行: `mesh::bvh::Triangle` を `mesh::BvhTriangle` にする
- `mesh::primitive_fitting::PrimitiveType` を `FittedPrimitiveKind` に、`FittedPrimitive::primitive_type()` を `kind()` に改名した (評価器の dispatch 用の `primitives::PrimitiveType` と名前が同じで意味が違った) `mesh::PrimitiveType` の再 export も `mesh::FittedPrimitiveKind` になる 移行: 名前を置き換える (variant は同じ)
- `mesh::nanite::NaniteCluster` に field `lod_bounds` (group の LOD 球) / `parent_error` (親 group の誤差、根では `f32::INFINITY`) / `parent_lod_bounds` (親 group の LOD 球、根では `lod_bounds` と同じ) を足した 構造体を literal で作っていた code は 3 field を足す (`generate_nanite_mesh` が作る値は `ClusterGroup::bounds` / `max_error` と同じ) `should_render` の意味が変わる (下の Changed)
- `.nanite` の形式を版 3 にした (`io::nanite::NANITE_VERSION` = 3) cluster ごとに material id の後へ 36 byte (group の LOD 球の中心 x / y / z と半径、親の誤差、親の LOD 球の中心 x / y / z と半径) が入る `.nanite.json` の cluster には `lod_bounds` / `parent_error` (根は `null`) / `parent_lod_bounds` が入る 移行: 読み手は版 3 の配置で読み、版 1 / 2 は拒否するか作り直す
- `codec_bridge::DecodeError` を `#[non_exhaustive]` にし、variant `InvalidDimensions` / `InvalidQuantizer` / `InvalidHistogram` / `CoefficientOverflow` を足した 移行: `DecodeError` を網羅 match している箇所に `_ =>` を足す 4.x の encoder が書いた stream はすべて従来どおり読める (下の Fixed)
- 下の Deprecated の項目は `#[deprecated(since = "5.0.0")]` を付けたので、`-D warnings` (`deny(deprecated)`) で build している利用者は置き換えが要る 各項目に置き換え先を書いた

### Added
- `tests/test_aabb_unified_oracle.rs`: `types::Aabb` に移した method (`surface_area` / `longest_axis` / `signed_distance` / `empty` + `expand_point` / `expand_aabb`) を 2 進で正確な箱と格子点で閉形式と照合、`MeshBvh::bounds` が `types::Aabb` を返すこと
- `src/lib.rs` の `compile_fail` doctest (`cargo test --doc`): 5.0.0 で消した / 非公開にした path (`crispy`、`Vec3x8::zero`、`eval_primitive_unchecked`、`primitives::PrimitiveType`、`eval_primitive`、`mesh::bvh::Triangle`、`primitive_fitting::PrimitiveType`) が crate 外から使えないこと、置き換え先が compile すること
- `tests/test_codec_bridge_oracle.rs`: 格子間隔が 3 軸で違う (どれも 2 進で正確な) volume の `world_pos` が軸ごとの `origin + i · step` と bit 一致し、その点で標本を取っていること、bit 3 の byte 配置と往復、bit 3 の無い stream が 3 軸同じ間隔で読まれること、y / z の途中で切れた stream の拒否
- `tests/test_mesh_cache_model_oracle.rs`: `merge_all` が chunk 座標の順に連結した mesh と bit 一致し、挿入順と cache を変えても同じであること
- `tests/test_cache_correctness.rs`: `max_entries = 0` で 200 件がすべて残ること

- `codec_bridge::try_decode_sdf_volume` と `codec_bridge::DecodeError`: 予約 flag bit が立った stream と途中で切れた stream を `Err` で返す decoder (`decode_sdf_volume` はこれに委ね、`Err` の時は panic する)
- examples `codec_bridge` (`codec`) / `asp_bridge` (`asp`) / `sdf_eval_cache` (`sdf-cache`) / `sim_bridge` (`physics`、`gpu` 併用で GPU MC も) / `mesh_cache`: 各 bridge と mesh cache の使い方を、値の出力と assert 付きで示す
- `tests/test_codec_bridge_oracle.rs` (`codec`): voxel が直接の `eval` と bit 一致、ロスレス設定の往復が固定小数点の値 `round(d·scale)/scale` と bit 一致 (raw / rANS の両経路、i16 を超える値を含む)、範囲内の入力の encoder 出力が形式拡張の前と同じ byte 列、lossy の誤差の上限、統計値の手計算との一致、予約 bit と切れた stream の拒否
- `tests/test_asp_bridge_oracle.rs` (`asp`): I-packet の往復 (serde で直列化して送受信する経路を含む) で場が bit 一致、D-packet が delta byte・参照 sequence・`asdf_len` をそのまま運ぶ、`estimate_packet_size` の閉形式、libasp 既定の `to_bytes` (FlatBuffers) は region を運ばず scene が落ちること
- `tests/test_sdf_eval_cache_oracle.rs` (`sdf-cache`): 格子への量子化 (`round`、0.5 は 0 から遠い側) と「最後に入れた値」の model、容量の上限、hit rate = hit / (hit + miss)
- `tests/test_sim_bridge_oracle.rs` (`physics`): 修飾子なしで `eval_compiled` と bit 一致し法線は中心差分 (刻み 1e-3)、各 `add_*` が名前どおりの修飾子を返した index に入れる、alice-physics 1.4 の一様場での閉形式の offset (凍結による成長・内圧による膨張) が順に掛かる、`gpu_mesh_with_physics` が GPU MC と `attach_physics` の合成であること
- `tests/test_mesh_cache_model_oracle.rs`: `MeshCache` を独立な LRU model と、`ChunkedMeshCache` を FIFO・dirty・`.abm` 永続化の model と、決まった乱数列の 500-600 手で突き合わせる (件数・中身・memory 使用量・dirty 集合・`update_sdf_hash` が返す集合・`merge_all` の三角形の多重集合)
- examples `compiled_bytecode` / `instanced_sdf` / `jit_dynamic` (`jit`): compile した bytecode の逆アセンブル (opcode の役割、点を変えるか、距離を後処理するか、部分木の終わり)、`CompiledSdf` / `CompiledSdfBvh` の node 数・命令数・byte 数・Lipschitz 値、半径を書き換えての `refit_all_from_bytecode`、`AabbPacked::distance_to_point_fast`、`eval_compiled_batch` / `eval_compiled_distance_and_normal` / `eval_gradient_simd`、`Vec3R::round` / `max_element` / `InstancedSdf` の scalar・SIMD・batch・個別の距離と `to_instanced_wgsl` (`gpu`) / `JitCompiledSdfDynamic` と `JitSimdSdfDynamic` の `update_params` (再 compile との一致を assert)
- `tests/test_compiled_bytecode_oracle.rs`: opcode の分類を bytecode VM の挙動 (点を書き換える arm、`PopTransform` で距離を後処理する arm) と照合、`next_instruction_index` を独立に書いた frame の対応付けと照合、`node_count` / `memory_size` / `lipschitz` / `aux_data`、`refit_all_from_bytecode` が新規 compile と同じ箱を返すこと、rounded cone / pyramid / octahedron / hex prism / link の箱の閉形式と標本による包含と tight さ、tube / pipe / tongue の箱の包含、batch と SIMD 勾配の scalar との bit 一致、平面と球の tetrahedral 距離 (`d + e²/|p|`)、`InstancedSdf` と木の union の一致
- `tests/test_jit_dynamic_oracle.rs` (`jit`、CI の JIT parity step と preflight): dynamic JIT の parameter 順が抽出関数と一致すること (corpus 全体)、焼き込み版の JIT・interpreter との一致、`update_params` 後の値が新規 compile と bit 一致すること、parameter 数の違う木を拒むこと
- `tests/test_instanced_wgsl_gpu_parity.rs` (`gpu`、CI の gpu-parity job と preflight): `to_instanced_wgsl` の shader を naga で検証し、compute shader として実行した結果を `InstancedSdf::eval_min` と 4913 点で照合する
- `ShaderLang::NAME` (sealed trait の関連定数、診断 message 用)
- `mesh::PointCloudSdf::try_new`: 点と法線の数の不一致と `k_neighbors = 0` を `MeshInputError` で返す構築関数 (`new` はこれに委ねる)
- `examples/shape_analysis.rs`: 体積・表面積・重心・tension の推定、断面 heatmap と colour map、可変厚の shell (`eval_shell*` / `shell_node`)、offset と嵌め合い公差、`export_step_validated` による「印刷できる形だけを書き出す」を、閉形式との照合付きで示す
- `examples/mesh_formats.rs`: STL ASCII / OBJ / PLY / FBX / USDA の書き出しと読み戻し、glTF JSON / IGES / Nanite / ABM / splat / vox の書き出し、FBX の animation clip から timeline への変換 (`--features openvdb` で dense grid、`--features hlsl` で Nanite の material 関数も)
- `tests/test_shape_analysis_oracle.rs`: 球の体積 4/3·π·r³ と表面積、箱の体積、重心、球の断面 (中心・高さ h の 3 平面・任意平面) の距離と画素数、shell と球殻 (annulus) の距離、offset と半径の加減、嵌め合いの最大違反量、`RaymarchConfig::relaxed` の Lipschitz 値を閉形式と照合する
- `tests/test_io_format_oracle.rs`: 往復で三角形の位置が一致すること (`{}` で書く形式は bit 一致) と、STL ASCII の文法、IGES 5.3 の固定桁と DE / P の相互参照、`.splat` の 32 byte 記録、MagicaVoxel の chunk 配置、`.abm` / `.nanite` の header と file 長、glTF の accessor の min / max と data URI を、format の仕様から独立に読んで照合する
- examples (各 example は値を出力し assert で自己検証する): `animation_timeline` (Track / Timeline / AnimatedSdf / `morph`) / `tree_diff_undo` (`tree_diff` / `apply_patch` / `invert_patch` / `merge_patches`) / `constraint_solver` (`ConstraintSolver` の全拘束と `ParamDependencyIndex::bindings_of`) / `llm_schema_validate` / `sdf_collision` (`sdf_overlap` / `sdf_distance` / `sdf_collide` / `compute_manifold` / `sdf_ccd` / `sdf_closest_point`) / `sdf2d_shapes` (`Sdf2dNode` の全コンストラクタと `eval_2d*`) / `neural_sdf_fit` / `raycast_render` (木・compiled・SIMD の marcher と depth / normal renderer、影と AO) / `raycast_jit` (`jit` feature、JIT の marcher と renderer)
- 閉形式の oracle: `tests/test_animation_oracle.rs` (lerp / step / Hermite / loop / 動く球) / `test_diff_oracle.rs` (往復・undo・merge) / `test_constraint_oracle.rs` (連立の閉形式解、増分更新と再 compile の bit 一致) / `test_llm_schema_oracle.rs` / `test_collision_oracle.rs` (球 2 つの接触・分離・TOI・最近点) / `test_sdf2d_oracle.rs` (円・矩形・線分・環・凸多角形の厳密 SDF、CSG と変換) / `test_neural_mlp_closed_form.rs` (重みを手で書いた NSDF で平面と slab) / `test_raycast_oracle.rs` (ray と球の交点、pinhole camera の全 pixel、影と球状空洞の AO、JIT 分は `jit` feature の CI step で走る)
- examples `primitive_distances` / `blend_laws` / `domain_modifiers` / `point_transforms`: 特化した primitive 関数 (`sdf_capsule_vertical` / `sdf_cylinder_capped` / `sdf_plane_from_points` / `sdf_torus_capped` 等)、n 項 CSG と smooth minimum 群、1 軸の modifier (`modifier_mirror_x` / `modifier_twist_z` / `modifier_repeat_y` / `modifier_repeat_polar` / `ifs_fold` / `fbm_noise_3d` / `sweep_bezier_dist_y` 等)、点の変換と `Aabb` / `Ray::at` / `SdfTree::with_metadata` を使い、値を閉形式と突き合わせて出力する
- `tests/test_primitive_closed_form_oracle.rs` / `test_csg_multi_oracle.rs` / `test_domain_modifier_oracle.rs` / `test_point_transform_oracle.rs`: 上の関数を `f64` の閉形式 (線分距離、円柱の (半径, 軸) 箱則、3 点平面、弧への総当たり距離、平面回転、セル折り返し、IFS の貪欲折り返しの独立実装、fBm の定義、Bezier への総当たり距離) と比べる
- examples: `mesh_queries` (`MeshBvh` / `BvhTriangle` / `mesh::Aabb` の距離と最近点、`MeshSdf` の各 config と `to_sdf_node`、`ExteriorField`、`PointCloudSdf`、Hermite の辺交点) / `mesh_collision_repair` (AABB / bounding sphere / convex hull / `simplify_collision` / `convex_decomposition`、`validate_mesh` と `MeshRepair` の各手順、`compute_quality`、球・箱・円柱・平面の fit と `primitives_to_csg`)
- 閉形式の oracle: `tests/test_mesh_query_oracle.rs` (点と三角形の距離を独立実装の総当たりで突き合わせ、内接多面体の球の SDF を Hausdorff 上界 `max(r − sqrt(r² − R²))` 以内で `|p| − r` と照合、緯度経度の点群の被覆半径で点群 SDF を挟む、平面と球の Hermite 交点と格子全辺の交差数) / `tests/test_mesh_collision_fit_oracle.rs` (箱の体積・外接球、凸包の閉性と体積、球 mesh のオイラー標数 2 と穴あけ・穴埋めでの変化、修復手順ごとの除去数、三角形の面積と aspect 比、解析的な点群からの fit の回復、`FittedPrimitive` の距離と `to_sdf_node` の一致)
- examples `mesh_codecs` / `mesh_reorder` / `mesh_presets`: 球の mesh を crate 独自の varint delta 形式 (`encode_mesh` / `decode_indices` / `decode_positions`) と meshoptimizer v1 の index / vertex codec で圧縮して戻し、octahedral / quaternion / exponential の vertex filter と snorm / unorm / binary16 の量子化を往復させる / triangle を混ぜた球に `optimize_spatial_order` → `optimize_vertex_cache` → `optimize_overdraw` → `optimize_vertex_fetch` を掛けて ACMR / ATVR を出し、strip に変換して戻す / `MarchingCubesConfig::aaa` / `AdaptiveConfig::aaa` / `DualContouringConfig::aaa` と compiled の mesher、`DecimateConfig::conservative` / `aggressive`、lightmap UV (atlas と fast)、`compute_uv_density` を使い、値を閉形式と突き合わせて出力する
- `tests/test_mesh_codec_oracle.rs` / `test_meshopt_filter_oracle.rs` / `test_mesh_quantization_oracle.rs` / `test_mesh_reorder_oracle.rs` / `test_mesh_extract_uv_oracle.rs`: module doc の形式から独立に書いた encoder との byte 一致と全 `u32` / 任意の `f32` bit 列での往復、filter の閉形式の誤差上限 (octahedral 射影と逆射影、四元数の最大成分、共有指数の半刻み)、snorm / unorm の全 code の復号と binary16 の IEEE 754 (全 65536 code と隣接 code の中点、ties-to-even)、LRU / FIFO cache の独立 simulation と ACMR の閉形式、strip の往復で三角形の集合と向きが保たれること、Morton の bit interleave、単一視線での cluster の前後順、球の半径・外向きの面・体積 4π/3・triplanar UV、decimation の三角形数の単調減少と二次誤差上限からの形の誤差、lightmap UV の非重複と UV 面積からの texel 数
- examples `autodiff_curvature` / `soa_batch` / `grid_bounds_optimize`: `Dual` / `Dual3` と `dual3_*` primitive の値と勾配、`eval_with_gradient` / `eval_dual3`、`principal_curvatures` / `gaussian_curvature`、`SoAPoints` を slice・iterator・`push` で作って SoA の batch 評価器 (`eval_compiled_batch_soa` / `_parallel` / `_into`) と手での 8 lane 読み書き、`AlignedVec` / `eval_batch` / `eval_grid` / `eval_grid_with_normals` / `grid_index` / `grid_coords` / `eval::gradient`、`Interval` の述語での箱の分類、`optimize` と `optimization_stats`、`TightAabbConfig::preset_medium` を使い、値を閉形式と突き合わせて出力する
- `tests/test_autodiff_oracle.rs` / `test_soa_oracle.rs` / `test_eval_grid_oracle.rs` / `test_interval_predicate_oracle.rs` / `test_optimize_stats_oracle.rs`: 二重数の積・商・合成則と球・箱・トーラス・平面の解析勾配、球の主曲率 1/r とトーラスの外側赤道 (1/r, 1/(R+r))・内側赤道 (1/r, −1/(R−r))、SoA の全経路がスカラーの `eval_compiled` と bit 一致、格子の配置 (`x + y·res + z·res²`) と `eval` の bit 一致、区間の述語を集合の定義と照合、球の区間値が厳密な値域を含み ulp 程度で tight であること、`optimize` が距離を bit 単位で保つこと (dyadic な定数で厳密、k = 0 の smooth union のみ k の下限 1e-10 の 1/4 以内) と除去 node 数、中型 preset の AABB
- examples `material_library` / `npr_bytecode_program`: material の preset と全 builder・texture slot (UV channel と tiling)・`ParticleMaterial`・`material_lerp`・`MaterialLibrary` の lookup を使って GLB に書き出す / NPR の色の木を builder (`multiply` / `plus` / `scale` / `bloom` / `posterize` / `with_hatch` / `with_speed_lines`) で組み、`compile` → `validate` → `serialize` → `deserialize` で 3 形態の評価が一致することと opcode 表・WGSL 評価器の定数を示し、`NprInput` / `distance_field_outline` / `depth_step_outline` / noise の `with_frequency` を使う `npr_scene_shader` は `with_shading` / `with_outline` / `with_camera` の組み込み shading 版も出力する
- `tests/test_material_oracle.rs`: builder が名前の field だけを doc の clamp で変えること (serde JSON の差分で検査)、preset の metallic と屈折率 (ガラス 1.5、ダイヤモンド 2.42、水 1.33)、`material_lerp` の端点の bit 一致と内部の線形の閉形式、library の id、glTF の `textureInfo.texCoord`
- `tests/test_npr_bytecode_oracle.rs`: opcode ごとの wire 形式を独立に書いた encoder と照合、Rust の tag 定数と emit される WGSL の定数の一致、`opcode_word_count` / `stack_effect` の表、`validate` / `deserialize` / `serialize` の各 error、往復した program と木の評価器の bit 一致、DSL builder の閉形式 `tests/test_npr_primitives_oracle.rs`: `NprInput` の内積、球の上の輪郭線の殻、depth step の閾値、noise の周波数の拡大縮小 (bit 一致) と格子点で 0
- `tests/test_npr_bytecode_gpu_parity.rs` (`gpu` feature、CI の gpu-parity job): emit した WGSL の bytecode 評価器を compute shader で実行し、全 18 opcode と 5 つの palette source の program を CPU の木の評価器と 1024 点で突き合わせる (段差の近くの点は除き、比較が 6 割未満なら失敗)
- examples `svo_octree` (`svo`) / `volume_bake` (`volume`) / `terrain_system` (`terrain,image`) / `gi_cone_trace` (`gi`) / `destruction_carve` (`destruction`) / `texture_reconstruct` (`texture-fit`): SVO の build と点・最近面・ray の問い合わせ、`linearize` と level 表・`as_bytes`・`compact_svo`、`split_into_chunks` と chunk の byte 往復・LRU cache / interpreted・compiled・法線付きの volume bake、trilinear sampling、mip chain、raw と DDS の書き出し、GPU の法線 bake / PNG と生 data の heightmap、洞窟と chamber を引いた `terrain_sdf`、clipmap の mesh、splatmap / 床の上と閉じた空洞の中の hemisphere cone trace、probe grid の bake と probe の読み書き / carve・batch・explode、継ぎ目の voxel の手編集と dirty chunk だけの remesh、debris / texture fit と別解像度での `reconstruct` を、値を閉形式と突き合わせて出力する
- `tests/test_svo_api_oracle.rs` / `test_volume_api_oracle.rs` / `test_terrain_api_oracle.rs` / `test_gi_api_oracle.rs` / `test_destruction_api_oracle.rs`: 各 node が自分の中心の `eval` (compiled は `eval_compiled`) を bit 一致で持つこと、独立に辿った深さで level 表を照合、`#[repr(C)]` の node 配置、切り離した部分木の大きさだけ減る compaction、chunk が node を分割し chunk から組み直した octree が cell 内で同じ値を返すこと、chunk の header と record の配置、独立に書いた LRU の model / 球の解析場との bit 一致と中心差分・四面体差分の法線、mip の footprint の最小、DDS_HEADER / DXT10 の各 field (Microsoft の仕様)、binary16 の最近接偶数丸め (隣の code との比較) / 洞窟の天井の上界 (smooth union の k/4)、角丸の箱の閉形式、ramp の上の clipmap の頂点・法線・面の向き、画素値の線形写像、splatmap の arg-max / probe の軸ごとの範囲判定、probe 中心での sample、閉じた空洞の中の cone の不透明度と hemisphere の閉形式の帯 / chunk の mesh が全体の active cell を 1 度ずつ覆うこと、継ぎ目の voxel を読む chunk の集合、dirty chunk の remesh が全体の remesh と一致すること、全 AABB が格子を覆う時の `max(old, −d₁, −d₂)`、explode の主球が空になり符号の変化が `1.5·r` 以内に収まること (CI の aaa step と gpu-parity の aaa step で走る)
- `examples/lod_nanite_meshlet.rs`: 解像度と decimation の LOD chain (`generate_lod_chain` / `generate_lod_chain_decimated`、各 config の preset と `distance_range` / `resolution_at_level`)、距離・画面誤差での level 選択 (`get_lod` / `select_by_error` / `get_blend_pair` / `LodSelector`)、`ContinuousLod`、`LodChainPersist` の集計 (`summary` / `select_lod` / `total_memory_bytes`)、Nanite の cluster (`clusters_at_lod` / `get_cluster` / `to_mesh` / `total_vertices` と preset)、meshlet (`build_meshlets` / `_scan` / `_adjacency` / `MeshletConfig::quality`)、`ClusterBounds::is_visible` / `screen_error` と `NormalCone` での culling を、値を出力して自己検証する
- `tests/test_lod_nanite_meshlet_oracle.rs`: 各 level の Nanite cluster と meshlet を合わせると、同じ解像度で作り直した Marching Cubes の mesh の三角形の多重集合に一致すること、cluster と meshlet の頂点・三角形の上限、局所 index の範囲、bounds (AABB と全頂点を含む球) と normal cone、V1 meshlet が index 順の貪欲な切り方であること、Nanite の group と DAG を文書化した割り当て規則 (重心の octree cell、level ごとの深さ、最も近い粗い level の包含 cell) から作り直した region と照合 (cell 境界をまたぐ三角形が 1 region にだけ入ること、親の誤差 ≥ 子、親の球が子の球を含むことを含む)、cluster の誤差を単位球への三角形ごとの厳密な片側 Hausdorff 距離 (閉形式) と弦の上限で照合、cut を f64 で評価した選択規則と照合し、葉から根までの各経路でちょうど 1 group が選ばれること、選んだ面積が半径 1 ± e の球の面積の間にあること、閾値を下げると cut が細分され三角形数が減らないこと、遠いほど増えないこと、頂点上限が効いていること (1 region が 256 頂点を超える形で)、LOD chain の各 level と単位球の両側 Hausdorff 距離 (mesh 側は閉形式、球側は点と三角形の総当たり距離) が `max_error` 以内で、`max_error` が mesh 側の厳密な距離 (細かい level までの最大) に 0.2% で一致すること、閾値を満たす level が無い時は `select_by_error` と `LodSelector::select` がともに最も細かい level を返すこと、`LodSelector` の投影誤差の閉形式、`ContinuousLod` が `speed·dt` 以下の歩幅で目標に止まること、視錐台と背面の判定を `f64` の角度の式と照合

- `examples/gpu_eval.rs` (`gpu`): buffer pool と `eval_batch_pooled` / `eval_batch_auto`、`with_workgroup_size` の shader、`new_dynamic` / `update_params` / `eval_batch_full` (GPU の法線) / `extract_params`、`new_async` / `eval_batch_async` / `eval_batch_submit` (`wait` / `resolve`) / `from_shader_async` / `from_wgsl_async`、`transpile_material`、`from_glsl_compute` (`glsl`) を、平行移動した球の閉形式と突き合わせて出力する
- `examples/shader_export.rs` (`glsl,hlsl,blinkscript`): GLSL の compute / fragment / 全 pipeline (`RenderConfig`、`build_full_shader` の `dual_sdf`)、HLSL の compute と Unreal の material function、BlinkScript の body、GLSL / HLSL / BlinkScript の Dynamic parameter layout を書き出す `examples/msl_emit.rs` (`msl`): `MslShader::transpile` / `from_wgsl` と dispatch の metadata、不正な WGSL の `MslError` `examples/rust_transpile.rs` は `RustSource::transpile` / `transpile_with` が `transpile_compiled` と同じ source を返すことも示す
- `tests/test_gpu_eval_api_oracle.rs` (`gpu`、CI の gpu-parity job と preflight): pool の容量の伸び方と再利用、262,144 点を超える batch の分割で点が欠けないこと (300,000 点)、workgroup 64 の shader を全 entry point で、Dynamic の距離・四面体差分の法線・`update_params` 後の値と `eval_batch` / `eval_batch_pooled` / `eval_batch_async`、async の構築と評価、`eval_batch_submit`、GLSL の compute、WGSL の material 関数が最も近い部分木の id を返すことを、平行移動した球の閉形式 (`f64`) と照合する
- `tests/test_glsl_export_oracle.rs` (`glsl,gpu`、CI の gpu-parity job と preflight): `GlslShader::to_compute_shader` (Hardcoded / Dynamic) を naga の GLSL front end で GPU 実行して閉形式と照合、`extract_params` の layout (A の Dynamic shader に B の parameter を渡すと B を評価する)、`to_fragment_shader` と `to_fragment_shader_full` を `RenderConfig` の各 flag 単独・全 flag・`dual_sdf` で naga が parse / validate すること (OpenGL / GLSL ES の宣言だけを Vulkan GLSL に書き換えて検査、書き換えの範囲は file の doc)
- `tests/test_hlsl_export_oracle.rs` (`hlsl,blinkscript`、CI の HLSL step と preflight): `export_ue5_material_function` を C++ compiler で build して `AliceSdf_Eval` / `AliceSdf_Normal` を球の閉形式と照合、`HlslShader::extract_params` / `BlinkScriptShader::extract_params` の layout (Dynamic の emit に別の木の parameter を渡す)、`BlinkScriptShader::get_eval_function`

- `HlslShader::to_unity_custom_function` / `HlslShader::export_unity_shader_graph` (`hlsl`): Unity Shader Graph の Custom Function (Type: File) 用の HLSL file (`void SdfEval_float(float3 p, out float distance)` / `AliceSdf_float` と `AliceSdf_half`)、Dynamic mode の parameter は `float4 _SdfParams[1024]` (`#define params` は file 末尾で `#undef`)
- `GlslShader::to_vulkan_compute_shader` (`glsl`): `to_compute_shader` と同じ kernel を Vulkan GLSL の host interface (`#version 450`、set 0 の binding 0-2、Dynamic の `SdfParams` は binding 3、loose uniform なし) で返す binding 0-2 は `GpuEvaluator` の bind group と同じ
- oracle: `tests/test_hlsl_export_oracle.rs` に UE5 Custom node の body (UE と同じく入力 `p` の関数で包む) と Unity の 2 file を C++ compiler で build して球の閉形式 (距離、Shader Graph 版は法線と half 版も) と照合、Dynamic で A の出力に B の parameter を渡すと B を評価することを追加 `tests/test_hlsl_blinkscript_parity.rs` に同じ 3 出力を corpus 全 node で CPU の評価と照合する sweep を追加 (Custom node は Hardcoded / Dynamic、data array を持つ `lattice_deform` と heightmap を含む) `tests/test_glsl_export_oracle.rs` に Vulkan compute shader を naga で出力のまま検証して GPU で閉形式と照合、`dual_sdf` と multi-material の全 pipeline の naga 検証、`material_slots > 1` の panic、header の version を追加
- `examples/shader_export.rs` が Vulkan compute shader、UE5 Custom node、Unity の 2 file も書き出す

### Changed
- **Breaking:** `physics` feature の `alice-physics` 要求を `1.1` から `2` に上げる (crates.io の 2.0.0 に解決される) SDF 側のコード変更は無く、`cargo test --features physics` は 2116 passed / 0 failed
- 版を 5.0.0 にした (`Cargo.toml`、`unreal-plugin/AliceSDF.uplugin` の `VersionName`)
- `cache::CacheConfig::max_entries` の doc に、`0` は上限なし (何も追い出さない) であることを明記
- `compiled::GpuEvalFuture` に `#[must_use]` と `Debug` を付けた
- CI の test job (3 OS) と `scripts/preflight.sh` に、`cargo test --doc --features gpu GpuEvalFuture` の step を足した
- `io::nanite::NANITE_VERSION` を 1 から 3 に上げる 版 2 (未 release) で cluster の `geometric_error` と親子 id、group 数の意味が変わり (下の Nanite の修正)、版 3 で cluster ごとに LOD 球と親の誤差・LOD 球が入った (冒頭の一覧) 読み手は版を見て 1 / 2 を拒否するか変換する (crate 内に読み込みは無い)
- `examples/lod_nanite_meshlet.rs`: Nanite の cut (`select_clusters` と `should_render`) を閾値と距離を変えて出力し、閾値を下げると三角形数が減らないこと、遠いと増えないことを自己検証する
- **Behavior change:** `mesh::nanite::NaniteCluster::should_render` は cluster 1 つの field だけで標準の cut 全体 (自分の投影誤差 ≤ 閾値 (子が無ければ常に可) で、親の投影誤差 > 閾値 (根は親が粗すぎる扱い)) を判定し、`NaniteMesh::select_clusters` と同じ cluster を選ぶ 距離は cluster 自身の `bounds` でなく group の LOD 球 (`lod_bounds`) まで測る (同じ group の cluster が同じ判定をするため) 4.x と前半だけの版では、描かれる cluster の祖先で閾値を満たすものも `true` を返していた 移行: 前半だけ (細かさの判定) が要るなら `geometric_error / (|lod_bounds.center − 視点| − lod_bounds.radius) ≤ 閾値` を書く `tests/test_lod_nanite_meshlet_oracle.rs` で、各 cluster の 3 field が group と親 group の値と bit 一致すること、`should_render` で選んだ cluster が `select_clusters` と、group の規則を `f64` で評価した選択と一致すること (preview / medium_detail、6 視点 × 7 閾値、閾値 0 と ∞ を含む) を固定 example も per cluster の cut が `select_clusters` と一致することを assert する

- CI: Unreal の workflow は main で走行中の run を打ち切らないようにした (UE 5.7 / 5.8 の直列実行が push の間隔より長く、5.8 が完走しなかった)
- `SimulatedSdf::new` は `SimulatedSdf::from_arc` に委ねる (結果は不変)
- `asp_bridge` の doc の例を、serde で packet を直列化する形に直した (libasp 既定の `to_bytes` は region を運ばないので scene が届かない、旧例は型も合わなかった)
- `codec_bridge` の module doc に bitstream の形式 (header・flags の各 bit・histogram・payload) を書いた
- CI の bridges job と `scripts/preflight.sh` (full) に、上の bridge の 4 file を `--features "physics,codec,asp,sdf-cache,gpu"` で走らせる step を足した
- `refit` の rounded cone / pyramid / octahedron / hex prism / link / ellipsoid / box frame / rect 系の箱を `aabb::primitives` の関数と `AabbPacked::from_half_size` で求める (hex prism 以外の値は不変)
- WGSL / GLSL / HLSL の transpiler が shader の組み立てを `GenericTranspiler::generate_shader` に委ねる (出力は不変) `generate_shader` は helper の source が無い時に panic し、module scope の global (lattice / heightmap の data) を出力する (従来は helper を黙って飛ばし、global を出力していなかった)
- 圧縮した bytecode の評価器と relaxed tracing が `CompiledSdf::instructions` / `aux_data` / `lipschitz` を accessor で読む (結果は不変)
- `extract_jit_params` / `extract_simd_params` は dynamic code generator を scratch の IR 関数に走らせてその parameter buffer を返す (machine code は作らない) 手書きの抽出関数 (約 380 行 + 約 400 行) は削除
- `JitSimdSdf` / `JitSimdSdfDynamic` の private field `module` を `_module` に改名し `#[allow(dead_code)]` を外した (JIT の code を保持するための field)
- `JitSimdSdfDynamic::update_params` の doc に、`Rotate` の quaternion と多項式 smooth 演算の半径は code に焼き込まれ buffer から読まれないことを明記
- `examples/mesh_reorder.rs`: `optimize_overdraw` が三角形の順序を変えることを assert し、`optimize_overdraw_with_views` を上からの 1 視点と `default_view_directions` (逆向きの方向が打ち消し合い順序が変わらない) で呼ぶ (`optimize_overdraw` が両者を呼ばなくなったため、example からの呼び出しで配線する)
- `RaymarchConfig::relaxed` は Lipschitz 値を `fidelity::distance_fidelity(node).safe_step_scale()` から取る (値は従来と同じ: 有限なら `L.max(1)`、上界が無ければ plain tracing)
- 木の評価器 (`eval` / `eval_material` / `eval_gradient`) の `Translate` / `Scale` / `Rotate` が `transform_translate` / `transform_scale` / `transform_rotate` / `transform_rotate_inverse` を呼ぶ (同じ演算、結果は bit 単位で不変)
- `raymarch_with_config` / `raymarch_detailed` の点は `Ray::new` / `Ray::at` で求める、`sdf_collide` / `sdf_distance` / `sdf_overlap` の格子の幅は `Aabb::size` で求める (どちらも結果は不変)
- `collision` (`sdf_overlap` / `sdf_collide`) と `validity` の肉厚判定、`tight_aabb` の区間の判定を `Interval::is_positive` / `is_negative` / `contains(0.0)` で書く (同じ比較、結果は不変)
- `io::obj` / `io::fbx` / `io::usd` / `io::gltf` の書き出しが `MaterialLibrary::get` / `iter` / `len` で material を引く (結果は不変)
- `gi::IrradianceGrid::sample` の probe の読み出しを `get_probe` で行う (補間に使う座標は常に範囲内なので結果は不変)
- CI の aaa integration step を `--features "aaa,image"` にして上の 5 file を加え、gpu-parity の aaa step に `test_volume_api_oracle` を加えた `scripts/preflight.sh` (full) にも同じ 2 step を加えた (aaa の integration oracle は preflight に無かった)

- `volume::gpu_bake::gpu_bake_volume` の shader を `WgslShader::to_volume_shader` で作る (中身が同じ private な複製 `generate_volume_bake_shader` は削除、comment 以外の出力は不変)
- CLI の `bench` の GPU 計測は buffer pool と `eval_batch_auto` を使う (256K 点を超える batch を分割する) GPU の評価が失敗した時は黙って捨てずに表示する
- `GpuEvaluator::eval_batch_submit` の doc を実際の挙動に合わせた (呼んだ時点では何も dispatch せず、`wait` / `resolve` で評価する)
- CI の example の build と `scripts/preflight.sh` に `blinkscript` / `msl` feature を足した preflight の HLSL step で `test_hlsl_blinkscript_parity` も走らせる (CI の HLSL step と対)
- CI: `hlsl-dxc.yml` を足した `HlslShader` の HLSL 出力 6 形式 (`source` / `to_compute_shader` / `export_ue5_material_function` / `to_ue5_custom_node` / `to_unity_custom_function` / `export_unity_shader_graph`) を、全 node の corpus について利用側と同じ形の wrapper に入れて DirectX Shader Compiler (公式 Linux 版 v1.9.2609、SHA-256 固定) で compile する `scripts/preflight.sh` (full) は dxc がある時だけ走らせ、無い時は skip を明示する

### Deprecated

- `GlslShader::to_unity_custom_function` / `GlslShader::export_unity_shader_graph` (`#[deprecated(since = "5.0.0")]`): 出力は GLSL 構文 (`vec3` / `mix` 等) で、HLSL を取る Unity Shader Graph では compile できない `GlslShader` は GLSL の source しか持たないので HLSL を作れない 移行: 同じ木を `HlslShader` で transpile して同名の関数を使う (出力は変えていない)
- `npr::CompiledColorPipeline::fallback_op_count`: すべての `NprColorNode` variant が native opcode に compile されるので常に 0 移行: 呼び出しを消す (opcode 数は `native_op_count`)
- `compiled::SHADER_UNSUPPORTED`: 2.2.0 からすべての node を transpile するので中身 (4 件) が古く、`shader_unsupported_nodes` は常に空を返す 公開型 `[&str; 4]` を変えずに残す 移行: `shader_unsupported_nodes(&node)` を使う
- `primitives::sdf_cylinder_infinite`: `sdf_infinite_cylinder` と bit 単位で同じ重複 `SdfNode::InfiniteCylinder` と他の primitive の命名に合う `sdf_infinite_cylinder` を残す 移行: 名前を置き換える (値は bit 単位で同じ)
- `cache::CacheConfig::disk_cache_dir` / `persist_on_evict`: 実装されておらず、`MeshCache` は disk を読み書きしない (実装はせず非推奨にした) 移行: 構造体は `CacheConfig { max_entries, ..Default::default() }` で作り、永続化は `io::save_abm` / `ChunkedMeshCache::persist_dirty` を使う
- `mesh::PointCloudSdf::new` / `mesh::point_cloud_to_sdf`: 点と法線の数の不一致と `k_neighbors = 0` で panic する 次の major で返り値を `Result<PointCloudSdf, MeshInputError>` にする 移行: `PointCloudSdf::try_new` を使う (同じ場を返す)

### Removed

- `crispy` の未使用項目 10 件、`compiled::Vec3x8` / `Quatx8` の未使用 method 14 件、`compiled::jit_simd` (`JitSimd`)、`primitives::eval_primitive_unchecked`、`mesh::bvh` の `Aabb` の複製 (移行は冒頭の一覧) `docs/MODULES.md` / `docs/API_REFERENCE.md` / `docs/USAGE.md` / `SECURITY.md` の該当記述も消した
- crate 外から到達できない未使用の関数 (`mod` が private で再 export も無い): `smooth_min_exp_rk` / `smooth_min_cubic_rk` / `perlin_noise_3d_batch8` / `modifier_noise_perlin_batch8` / `sdf_torus_oriented` / `rotation_axis_angle` / `rotation_look_at` / `correct_distance_nonuniform`
- `mesh::mesh_to_sdf` の private な未使用関数 `sdf_triangle` (`#[allow(dead_code)]` 付き、`primitives::sdf_triangle` と重複)

- GLSL / HLSL / WGSL の transpiler の private な未使用項目 `FOLD_EPSILON` / `next_var` / `ensure_helper` / `param` (`GenericTranspiler` に移った後に残っていたもの、`#[allow(dead_code)]` を外した)

### Fixed
- **Behavior change:** `tight_aabb::analytic_aabb` / `compute_tight_aabb*`: `Elongate` を含む木で準位集合の bound が `Unsupported` になり、区間探索だけの box が回転で膨らんだ (Z 軸の円柱を `Elongate` → `Rotate` → `Translate` した帯を 45° に傾けると `preset_large` で ±500 近く、格子が帯幅より粗くなり mesh が崩れた) `Elongate` の準位集合は子の準位集合と `[-h, h]` の Minkowski 和に含まれるので、子の領域を `|A|·h` だけ広げる (`A` は木の上で累積した線形写像、平行六面体 `A·[-h, h]` の厳密な AABB) 同じ機会に `Mirror` / `ScaleNonUniform` (正の有限倍率) / `RoundedBox` / `RoundedCylinder` / `SmoothIntersection` / `SmoothSubtraction` (多項式の smooth max は max 以上) / `WithMaterial` を bound に加え、球・円柱・トーラス・カプセルは回転後の box を「回転した box の box」でなく像の厳密な AABB (球は `r·|A の行|`、円盤は `r·hypot(A_i0, A_i2)`、線分は `|A·seg|`) にした bound が締まるので、該当する木の mesh は同じ解像度で格子が細かくなる 区間探索の `Elongate` (`x − clamp(x)` の相関を捨てるので広めに出る) は変えず、真の集合を含むことを固定した `tests/test_tight_aabb_elongate_oracle.rs` に、帯の閉形式 box (9 角度) / 4 点の折れ線 / 回転した丸い葉の閉形式 / `Mirror` が空になる場合 / 乱数木の全固体点の包含 / 区間包含を固定
- **Behavior change:** `codec_bridge::try_decode_sdf_volume` が壊れた stream で panic した (`try_` の約束に反する): quantizer の step / dead zone を検査せず、大きな step で alice-codec の `dequantize` が `i32` を溢れた (overflow 検査ありの build で panic、無しで wrap した値)、逆 wavelet 変換の加算も同様、`width · height · depth` と rANS の histogram を信じたので任意の大きさの確保を求められた 次を `Err` で返す: 寸法の積の overflow と header の symbol 数との不一致 (`InvalidDimensions`)、`step < 1` / `dead_zone < 0` (`InvalidQuantizer`)、histogram の合計が係数の byte 数と違う・1 つの値が半分以上・512 byte 未満・payload の 16 倍を超える symbol 数 (`InvalidHistogram`、encoder はこのどれも書かない)、逆量子化と逆 wavelet 変換で `i32` を出る値 (`CoefficientOverflow`) 逆 wavelet 変換は alice-codec の `Wavelet3D::inverse` と同じ順序と丸めで加算ごとに検査する実装に置き換えた (溢れない入力では bit 一致、unit test で参照実装と照合) 確保は入力長の定数倍に収まる encoder が書く stream の結果は変わらない (既存の往復と byte 列の oracle が通る) `tests/test_codec_bridge_oracle.rs` に、1×1×1 の volume で逆量子化の閉形式 `max(dz,1) + (|q|−1)·step + step/2` が `i32` に収まる境界の両側、2×1×1 / 3×1×1 で CDF 5/3 の逆変換の閉形式と溢れの境界 (後の加算に入らない溢れを含む)、各 field の拒否、encoder の 6 経路 (raw / rANS × i16 / i32、lossy、軸ごとの格子間隔) の stream の全 byte・全 bit の反転と全長の切り詰めで panic しない (切り詰めは必ず `Err`) ことを固定
- **Breaking:** `compiled::GpuEvalFuture` の soundness: lifetime の無い生ポインタを持ち、評価器を drop してから `wait` / `resolve` を呼ぶと safe code で解放済みの memory を読んだ `GpuEvalFuture<'a>` にして評価器を借用させる (移行は冒頭の一覧) drop が compile error になることを `compile_fail` の doctest で固定し、CI の test job と `scripts/preflight.sh` で `--features gpu` の doctest として走らせる (件数 2 未満で fail)
- **Breaking:** `codec_bridge::SdfVolume::world_pos`: 格子間隔が軸で違う volume で y / z の位置がずれた (間隔を 1 つ、3 軸の最小値しか持たなかった) `voxel_size` を `Vec3` にして各軸の間隔を掛ける (移行は冒頭の一覧)
- **Behavior change:** `cache::ChunkedMeshCache::merge_all`: chunk を内部の `HashMap` の順に連結していたので、同じ chunk の集合でも実行ごとに頂点と index の順序が変わった chunk 座標の `(x, y, z)` の昇順で連結する
- **Behavior change:** `mesh::nanite::generate_nanite_mesh` / `NaniteMesh::select_clusters` / `NaniteCluster::should_render`: Nanite のクラスタ LOD の cut が表面を覆っていなかった (球 r=1、`medium_detail` で視点 z=10・閾値 0.01 で 0 個、z=100 では閾値によらず 0 個、z=3 で LOD 2 の 24 個中 8 個) 原因は 3 つ: cluster の誤差が mesh を見ない大きさの近似で、cluster が 1 個の level だけ別の式になり、子より親の誤差が小さくなりえた / `should_render` が「誤差が閾値を超えたら描く」で標準と逆向き / DAG が隣接 level の球の重なりで、1 つの子が誤差の違う複数の親に属した 標準のクラスタ LOD の cut に直す: 各 level を octree cell (重心で割り当て、深さは `min(前の level, round(log2(解像度 / 8)))`) に分けて cell ごとに 1 group とし、group の親は最も近い粗い level の包含 cell の group、cluster の誤差は SDF 上で実測した `|sdf|` の最大 (三角形を重心座標の格子で sample して局所探索で詰める、正確な距離場なら三角形から表面への片側 Hausdorff 距離) を子の group の誤差まで引き上げた値 (親 ≥ 子)、group の球は子の球を含む `select_clusters` は「group の投影誤差 (誤差 / 球の表面までの距離) が閾値以下 (子が無ければ常に可) で、親の group はそうでない」group の cluster を返し、どの視点でも葉から根までの各経路でちょうど 1 group を選ぶ `should_render` は同じ cut を cluster 1 つの field で判定する (Changed の項) 閾値の単位は角度 (rad、画素 `p` は `p · 2 tan(fov/2) / H`) `NaniteMesh::groups` は level ごとに 1 つから region ごとに 1 つになり、`parent_ids` / `child_ids` は region の親子を指す
- **Behavior change:** `mesh::nanite::generate_nanite_mesh`: cluster を三角形数だけで分割していたので頂点数の上限 (`CLUSTER_MAX_VERTICES`) が保証されていなかった 三角形数と頂点数の両方で詰める `curvature_adaptive` は誤差を半分にする代わりに、法線のばらつきが大きい LOD 0 の cluster を 2 つに分ける (誤差は実測のまま)
- **Behavior change:** `mesh::lod::generate_lod_chain` / `generate_lod_chain_decimated`: `max_error` が mesh を見ず bounding box の対角線 / 解像度の半分を返していた (単位球で実際の距離の数十〜100 倍) SDF 上で実測した mesh から表面への距離にし、細かい level の値を下回らないようにする
- **Behavior change:** `mesh::lod::LodChain::select_by_error`: 閾値を満たす level が無い時に最も粗い level を返し、`LodSelector::select` (最も細かい level) と規則が逆だった 品質優先で最も細かい level に揃える (`select_by_error` の comment「Start from highest detail」も code と逆だったので直す)

- **Behavior change:** `HlslShader::to_ue5_custom_node`: Custom node の body に helper と `sdf_eval` の関数定義をそのまま入れていたため、HLSL は関数の入れ子を許さず compile できなかった body の中で local の `struct AliceSdfCustomNode` を定義して helper と `sdf_eval` をその member 関数にし、instance 経由で `sdf_eval(p)` を返す module scope の data array (lattice の制御点、heightmap) はそれを読む member 関数の `static const` local に移す 距離は `export_ue5_material_function` と同じ
- **Behavior change:** `GlslShader::to_fragment_shader_full`: `RenderConfig::material_slots > 1` では transpile した `float sdf_eval` と multi-material の pipeline (`vec2 sdf_eval` と `getMat` を要求) の型が合わず compile できない shader を返していた 生成時に panic する (doc の `# Panics`、transpile した木は material を 1 つしか持たない) multi-material は `render_pipeline::build_full_shader` に自分の source を渡す
- **Behavior change:** `GlslShader::to_fragment_shader_full`: `dual_sdf` では未定義の `sdf_eval_lite` を参照して compile できなかった scene 自身を `sdf_eval_lite` にする
- **Behavior change:** `render_pipeline::build_full_shader`: `struct Mat` が SDF の scene より後 (BRDF の節) で宣言されていたため、`material_slots > 1` で scene の source が定義する `Mat getMat(..)` (COOKBOOK の例) が compile できなかった `struct Mat` を scene の前で宣言する
- 全 pipeline の shader の header が `Generated by alice-sdf v1.4.0` のままだった crate の version (`CARGO_PKG_VERSION`) を書く
- **Behavior change:** `mesh::nanite::ClusterBounds::is_visible`: `dot > fov_cos − cos α` は円錐と球の判定にならず、半径 0 の球が視線から 90° 外れていても半角 30° の視錐で visible になっていた 半角 θ (`fov_cos = cos θ`) の円錐と、`sin α = r/d` で見込む球が交わる条件 `angle ≤ θ + α` で判定する (doc に追記)
- **Behavior change:** `mesh::nanite::NormalCone::is_backface_culled`: `axis · v >= cos β` は β = 45° の時しか正しくなく、開き角 60° の cone で表向きの面がある視線でも cull していた 全 face が裏向きになる `angle(axis, v) <= 90° − β`、つまり `axis · v >= sin β` で判定する (meshoptimizer の `cone_cutoff` と同じ、β > 90° は cull しない)
- **Behavior change:** `mesh::lod::ContinuousLod::update`: 歩幅 `speed·dt` が目標までの差より大きいと目標を越え、前後で振動し続けて止まらなかった 差が歩幅以下なら目標で止まる 空の chain では何もしない
- **Behavior change:** `mesh::meshlet::build_meshlets` / `build_meshlets_scan` / `build_meshlets_adjacency`: `max_vertices` が 1 か 2 の時、上限を超える 3 頂点の meshlet を返していた 三角形 1 枚が入らない設定は doc の「制約違反は空 Vec」に従って空を返す
- **Behavior change:** `codec_bridge::encode_sdf_volume`: 量子化後の係数を常に i16 に丸めて書いていたため、係数が i16 の範囲を超える体積 (ロスレス設定の `EncodeConfig::lossless()` / `high_quality()` では |距離| > 約 8) は黙って切り詰められ、往復で値が変わっていた (半径 1 の球を [-10, 10]³ の 8³ で: 512 voxel 中 440 が不一致、最大誤差 8.0) 係数が 1 つでも i16 を超える時だけ flags の bit 2 を立てて係数を i32 で書く (bitstream 形式の拡張) 範囲内の入力の出力は従来と byte 単位で同じ decoder は bit 2 を読み、bit 3-7 が立った stream を拒む
- **Behavior change:** `cache::ChunkedMeshCache::load_chunk`: 未 cache の chunk を disk から読むと容量を確かめずに追加していたため、chunk 数が `max_cached_chunks` を超えていた `set_chunk` と同じ FIFO で最古の chunk を追い出す
- **Behavior change:** `destruction::MutableVoxelGrid::remesh_chunk`: chunk の高い側の面で 1 cell 手前で止まっていたため、chunk の継ぎ目を跨ぐ cell が mesh されず、chunk の mesh を並べると全ての継ぎ目に隙間があった chunk は下端の voxel が自分の中にある cell を受け持ち、全 chunk の mesh の和が格子全体の Marching Cubes と三角形単位で一致する
- **Behavior change:** `destruction::MutableVoxelGrid` の dirty の印 (`set_distance` / `carve` / `carve_batch` / `explode`): chunk の下端の面にある voxel は下の chunk の最後の cell も読むので、その chunk にも印を付ける (継ぎ目を編集すると隣の chunk の mesh が古いまま残っていた)
- **Behavior change:** `destruction::operations::explode`: 乱数の 48 bit 値 (`state >> 16`) を `u32::MAX` で割っていたため [0, 1] でなく最大 65536 になり、破片の半径が `radius` の数千倍になって 1 回の爆発で格子全体を削っていた crate 内の他の生成器と同じく下位 32 bit を使う 破片の中心は中心から `0.8·radius` 以内、半径は `[0.2, 0.7]·radius` (doc に追記)
- **Behavior change:** `volume::export::export_dds_3d` / `export_dds_3d_distgrad`: DDS_HEADER の flags が `DDSD_PITCH` と圧縮用の `DDSD_LINEARSIZE` を同時に立て、mip chain があっても `DDSD_MIPMAPCOUNT` を立てていなかった (comment は `0x8` を PIXELFORMAT と誤記) caps の `DDSCAPS_COMPLEX | DDSCAPS_MIPMAP` は mip chain がある時だけ立てる R16 の texel は切り捨てでなく IEEE 754 の最近接偶数丸め (`mesh::quantization::half_encode` に委ねる)
- **Behavior change:** `volume::bake::bake_volume_compiled`: `BakeConfig::generate_mips` を無視して常に 1 level を返していた (`bake_volume` と同じく mip chain を作る)
- **Behavior change:** `volume::gpu_bake::gpu_bake_volume_with_normals`: 引数 `gradient_epsilon` を無視して shader 内で 0.001 に固定していた uniform の空き (`bounds_min.w`) で渡す
- **Behavior change:** `svo::SvoStreamingCache::insert`: 既にある id を入れ直すと古い chunk の byte を `memory_used` から引かず、容量いっぱいなら無関係な chunk を追い出していた 古い entry を先に外す
- **Behavior change:** `gi::IrradianceGrid::get_probe` / `get_probe_mut`: 範囲判定が平坦化した index だけで、`x == grid_size[0]` が次の行の probe を返していた 軸ごとに判定して範囲外は `None`
- **Behavior change:** `terrain::Splatmap::dominant_material`: 右端を越えた `x` が次の行の texel を読んでいた 範囲外は `get_weight` と同じく全 layer の重みが 0 なので 0 を返す
- **Behavior change:** `JitCompiledSdfDynamic::update_params` が `RepeatFinite` の回数を code の読む値 (半分) でなく回数そのもので書いており、更新後の評価が新規 compile と一致しなかった `extract_jit_params` を code generator と同じ source にした
- **Behavior change:** `JitSimdSdfDynamic::update_params` (`extract_simd_params`) の parameter の順と個数が code generator と 14 種の opcode (cone / pyramid / rounded cone / smooth・chamfer・stairs の和積差 / rotate / repeat finite / scale と smooth の組み合わせ 等) で食い違っており、更新後の評価が壊れていた 同上
- **Behavior change:** `JitCompiledSdfDynamic::update_params` / `JitSimdSdfDynamic::update_params` は parameter 数が compile 時と違う木を panic で拒む code は parameter を固定 index で読むので、短い buffer は範囲外を読んでいた
- **Behavior change:** `InstancedSdf::to_instanced_wgsl` の shader が instance の回転を逆変換でなく順変換で点に掛けていた (`InstancedSdf::eval_min` と回転のある instance で不一致、GPU 実測で相対誤差 1e-2 程度) 逆回転 (転置) にした
- **Behavior change:** `OpCode::is_post_process` が bytecode VM の後処理する opcode のうち `ScaleNonUniform` / `ProjectiveTransform` / `LatticeDeform` / `IFS` / `Taper` / `HeightmapDisplacement` / `SurfaceRoughness` を偽としていた `OpCode::modifies_point` が `IcosahedralSymmetry` / `IFS` を偽としていた VM の挙動に合わせた
- **Behavior change:** `SdfNode::node_count` が `ExpSmoothUnion` / `ExpSmoothIntersection` / `ExpSmoothSubtraction` を葉として 1 と数えていた (子を数えていなかった)
- **Behavior change:** `CompiledSdfBvh` の箱: hex prism の x 方向を apothem でなく頂点 (`apothem · 2/√3`) までにした / tube を `max(R, h/2)` の立方体でなく半径 `R + t`、高さ `h/2` の箱にした / pipe を和集合でなく `(a ⊕ r) ∩ (b ⊕ r)` にした / tongue に `(a ⊕ ra) ∩ (b ⊕ rb)` を加えた いずれも形の一部が箱の外にはみ出していた (標本で実測)
- **Behavior change:** Godot の `get_instruction_count` が命令数でなく node 数を返していた
- `aabb::primitives::link_aabb` の y 方向が `l/2 + r2` で `l/2 + r1 + r2` に足りなかった (呼び出し元は無かった、`refit` から使うにあたって直した)
- **Behavior change:** `fbm_noise_3d`: octave ごとの seed を `seed.wrapping_add(i)` で求める debug build で `seed` が `u32::MAX - octaves` を超えると加算の overflow で panic していた (release build の値は不変)
- `scripts/scip_reach.py`: CLI (`src/bin/`) を到達性の起点に加えた CLI からだけ使う item (`export_stl` / `export_ply` / `io::get_info` 等) が L0 に数えられていた
- `scripts/scip_reach.py` / `scripts/scip_index.sh`: repo 内で本 crate に依存する crate (`server/` / `mobile/uniffi-wrapper/` / `bindings/openxr/`) を個別に索引し、その `src/` を起点に数える (`examples/` は L1、`tests/` は数えない) fuzz と同様に、索引ごとに本 crate への参照が 0 件なら失敗する
- `scripts/wiring_guard.py`: `*const T` (raw pointer 型) を `const` item と誤認していた 後続の method が free fn 扱いになり、`.as_mut_slice()` 等の呼び出しが数えられなかった
- `scripts/wiring_guard.py`: 同じ file に同名の item が 2 つ以上ある時は key に所有する型を付ける (`src/x.rs::Type::name`) baseline の 1 行が両方を覆い、一方が新たに未配線になっても検出されなかった
- **Behavior change:** `shell::shell_node` が非対称の shell (`inner_offset != outer_offset`) で内側の厚みを外側にも使い、帯を `[r − inner, r + inner]` にしていた `eval_shell` と doc が定める `[r − inner, r + outer]` になるよう `Onion { Round { child, radius: (outer − inner)/2 }, thickness: (outer + inner)/2 }` で組む 対称の場合 (`inner == outer`) は従来と同じ値
- **Behavior change:** `io::iges::export_iges` が P section の 65-72 桁に P の行番号を書いていた IGES 5.3 §2.2.4.5 どおり、その entity の DE の番号 (2n − 1) を書く 出力の byte 列が変わる
- `io::gltf::export_gltf_json` が `buffers[0]` に `uri` を持たない .gltf を書いており、頂点データが file に含まれていなかった buffer を base64 の data URI として埋め込む (glTF 2.0 §3.6.1.1)
- `io::fbx::import_fbx` / `import_fbx_full` がバイナリ FBX を UTF-8 として読もうとして I/O error を返し、「Binary FBX import not supported」の判定に届いていなかった 先に magic を見て `IoError::InvalidFormat` を返す
- **Behavior change:** `animation::morph(from, to, blend)` が doc の通り `(1 − blend)·from + blend·to` (`SdfNode::Morph`) を返す 従来は `k = 1 − blend` の smooth union で、どの blend でも両方の形が残り、blend 0 / 1 でも `from` / `to` にならなかった
- **Behavior change:** `Track::evaluate` が key の時刻ちょうどではその key の値を返す Step 補間では途中の key の時刻で 1 つ前の key の値を返していた
- **Behavior change:** `diff::tree_diff` が、自身の parameter と子の両方が変わった node (例: offset と子が両方変わった `Translate`) を 1 つの `Replace` にする 従来は子の差分だけを出し、`apply_patch` の結果が新しい木にならなかった (parameter の変更が落ちた)
- `diff::apply_patch` の `DiffError::HashMismatch` が不一致の起きた op の path を返す (入れ子の node では常に空の path だった)
- **Behavior change:** `Sdf2dNode::RegularPolygon` の内部の距離を厳密な凸多角形の SDF にした 頂点の近くで `max(dx, dy)` が辺までの距離より浅い値を返していた (外部の値は不変)
- `llm_schema::schema_summary` の node 数を `SdfCategory::count` / `total` から作る 固定値 (計 126、primitive 72、operation 24、modifier 23) が enum (130 / 74 / 25 / 24) とずれていた
- `Sdf2dNode::FontGlyph` の doc を 64x64 grid (4096 値) に直した (32x32 と書かれていた)
- **Behavior change:** `mesh::hermite` の `extract_edge_crossings` / `extract_hermite` / `HermiteExtractor` が、格子の max 側の面 (x / y / z = `resolution`) に乗る辺を走査していなかった 格子は各軸 `resolution + 1` 頂点なので全辺を走査する 面が bounds の端と交わる場合に交点が増える (閉じた形が bounds の内側にある場合は不変)
- **Behavior change:** `FittedPrimitive::to_sdf_node` の `Box` が `SdfNode::box3d` (全幅をとる) に半幅を渡し、`Cylinder` が `SdfNode::cylinder` (全高をとる) に半高を渡しており、どちらも半分の大きさの node を返していた `FittedPrimitive::distance` と同じ大きさになるよう直した (`primitives_to_csg` の結果も変わる)
- **Behavior change:** `mesh::compute_quality` の aspect 比が `4·√3·A / P²` で、正三角形で 1/3 だった doc の「1.0 = equilateral」どおり `12·√3·A / P²` にした (`min_aspect_ratio` / `avg_aspect_ratio` が 3 倍になる)
- **Behavior change:** `mesh::fit_plane` が、点が厳密に同一平面上にある (共分散行列が特異な) 時に法線の初期値 `(1, 1, 1)/√3` をそのまま返していた 特異な場合は共分散の行の外積 (零空間) を法線にする 非特異な場合は不変
- **Behavior change:** `mesh::quantization::half_encode` が binary16 の subnormal 域 (`|v| < 2^-14`) で値の半分の code を返していた (例: `half_decode(2)` を encode すると 1) IEEE 754 の roundTiesToEven で `full >> shift` を丸める 正規数の域は不変
- **Behavior change:** `mesh::meshopt_filter::encode_filter_quat_one` / `encode_filter_quat_i16` が doc の通り入力の四元数を正規化する 復号は最大成分を `sqrt(1 − x² − y² − z²)` で作るので、長さ 1 でない入力は別の回転に戻っていた
- **Behavior change:** `mesh::meshopt_filter::encode_filter_exp_one` の指数の下限を -126 にした 復号は `2^e` を正規数の bit `(e + 127) << 23` で作るので、`e = -127` は 0.0 になり `|v| < 2^(bits − 128)` の値が 0 に戻っていた
- **Behavior change:** `mesh::overdraw::optimize_overdraw` が既定の視点 (±X/±Y/±Z) で三角形の順序を変えていなかった 向きが逆の 2 方向では各 cluster の 2 つの順位の和が全 cluster で等しくなるため meshoptimizer `meshopt_optimizeOverdraw` と同じ方式 (16 entry FIFO の hard / soft 境界で cluster を作り、平均法線 · (cluster 重心 − mesh 重心) の降順に並べる) にした `threshold` は meshoptimizer と同じ「ACMR の悪化の許容率」(1.05 で 5%、0 以下は soft 分割なし) 従来は未使用だった 凹な mesh の overdraw が減る `optimize_overdraw_with_views` は不変 (doc に逆向きの方向が打ち消し合うことを追記)
- `mesh::optimize::compute_atvr` / `optimize_vertex_fetch` の doc が「`optimize_vertex_fetch` で ATVR が改善する」としていた ATVR は頂点の番号付けに依存しない指標で、番号を振り直すだけの `optimize_vertex_fetch` では変わらない doc を事実に合わせた (code は不変)
- **Behavior change:** `mesh::fit_sphere` が最小二乗になっておらず、半球の点群で中心が大きくずれていた (全球なら回復) 代数的な最小二乗 (`|p|² = 2c·p + (r² − |c|²)` の線形最小二乗) に幾何誤差の Gauss–Newton の仕上げを加えた 全球・半球・球冠のいずれでも中心と半径を回復する 同一平面・同一直線上の点は球を決めないので `None` を返す `inlier_threshold` は結果の inlier 数にだけ使う (従来は当てはめから外れ値を除いていた) `detect_primitive` の結果も変わりうる
- **Behavior change:** `mesh::convex_decomposition` が x 方向に離れた 2 つの部分を 1 つの part にまとめていた 内部の判定が x 方向の偶奇の走査だけで、面に乗る行で偶奇が反転して隙間を埋めていた 格子の境界から空の voxel を 6 近傍で flood fill し、届かない voxel を内部とする 離れた部分は軸の向きに依らず別の part になり、part の頂点数も変わりうる
- **Behavior change:** `mesh::PointCloudSdf` の符号が doc の「K 近傍の重み付き投票」でなく最近傍 1 点の法線だけで決まっていた K 近傍が `1 / 距離` の重みで ±1 を投票する方式にした (K = 1 は従来と同じ、距離の大きさは従来どおり最近傍までの距離) `k_neighbors = 0` は評価時の index の範囲外で panic していたので、`PointCloudSdf::try_new` で error を返す (`new` / `point_cloud_to_sdf` は構築時に panic する)
- **Behavior change:** `mesh::EdgeCrossing::t` が、refine した交点 `intersection` でなく端点の距離の線形補間の t を返していた `start + t · (end − start)` が `intersection` になる t を返す (場が辺に沿って線形なら従来と同じ)
- **Behavior change:** `mesh::convex_hull_from_points` / `compute_convex_hull` の `ConvexHull.vertices` に、構築中に凸包の頂点になり後で内部に入った点が残っていた 面が参照する頂点だけを (追加された順に) 残し、index を詰め直す
- `mesh::mesh_codec::encode_indices` / `decode_indices`: index の差分を `wrapping_sub` / `wrapping_add` で取る debug build で差分が `i32` を超える index 列 (例: 0 の次に 2^31) を渡すと overflow で panic していた (release build の byte 列は不変)
- `mesh::stripifier::unstripify_bound(1)` が `index_count - 2` の underflow で panic し、1 index の strip を渡した `unstripify` も panic していた 3 未満は 0 を返す
- **Behavior change:** `autodiff::principal_curvatures` が判別式に `(k1 + k2)² − (k1² + k2²)` を使っており、球でも k1 ≠ k2 (半径 r で 1.707/r と 0.293/r) を返していた (`gaussian_curvature` は 1/r² の半分) 正しい `(k1 − k2)² = 2(k1² + k2²) − (k1 + k2)²` に直し、接平面への射影の Frobenius ノルムに `−2|Hn|²` の項を入れた (勾配の長さが 1 でない場でも形状作用素の固有値になる)
- **Behavior change:** `SoAPoints::push` が padding (`from_vec3_slice` / `ensure_padding` / `FromIterator` が足す 0) の後ろに点を追加しており、`get(len − 1)` と batch 評価器が push した点でなく padding の 0 を読んでいた また padding の無い状態で push した点の最後の端数の lane 群は、`eval_compiled_batch_soa` が原点で評価し、`_into` (と padding 後 256 点以上の `_parallel`) は範囲外の slice で panic していた push は index `len` に書き、配列を常に `padded_len` まで埋める
- `optimize` が入れ子の変換を合成した結果の恒等変換 (`Scale(2)·Scale(0.5)`、打ち消し合う `Translate`) を残していた 合成の後にもう一度恒等変換を畳む (距離は不変)
- **Behavior change:** `npr::compiled_color::emit_wgsl_bytecode_evaluator` が返す WGSL の色の法則が CPU (`npr::toon` / `npr::composition` / `npr::hatch` / `npr::motion`) と `npr::shader_glue` の helper と食い違っていた toon (`floor(t·b)/b` → `min(floor(t·b), b−1)/max(b−1, 1)`)、soft toon (帯の上限と smoothness の下限 0.001)、posterize (`/L` → `/(L−1)` と clamp)、bloom (閾値以下で入力色 → 黒)、vignette、hatch (線の法線でなく線の方向に射影しており、mask も常に 1 だった)、speed line (mask が常に 1、焦点と count 0 で 0) を CPU と同じ式にした GPU で program を評価した色が変わる
- **Behavior change:** `io::gltf` の書き出しが texture slot の `uv_channel` を捨てていた 0 以外なら `textureInfo.texCoord` を書く (glTF 2.0 §5.36)
- **Behavior change:** `StandardMaterials::water` の屈折率が既定値 1.5 のままだった 1.33 にする
- **Behavior change:** `GpuEvaluator::eval_batch_pooled` / `eval_batch_auto` / `eval_batch_async` / `eval_batch_full`: workgroup の数を 256 で割って求めていたため、`WgslShader::with_workgroup_size` で 256 未満にした shader では一部の点しか評価されず残りの出力は 0 のままだった (workgroup 64・1000 点で 744 点) `eval_batch` と同じく shader の workgroup size で割る
- **Behavior change:** `GpuEvaluator::new_dynamic` で作った evaluator の `eval_batch` / `eval_batch_pooled` / `eval_batch_async`: parameter buffer (binding 3) を持たない 3 binding の bind group を使っていたため wgpu の validation error で panic していた `eval_batch_full` と同じ 4 binding の bind group を使う
- **Behavior change:** `GlslShader::to_fragment_shader_full` / `render_pipeline::build_full_shader`: `PI` / `TAU` を `biome_terrain` の時だけ定義していたため、既定の `RenderConfig` (昼夜 cycle が `TAU` を使う) では未定義の識別子で compile できなかった 常に定義する また `#version 300 es` に無い `gl_FragColor` に書いていた (GLSL ES 3.00 で廃止) `out vec4 fragColor;` を宣言してそこに書く

## [4.1.0] - 2026-10-07

### Added

- `SdfNode::BellPull` (`SdfNode::bell_pull`、`transforms::BellPull`): 押した所が引かれる形を Gaussian の bell (最大 2 つ、幅は共通) の domain warp で表す 点 `p` は `x(p) = p − Σ v·exp(−|p.xy − g − v|² / 2σ²)` から来る (z は動かない、押した点 `g` はちょうど `v` 運ばれる) 傾きの和 `S = Σ|v|·e^(−1/2)/σ` を `MOST_SLOPE` (0.95) までに限るので写像は一対一 (行列式 ≥ (1 − S)²) で折り返さず、値は `child(x(p)) / Λ` (`Λ = 1 + S`) なので 1-Lipschitz の子には距離の下界になる 幅は `LEAST_SIGMA` (1e-18) 以上 `MOST_SIGMA` (1e18) 以下に限る (`2σ²` が正規の有限な f32 のまま、指数が pull の点で 0 / 0 や遠方で ∞ / ∞ にならない) 読み込み時も同じ検査をかける CPU の評価・勾配・区間・Lipschitz・GLSL / WGSL / HLSL (Unreal corpus) に対応、bytecode への compile は明示的に拒否 (`UnsupportedPrimitive`) 新しい variant は保存形式 (bincode) の番号を保つため enum の最後 (137) 試験 `tests/test_bell_pull_oracle.rs` (閉形式の形状を f64 の式と 729 点で、押した点の移動、ヤコビアンの行列式と傾きの上界を 3 場面 × 2197 点、1-Lipschitz と距離の下界、不正な値と折り返す pull の拒否と 0.95 の境界、保存形式の再検査) 変異で red: warp の符号の反転・Λ = 1・折り返しの検査なし
- `GlslShader::transpile_with_live_pull`: BellPull の pull を uniform (`uPull` / `uPull2` / `uPullSigma`) から読む GLSL (page が毎 frame pull を動かしても shader は 1 度の compile) example `bell_pull_live` uniform は page が送る任意の値なので shader 側で `BellPull::new` が受け入れる範囲に寄せる (幅を `LEAST_SIGMA`..=`MOST_SIGMA` に、傾きの和が `LIVE_SLOPE` (0.94) を超える pull は 2 つの v を `LIVE_SLOPE / S` 倍) ので、どんな値が来ても写像は一対一 試験 `the_live_pull_clamps_uniforms_that_would_fold_the_shape` (C++ shim で shader と CPU を、S = 1.6 / 幅 1e-30 / S = 1 の 3 場面 × 96 点、各 pull の点を含む) 変異で red: 傾きの縮小なし・幅の clamp なし
- `GlslShader::transpile_with_scale`: `transpile` の出力はそのままに `vec2 sdf_eval_scaled(vec3 p)` を足す (`.x` は `sdf_eval(p)` と同じ bits、`.y` は `eval::eval_scaled` の尺度) shader の tracer は `.x` で進み `abs(.x) * .y < eps` で当たる 試験 `tests/test_glsl_cpu_shim.rs`: GLSL を C++ で compile し、GLSL 仕様から書いた built-in (`tests/common/glsl_cpu_shim.h`) で CPU 上で実行して corpus の `sdf_eval` と `eval` を突き合わせ (9856 値)、`.x` と `.y` を CPU の値と尺度に CI の test job と preflight でこの試験を feature `glsl` 付きで数えて走らせる (7 件未満で失敗、compiler 不在は `ALICE_SDF_REQUIRE_CXX` で失敗、Windows を除く) 既定の feature では 0 件になり、これまで CI で走っていなかった
- `eval::eval_scaled`: 値とその場の尺度 `(d, s)` (`d` は `eval` と同じ bits、`d · s` は子の法則の単位での値)
- `transforms::grid_warp_from_triangles` (`affine_posed_to_rest` / `GridWarpBuildError`): rest と posed の三角形の組から `GridWarpData` を作る
- 試験 `tests/test_stored_variant_index.rs` と `tests/fixtures/sdf_node_variants.tsv`: 保存形式 (bincode、legacy) は variant を enum の位置で番号付けするので、全 variant の番号を固定する (記録済みの番号は動かさず、新しい variant は最後にだけ足せる) source から読んだ順が encoder の番号と一致することも corpus の根で確かめる 途中に variant を差し込む変異で red

- `rust` feature: `compiled::rust::RustSource::transpile(&SdfNode)` が依存の無い Rust source (`pub fn sdf` / `pub fn normal`) を出力する
  距離は `eval_compiled`、法線は `eval_compiled_normal` と bit 一致、未対応の opcode は `RustTranspileError::UnsupportedOpcode` を返す
- `tight_aabb::analytic_aabb`: 準位集合の bound を木の上で伝播する境界箱 (sphere / box3d / cylinder / torus / capsule と剛体変換・一様 scale・offset・CSG に対応、それ以外は `Unsupported`)
- `scripts/wiring_guard.py`: production から呼ばれない `pub` item と理由の無い `#[allow(dead_code)]` の新規追加で CI を失敗させる (既存分は `scripts/wiring-baseline.txt`)
- `scripts/gen-oracle-status.py` / `scripts/gen-wiring-status.py`: `docs/oracle-status.md` / `docs/wiring-status.md` を生成する (走査 0 件で失敗)
- `scripts/ci_test_coverage_check.py`: feature で切り替わる test file / 分岐を、その feature 付きで実行する CI step が無いと失敗する
- `scripts/docs_lint.py` / `scripts/readme_sync.py`: 公開文書の語彙と CHANGELOG の構造を検査し、README の feature 表・MSRV・使用例と `docs/MODULES.md` を code と突き合わせる
- `docs/MODULES.md` (公開 module の一覧)、`SECURITY.md`、`docs/GETTING_STARTED.md` / `docs/TEXT_TO_3D.md` / `docs/INTEGRATIONS.md` (日本語版あり)
- `scripts/scip_index.sh` / `scripts/scip_reach.py`: rust-analyzer の SCIP 索引で参照を定義に解決し、公開 item を「どこからも届かない (L0)」「example からだけ (L1)」「live」に分ける 新しい L0 と、L0 でなくなった `scripts/integration-baseline.txt` の行で CI を失敗させ、`docs/integration-status.md` を生成する (CI の `scip` job)
- `tests/test_node_backend_matrix.rs`: `SdfNode` の全 variant を木と区間の評価器・compile・JIT (scalar / SIMD)・MSL・Rust 出力に通し、C / Python のコンストラクタの有無と併せて `docs/node-support.md` と突き合わせる 対応が変わったとき、テスト用の入力が無い variant があるとき、shader の dispatch に `_ =>` が入ったときに失敗する

### Changed

- `raycast::raymarch` / `raymarch_with_config` / `raymarch_detailed` (と batch / render): `|d| · s < ε` (`s` は `eval_scaled` の尺度) で当たりとし、step の下限を `min_step / s` にする (圧縮する warp の中で、尺度で割った値の小さな外れを当たりと読まない) `RaymarchResult::ran_out` で step を使い切った ray と外れを分ける
- `SDF_SEMANTICS_ID` を `db7ff4a4…` に (golden に `bell_pull` の行を足しただけで既存の行は同じ bits、`dca9b092…` は `PREVIOUS_SDF_SEMANTICS_IDS` に残り VerifiedPrevious、`tests/sdf_semantics_id.rs` `the_dca9b092_rows_are_unchanged` が確かめる) 刻印付き heightmap の fixture を取り直し、`dca9b092…` の写しを `heightmap_stamped_dca9b092.png` に残す

- **Behavior change:** `compute_tight_aabb*` は区間探索の結果と `analytic_aabb` の交差を返す 回転した形状の箱が膨らまなくなった (型は不変、`Unsupported` の木は従来と同じ結果)
- README を再構成した: 決定性の範囲と CI での検証環境、Cargo feature 表 (AGPL の crate をリンクする `physics` / `codec` / `sdf-cache` を明示)、検証状況、ライセンスの適用範囲 旧 README の長い節は `docs/` の上記 3 文書へ移した
- crate doc (`src/lib.rs`、docs.rs の表示) を README と同じ使用例と feature 表にした
- `oracle-status.yml` / `wiring-status.yml` は台帳が tree と一致するかを確かめるだけになった (commit しない、`contents: read`) 台帳は変更と同じ commit で再生成する

### Fixed

- `scripts/docs_lint.py` reported an empty `[Unreleased]` (the state right after a release) as "check `categories` compared nothing", so no release could pass the docs gate; an empty section now passes and an `[Unreleased]` with entries but no category heading still fails
- `SdfCategory::count()` / `SdfCategory::total()` が 4.0.0 で追加した variant を数えておらず 72 / 24 / 7 / 23 (計 126) を返していた 正しくは 74 / 25 / 7 / 24 (計 130) 1 variant につき 1 node を作って `category()` で数え直す test を追加し、表がずれると red になるようにした 同じ数を書いていた文書 (ARCHITECTURE / USAGE / bindings・unreal-plugin の README / skills) も更新
- `operations::smooth_min_exp` / `smooth_min_exp_rk` が `|k·a|` が約 88 を超える有限の入力に `±inf` を返していた
- 退化したパラメータで panic していた: `solid_angle` / `pie` / `parabola_segment` / `capsule` / `regular_polygon` の負・NaN の寸法、`noise` の巨大な座標 (debug)、`heightmap_displacement` の幅 0 の map、`surface_roughness` の octaves 32 以上 (24 で打ち切る)
- `io::import_glb_bytes` が破損した GLB (範囲外の参照、整数 overflow、巨大な確保) で panic していた `IoError` を返す
- `raymarch` が退化した field で光線 1 本に数十秒かかっていた ステップ予算に上限 `MAX_STEP_BUDGET` を設けた
- `eval_interval` の `Scale` / `ScaleNonUniform` が係数 0 / NaN / inf で反転した区間を返していた `Interval::entire()` を返す
- CI: feature 付きの integration test 28 本と `test_round_tie_parity` の `jit` / `hlsl` 分岐が実行されていなかった
- CI: push の変更検出が、cancel / red になった run の変更を次の push で取りこぼしていた

## [4.0.0] - 2026-09-30

### Added — `scripts/downstream_check.py` (publish 前の下流影響 gate、local 専用)

`cargo semver-checks` は「この API 変更は破壊的か」に答えるが、⚠️ **「誰が壊れるか」
には答えない** (自 crate の rustdoc JSON しか見ない)。consumer を見る gate は
repo に 1 つも無かった。

依存 repo を走査して宣言を `path only` / `version only` / `version + path` /
`workspace 継承` に分類し、`index.crates.io` の publish 済 version と caret 突合して
**BLOCKED** (その repo は今 `cargo publish` できない) / **UNBLOCKED-BY-PUBLISH** /
**WILL-RECEIVE** / **UNAFFECTED** を出す。`publish = false` の crate は別カウント
(原理的に registry に出ないので blocked / unblocked に混ぜると opt-out が gate を
red にする)。併せて **path を持つ依存 repo の未 push** を
`git ls-remote origin refs/heads/main` と突合する (remote-tracking ref は fetch 時点の
snapshot なので使わない)。

- ⚠️ **CI には配線しない**。sibling checkout は runner に存在せず、この repo から
  再構成できないので、原理的に動かない。`cargo publish` の前に手で走らせる。
- 走査は `os.scandir` の明示 BFS で `target/` 等を降下前に刈る。⚠️
  `Path.glob("*/*/…")` は **出力を filter するだけで降下を止めない**ので、本機の
  335 GB の `target/` に降りて 120 秒で kill された (深さ 6 で prune あり 4.4 s /
  prune なし 150 s 未完)。深さ 3 と深さ 7 で結果が完全一致することを実測したので
  既定は 3、走査した深さと刈った subtree 数を集計行に出す。
- 空振り防止: 依存 0 件 / publish 済 version 0 件 / 分類 0 件 / network 失敗の
  いずれでも fail する。caret 判定は起動時の self-test 48 case が red なら sweep
  自体を止める (⚠️ **実 corpus は caret 上限を 1 度も踏まないので、self-test なしでは
  caret を反転させても出力が 1 文字も変わらない**)。
- 4.0.0 に対する実測: `blocked=0 blocked_publish_false=0 unblocked=5
  unblocked_publish_false=2 will_receive=0 unaffected=4 unresolved=0 unpushed=4
  depth=3` (46 宣言 / 38 crate dir / 29 repo) ⇒ **publish で壊れる下流は 0、
  `alice-lol` / `alice-lol-ui` / `alice-view` / `alice-bamboo` の publish 塞がりが解ける**。

### Changed — semver-checks が major bump 中に 0 件比較で green を返すのを直した

`cargo-semver-checks` は lint を「その lint が要求する bump が既に満たされているか」で
選別するので、⚠️ **Cargo.toml が crates.io より major 先行した時点で全 lint が不要
判定になり 1 本も走らない**:

```
Checking alice-sdf v3.1.1 -> v4.0.0 (major change)
Starting 0 checks, 254 unnecessary on 8 threads
 Summary no semver update required          <- exit 0
```

`no semver update required` は「問題なし」と読めるが、実際は何も比較していない。
この 4.0.0 は **unique 102 件の breaking を 1 件も列挙されないまま** publish 直前まで
来ていた (下記 discriminant 98 件 / `#[non_exhaustive]` 2 件 / struct field 2 件)。

`scripts/preflight.sh` と `.github/workflows/security-audit.yml` の両方で、走った
check 数を読み戻し、**0 または読めない時のみ** `--release-type patch` で 2 本目を
走らせて N>0 を要求する。⚠️ exit 100 は breaking な release の正常な結果なので判定に
使わず、**check 数が 0 でないこと**を hard gate にする (green な run が偽装できない
唯一の量)。1 本目が比較できていれば 2 本目は走らせないので、通常の push に baseline
再 build を課さない。

### Changed (breaking) — `SdfNode` / `OpCode` を `#[non_exhaustive]` に

variant の追加は破壊的変更なので、この 2 つの enum に variant を足すたびに
major が必要だった。4.0.0 で `#[non_exhaustive]` を宣言し、**これ以降の
primitive / opcode 追加を minor で出せる**ようにする。

`#[non_exhaustive]` 自体の影響は **`match` に wildcard arm (`_ => ...`) が
必要になること**。⚠️ ただし同 release で discriminant も動いているので、
この enum に触る呼び出しが見るべき breaking は 2 つある (下の
「discriminant が 98 variant ぶんずれた」を併せて読む)。
enum 単位の `#[non_exhaustive]` が禁じるのは exhaustive match であって
variant の構築ではないので、`SdfNode::Sphere { radius }` のような struct
literal も `SdfNode::sphere(r)` のような constructor も従来どおり使える
(構築を禁じるのは variant 単位に付けた場合)。`alice-lol` は `emit.rs` の
`match` が既に `_ => return None` を持ち、構築側は struct literal と
constructor の併用なのでいずれも影響なし。

同 release で `SdfNode::MetricBall` / `MetricBlend`、`OpCode::MetricBall` /
`MetricBlend` を追加している (下記)。この 2 つが `#[non_exhaustive]` を入れる
きっかけになった最後の「major を要求する variant 追加」。

### Changed (breaking) — `SdfNode` / `OpCode` の discriminant が 98 variant ぶんずれた

上記 2 variant を **末尾でなく `Gyroid` (index 29) の直後に挿した**ため、それ
以降の全 variant の discriminant が **+2** 動いた (`Heart` 30 → 32 …
`Terrain` 127 → 129、98 variant すべて delta は +2)。`#[repr]` を持たない enum
なので言語仕様上 discriminant は不定値だが、**`as isize` / `as u32` で数値化して
serialize / index / FFI に渡している呼び出しは黙って壊れる**。

- 該当は `SdfNode` 98 variant と `OpCode` の同数。`cargo semver-checks` の
  `enum_no_repr_variant_discriminant_changed` が全件を挙げる。
- 依存 30 repo を走査した範囲では **`SdfNode` / `OpCode` を数値化している
  呼び出しは 0 件** (`ALICE-Manga/src/export.rs:181` の
  `mem::discriminant` は同一 build 内での比較なので影響しない)。
- **永続化した discriminant を跨って読む場合は再生成が必要**。値は build 間で
  一致する保証が元から無いので、4.0.0 固有の問題ではなく、ここで初めて実際に
  動いたというだけ。

⚠️ **`#[non_exhaustive]` を入れた後も、variant は末尾に足す**。末尾なら
discriminant は 1 件も動かない。今回の 98 件は挿入位置だけが原因。

### Added — 計量そのものを値にする 2 node と、場の主張を測る 2 API (2026-09-27)

距離場はどれもユークリッドノルムで書かれている `‖p‖₂ − r` が球、
`‖p‖∞ − r` が立方体、`‖p‖₁ − r` が八面体で、**式は同じでノルムだけが違う**
その「ノルム」を parameter にしたのが今回の追加。

- **`SdfNode::MetricBall`** — 重み付きノルム `w₁‖p‖₁ + w₂‖p‖₂ + w∞‖p‖∞` の球。
  重みは検証済みの `alice_det_math::metric::MetricWeights` 経由でしか渡せない
  (負の重みは単位球が凸でなくなり計量でなくなる) `eval_lipschitz` が返す上界は
  **推定でなく閉形式** `√((w₁+w∞)² + 2w₁²) + w₂` で、corpus の差分商 property
  test がそれを実測で裏取りする。立方計量は 1-Lipschitz、八面体計量は √3
  (= 距離を過大申告する = 薄い面を踏み抜く側)。
- **`SdfNode::MetricBlend`** — 2 つの場を球状の皮で混ぜる。`radius` の内側は
  内側の場が **bit 一致で**そのまま、`radius + skin` の外側は外側の場が
  **bit 一致で**そのまま (重みは端で厳密に 0 / 1、補間は端点厳密)。つまり
  バブルを置いても外の世界は 1 bit も動かない。皮の上では勾配に
  `|f_in − f_out| · |∇w|` が乗り、この第 1 項はこの node の性質ではないので
  `eval_lipschitz` は **推測せず INFINITY を返す**。
- **`measure::measure_tension`** — 領域上の差分商の最大と最小を実測する。
  静的上界が「法として何を許すか」を言うのに対し、これは「ここで実際に
  何が起きているか」を言う。`max > 1` は距離の過大申告 (踏み抜き)、
  `min < 1` は緩み (marcher の step 数が増えるだけで正しさは保たれる)。
  皮の張力のように **2 つの法が出会う継ぎ目**は、どちらの静的上界でも
  記述できないのでここでしか測れない。
- **`fidelity::distance_fidelity`** — `eval_lipschitz` の float を
  `NeverOverReports` / `OverReportsBy` / `Unbounded` の 3 値にし、
  `safe_step_scale()` で marcher の除数を直接返す。`L > 1` が踏み抜きを
  意味することは doc にしか書かれていなかったのを型にした。

corpus に 4 node (`metric_ball_cube` / `metric_ball_octahedron` /
`metric_ball_mix` / `metric_blend`) を追加したので、5 経路 parity・Lipschitz
主張・AABB 保守性・区間包含・naga validate・det golden の既存 gate が
そのまま新 node にも効く。

### Changed

- `alice-det-math` 0.2 → 0.3 (`metric` module を使うため、追加のみで既存
  function の bit は不変)


### Fixed — 区間包含と helix の場が壊れていた 3 件 (2026-09-27)

`tests/test_interval_soundness.rs` を足して見つけた。既存の
`interval_eval_contains_point_values` は箱ごとに 8 頂点 + 8 内点を見るので、
**標本の隙間にある破れ**は通り抜けていた。新しい oracle は点の当たり外れに
依存しない 2 つの性質を見る:

1. **八分木の包含単調性** — 箱 `B` を 8 分割した子 `B'` について
   `eval_interval(B') ⊆ eval_interval(B)` が成り立たなければ、証拠点を
   探すまでもなくどちらかが誤り。これは `alice-lol` の判定器が実際に行う
   細分 (`box_children` + `BALL_PROBE_DEPTH`) そのものなので、破れは判定器の
   hot path の破れになる。
2. **勾配に沿った敵対的な極値探索** — 箱の中を `eval_gradient` で下り / 上り、
   見つけた極値が区間に入っているかを見る。無作為標本が見逃す witness を
   狙って探す。

修正した破れ:

- **`PolarRepeat` の扇形が `count ≤ 2` で潰れていた** — 折り返し後の z 幅を
  常に `max_r · sin(ha)` としていたため、`ha ≥ π/2` (count 1 / 2) で
  `sin π ≈ 0` となり z が 1 点に縮み、x の下限も 0 のままだった。`alice-lol`
  側ではこれが **「重なりなし」の偽の証明**になっていた (`flange_mount` の
  cell で区間 `[0.05, 1.10]`、実際の場は `−0.71`)。`ha ≥ π/2` では
  `x, z ∈ [−max_r, max_r]` に切り替える。
- **`ScaleNonUniform` の区間が負値で上下反転していた** — `lo` に最小係数、
  `hi` に最大係数を掛けていたので、子の区間が全て負だと `lo > hi` になる
  (例 `[−0.5, −0.25]` × 0.8 / 2.5 → `[−0.4, −0.625]`)。`eval` は最小係数
  1 つを掛けるだけなので、区間もその 1 係数でスケールする (符号も処理)。
  debug build では `Interval::new` の assert が発火し、release では `hi` が
  本来包むべき値より下にある区間がそのまま流れていた。
- **`Rhombus` の外接球半径が `round_radius` を落としていた** — 丸めの分だけ
  形は大きいので、包含が丸め半径ぶん狭かった。

同時に `Helix` の場そのものを修正した: 曲線までの二乗距離
`r² + R² − 2rR·cos` が曲線上で f32 の桁落ちにより微小な負になり、`sqrt` が
NaN、`NaN.max(d_cap)` が **cap 側の距離を返していた** (曲線上で `−0.309`、
tube の法では `−0.0999`)。GPU の `max` は NaN をそう扱う保証がないので、
CPU / GPU 一致の観点でも危うい。WGSL / GLSL / HLSL の helper も同じ形に
揃えた (演算順序も CPU に合わせた)。

corpus に退行 test を追加 (`polar_repeat_1` / `polar_repeat_2` /
`scale_xyz_interior`) — 修正前の実装に戻すと新 oracle が落ちることを確認済み。
距離が動くのは helix の曲線上のみで、`test_det_golden` の既存 entry は不変
(新 3 entry のみ pin を追加)。

### Changed — 区間演算を外側丸めにした (2026-09-28)

Rust に丸めモード制御が無いので、round-to-nearest の結果を 1 ulp 外側にずらす
形で外側丸めを実装した (単一 IEEE 演算は厳密値の半 ulp 以内なので健全)。
`next_down` / `next_up` は MSRV の都合で bit 操作の自前実装。

- 値を**計算する** op を全て外側丸めに: `sqrt` / `sqr` / `expand` / `Add` /
  `Sub` / `Mul` (interval × interval, × f32) / `length` / `length_xz`
- `Interval::new` 自体を `Interval::outward` 経由にしたので、未監査の call site
  も「1 ulp 緩む」側に倒れる (soundness を落とさない default)
- 値を**選択するだけ**の op (`min` / `max` / `hull` / `clamp` / `abs` / `neg` /
  `intersect`) は厳密のまま

併せて `stairs` の 3 arm が「(a, b) 空間で 1-Lipschitz」と仮定して中心標本 ±
半対角で包んでいたのを撤去した (`glsl_mod` は周期境界で跳ぶので仮定が成立しない)。

`test_det_golden` の pin は不変、`alice-lol` の判定器の未決定率も変化なし。

### Added — 外側丸めを迂回できなくする guard (`scripts/interval_outward_guard.py`)

上の健全性は「値を計算する arm は全て `Interval::new` / `Interval::outward` を
通る」という不変条件に依存していて、それを機械が見ていなかった。新しい arm を
`Interval { lo, hi }` と書けば widening を素通りするが、包含 oracle は点を標本
するので**標本していない隅で 1 ulp 足りない区間**を見つけられず 0.000e0 のまま
になる。

そこで `src/` 内の raw literal を検出し、許す場所には理由を書かせる:

```rust
// ALLOW-RAW-INTERVAL: <なぜこの境界は広げなくてよいか>
```

を literal の開始行か直前 3 行に置く。現状の許可は 13 箇所 (選択のみの op と、
`point` / `ZERO` / `EVERYTHING` / `sqr` の 0 下界のように構成上厳密なもの)。
理由が 12 字未満のものと、literal が無くなったのに残った marker も fail にする
(allowlist が、正当化している code から離れていくのを防ぐ)。

`scripts/preflight.sh` と `security-audit.yml` の両方に入れた。`scripts/**` が
workflow の path filter に無く guard を直しても CI が再実行されない状態だったので
併せて追加した。guard が壊れた時に落ちることは、raw literal / 短い理由 / 残留
marker の 3 通りを実際に仕込んで red を確認している。

### Added — 第三者表記 (`THIRD-PARTY-NOTICES.md`)

距離関数の**数式の形**の出典 (Inigo Quilez 34 file / Mercury hg_sdf 15 file /
Perlin の勾配表) を 1 箇所に集約し、README / README_JP から参照。実装は本
repo 独自の Rust code である旨と、上流のライセンス条項は本 repo 内で未検証
である旨を明記した。

### Added — printability validation (`validity` module)

- `validity` module を新設。「この形状は印刷できるか」に対して **どう確かめたかを
  明示して**答える。`Undecided` を合格に丸めないのが設計の中心。
  - **A: erosion による大域証明** — `prove_erosion` が `Round { radius: -t/2 }`
    (SDF の offset なので厳密) で削った形状を octree + `eval_interval` で調べ、
    三値 `ErosionVerdict` を返す: 削った後も残る材料の witness が取れれば
    `HasThickEnoughRegion`、bound 全体で残らないと証明できれば `EntirelyTooThin`、
    深さが尽きたら `Undecided` (**合格ではない**)。
  - **B: 三角形ごとの局所厚さ実測** — `local_thickness` が重心から `-n` に
    sphere tracing する。内側では `-d(p)` が最近表面までの厳密な距離なので
    step が行き過ぎず、固体を抜けた距離がその点の肉厚になる。1 点 1 点は厳密で、
    標本になるのは *どこで測るか* (= mesh の細かさ) だけ。
  - **overhang は閉形式** — `overhang_stats` が `asin(-n · b)` を返す
    (垂直壁 0 / 水平な下向き面 π/2 / 上向きは負にせず 0)。接地判定は持たないので
    「サポートが要るか」は呼び手の方針に委ねる (箱の底面は π/2 になる)。
  - `validate_for_printing` が A + B + overhang + `MeshValidation` を束ね、
    `ValidityReport::is_printable` は **A が証明であること**も要求する。
  - `export_step_validated` は検証を通らなければ **file を書かず**
    `ValidatedExportError::NotPrintable` を返す。既存の `io::step::export_step` は
    検証しないので、印刷に回す形状はこちらを通す (4.0.0 で既存 API 側を
    validated 経由に統合するかは別途判断)。
  - oracle 12 本 (`tests/test_validity_oracle.rs`) は閉形式のみから期待値を作った:
    板厚 2.0 / 球殻 0.5 / 斜面 π/4 / 水平面 π/2 / 厚板は `HasThickEnoughRegion` /
    0.5 mm 板は `EntirelyTooThin` / 深さ 0 は `Undecided` かつ不合格 /
    薄板の export は拒否されて file が残らない。実装前に red を確認してから書いた。
  - **採らなかった設計を doc に残した**: 「箱が形状の内部と証明され、かつ erode 後の
    外と証明されたら肉厚 < t」は **あらゆる形状で成立してしまう**ので誤り (表面から
    t/2 以内の材料は、後ろがどれだけ厚くても必ず削れる)。局所肉厚は medial axis の
    量で、判定には連結性解析が要る — `alice_lol::law` が `Continuity` を
    「格子解像度依存」として sound 化対象外にしたのと同じ壁。

### Fixed — Unreal CI の engine 存在判定が DL 途中を「ある」と誤認していた

- `scripts/unreal-ue5-ci.ps1` は `Engine\Build\BatchFiles\RunUAT.bat` 1 個の有無で
  engine の有無を決めていたが、`Engine\Build\BatchFiles` は Epic Launcher の DL の
  早い段階で展開される。2026-09-27 に **DL 途中 29.5 GB で `RunUAT.bat` だけが存在する
  状態**を実機で実測した。この状態を通すと UBT / shader compile の段で真因の分かり
  にくい red になる。**size 閾値では判定できない**ことも同時に分かっている: その
  0.4 GB 後 (29.9 GB) には `UnrealEditor.exe` が出現して判定を通過し、install の総量は
  Launcher の「エンジンのみ」構成で 26-30 GB (実測 5.7.4 = 26.4 GB / 5.8.3 = 29.9 GB)
  しかない。判定は file の存在で行う。`Build.version` /
  `UnrealEditor.exe` / `UnrealEditor-Cmd.exe` を加えた 4 点判定にして、不足分を列挙
  した `engine at <root> is absent or incomplete (missing: …)` で弾くようにした
  (editor 本体は DL 後半に来るので完了の代理指標になる)

### Fixed — STEP export が STEP として成立していなかった

- `io::step` は `CARTESIAN_POINT` + `POLY_LOOP` + `FACE_OUTER_BOUND` を並べるだけで
  `CLOSED_SHELL` / `MANIFOLD_SOLID_BREP` / 形状表現 / 単位系を持たず、さらに存在しない
  `#0` を 2 箇所から参照していた (= どの CAD でも開けない)。AP214
  (`AUTOMOTIVE_DESIGN`) の faceted BREP として書き直した: 三角形 1 枚 = `PLANE` 上の
  `ADVANCED_FACE`、境界は `ORIENTED_EDGE`/`EDGE_CURVE` の `EDGE_LOOP` (無向エッジ 1 本を
  隣接 2 面で共有)、`CLOSED_SHELL` → `MANIFOLD_SOLID_BREP` →
  `ADVANCED_BREP_SHAPE_REPRESENTATION` → `SHAPE_DEFINITION_REPRESENTATION`、単位は
  mm (`LENGTH_UNIT`)。tessellate 後に `MeshRepair::repair_all` を通して退化 facet を除去
  (退化 facet は平面を持てず、落とすと shell が開く)。README / README_JP の記述も更新。
  面は依然として平面なので、球は `SPHERICAL_SURFACE` ではなく三角形分割として届く
  (曲面の Phase 2 化は別途)。

### Added — 箱は tessellate せず 6 面で厳密に出す (三相原理 Phase 2)

- 原点中心の軸平行箱 (`SdfNode::Box3d`) は面が厳密に平面なので、Marching Cubes を
  通さず 4 角形 6 枚の `ADVANCED_FACE` として書く。voxel 解像度に関係なく寸法が
  厳密になる (`resolution` の値に依らず体積が `w·h·d` と 1e-6 以内で一致)。
  寸法が機能そのものの部品 (治具 / 嵌合部) を CAD に渡す経路が tessellation 誤差から
  外れる。`StepConfig` に field は追加していない (semver 互換を保つため自動判定)。
  球 / 円柱の解析曲面 (`SPHERICAL_SURFACE` / `CYLINDRICAL_SURFACE`) は seam の扱いが
  reader 依存で壊れやすいので今回は入れていない。

### Added — STEP の独立読み戻し oracle

- `tests/test_step_export_oracle.rs` 4 件。書き出した file を実装を通さずに Part21
  として読み戻し、(1) 全 `#id` 参照が解決する (2) AP214 必須 root 15 種が揃っている
  (3) `CLOSED_SHELL` の面を loop から復元した符号付き体積が `4/3 π r³` と 5% 以内
  (4) 各エッジがちょうど 2 回使われる (閉じている) を検証する。complex entity instance
  (`(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))`) も解釈する。
- `io::step` の既存 unit test を更新: `CARTESIAN_POINT` 数 = 頂点数 + 形状表現の原点 1、
  `VERTEX_POINT` 数 = 頂点数 (位相頂点は mesh 頂点と 1:1)。

### Added — MSL (Metal Shading Language) emit, verified on a real Metal device

- `compiled::msl::MslShader` (feature `msl`, implies `gpu`) turns an `SdfNode`
  into a Metal compute kernel. **MSL is derived, not hand-written**: the WGSL
  emit — already checked against the CPU for every corpus node by the GPU parity
  oracle — is the single source of law and `naga` (`wgsl-in` → `msl-out`)
  translates it. A fourth `ShaderLang` implementation would have meant a fourth
  hand-maintained copy of the 56 `helper_source` laws, which is the drift this
  crate keeps paying for (the mirrored taper that survived in all three
  transpilers until the GPU oracle caught it, `Terrain` emitting GLSL syntax from
  the language-neutral walker, `Elongate` disagreeing with the CPU). `ShaderLang`
  stays sealed at three implementations.
- `tests/test_msl_metal_oracle.rs` (macOS, feature `msl`) is the oracle: every
  corpus node's MSL is compiled by the **Metal runtime compiler**
  (`MTLDevice::newLibraryWithSource`, so no Xcode Metal Toolchain component is
  required) and executed as a compute kernel, then compared with the CPU law on
  the same 2048-point LCG set and the same `1e-4 · max(|d|, 1)` relative
  tolerance the WGSL oracle uses. Measured on an M3: **145 / 145 corpus nodes
  compile and match, worst drift 8.744e-5 (`lattice_deform`)**.
  `ALICE_SDF_REQUIRE_METAL=1` turns "no Metal device" from a skip into a failure,
  mirroring `ALICE_SDF_REQUIRE_GPU`.
- Binding contract: WGSL `@group(0) @binding(N)` maps to Metal `buffer(N)`, and
  `MslShader::sizes_buffer_slot` (one past the highest binding) must hold the
  byte lengths naga needs for the runtime-sized arrays. `fake_missing_bindings`
  is forced off so an unmapped binding is an error instead of silently valid MSL
  that reads the wrong buffer.
- `MslShader::entry_point` is naga's **renamed** function, not the WGSL `main`
  (`main` is reserved in MSL). Using the WGSL name made `getFunction` fail with
  "Function 'main' does not exist" — found by the oracle, which is the point of
  running the kernel rather than only compiling it.


### Added — Unreal Engine compatibility gate (CI builds and tests the plugin on UE 5.7)

- `unreal-ue5` CI job (self-hosted Windows runner, label `ue5`): `RunUAT
  BuildPlugin` compiles and links `unreal-plugin/` for the editor and game
  targets, the editor compiles every `.usf` / `.ush`, and
  `Automation RunTests AliceSDF.Unreal` runs two new automation tests on the
  real DX12 device — `AliceSDF.Unreal.FfiCorpusParity` (every corpus node
  loaded from `.asdf` through `alice_sdf.dll`, `alice_sdf_eval` /
  `eval_compiled` / `eval_compiled_batch` bit-exact against the Rust tree
  evaluator on the `test_det_golden` grid) and `AliceSDF.Unreal.HlslGpuOracle`
  (every corpus node's transpiled HLSL executed as a compute shader and
  compared with the DLL at `1e-4 · max(|d|, 1)` — the crate's first HLSL
  *execution* oracle; naga has no HLSL front end). Script:
  `scripts/unreal-ue5-ci.ps1`, inputs from `examples/unreal_corpus_oracle.rs`
  (`Shaders/CorpusOracle/Corpus/*.ush`, `CorpusOracle/SdfCorpusOracle.usf` and
  `Private/Generated/AliceSdfCorpusManifest.h` are committed and drift-gated).
- `unreal-abi` CI job (GitHub-hosted, `scripts/unreal-abi-check.sh`): the
  shipped `ThirdParty/AliceSDF/include/alice_sdf.h` must equal
  `include/alice_sdf.h`, every header prototype must be exported by the
  cdylib built with `--features unreal` and vice versa, `.uplugin` metadata
  (`VersionName` == crate version, `EngineVersion` 5.x), shader includes
  resolve, generated corpus files current. `docs/UNREAL_ENGINE.md` § CI.

### Fixed — `alice_sdf_version()` reported 1.1.0 since 2.0

- `VersionInfo::current()` held hand-written constants that nobody updated:
  every C caller (the UE5 plugin, the Unity bindings, any FFI user) was told
  the library was 1.1.0 through all of 2.x and 3.0 / 3.1. It now comes from
  `CARGO_PKG_VERSION_*`, and `src/ffi/info.rs` has the two tests that were
  missing — the version had no test at all, which is why the lie kept.
- Found by the UE5 plugin's new startup check (below), on its first run.

### Added — UE5 plugin: the native library is no longer committed, and its version is checked

- `unreal-plugin/ThirdParty/AliceSDF/lib/**` holds only `README.txt` now. The
  `alice_sdf.dll` / `.lib` / `.dylib` in the repository were from 1.7.2
  (2026-02-28): CI always staged a fresh build, so nothing failed, while
  anyone building the plugin from a clone linked against a seven-month-old
  library. `scripts/unreal-abi-check.sh` rejects a committed binary, and the
  release zip ships the real ones.
- `FAliceSdfModule` logs the library's version at startup and reports an error
  when its major / minor differs from the `.uplugin` `VersionName`
  (`AliceSDF.Build.cs` passes that through as `ALICE_SDF_EXPECTED_VERSION`):
  `LogTemp: ALICE-SDF: native library 3.1.0 loaded from ...`.
- `scripts/unreal-ue5-ci.ps1` fails with the PID when an editor from the same
  engine still holds the work directory, instead of dying inside `Remove-Item`.

### Added — UE 5.8 in the CI matrix

- `unreal-ue5` runs once per entry in the `UE5_ENGINE_ROOTS` repository
  variable; it now holds 5.7.3 and 5.8.3. Both pass with the same sources
  (BuildPlugin for editor and game targets, every shader compiled, both
  automation tests, the sample material) — no version gate was needed.

### Fixed — smooth union / intersection / subtraction: one operation order everywhere

- `smooth_min` / `smooth_max` computed `max(k - |a-b|, 0) / k` while the
  compiled, SIMD, BVH and JIT evaluators computed `max(1 - |a-b| * (1/k), 0)`
  from a precomputed reciprocal. The same law, a different f32 rounding: the
  tree and the bytecode disagreed by 1 ulp on five corpus nodes
  (`smooth_intersection`, `smooth_subtract`, `scale_smooth_union`,
  `scale_nested`, `nested`), which breaks the bit-exactness every evaluator
  has owed since 3.1.0. The tree now computes the same reciprocal and calls
  the same law; the SIMD hot path is unchanged. The scalar JIT codegen and
  the GLSL / WGSL / HLSL emit follow the same operation order.
- `tests/test_det_golden.rs` re-pins those five nodes (bits change on every
  platform; the law does not).
- New `tests/test_asdf_roundtrip_parity.rs`: save → load → compile → evaluate
  must be bit-identical to the in-memory tree for every corpus node. Nothing
  covered that path, which is exactly what the UE5 plugin runs.
- `AliceSDF.Unreal.FfiCorpusParity` found this; `test_det_parity`'s sample
  points never hit an affected point.

### Fixed — HLSL transpiler emitted `mix`

- `Morph` emitted GLSL's `mix`, which does not exist in HLSL — the generated
  shader did not compile in Unreal. `ShaderLang` gains `mix_expr` (HLSL:
  `lerp`), like the existing `modulo_expr` / `atan2_expr`.

### Added — UE5 plugin: icon, sample material, working install

- `Resources/Icon128.png`: the plugin browser icon, raymarched by this crate
  (`examples/unreal_plugin_icon.rs`, `--features image`) — a smooth union
  with a ring cut out of it.
- `Shaders/Public/AliceSdfSample.ush` + `Content/Python/create_alice_sdf_sample_material.py`:
  a Custom-node shader and the editor script that builds
  `/Game/AliceSDF/M_AliceSDF_Sample` around it (unlit, two-sided). CI runs
  the script headless and fails if the material does not compile.
- `Config/FilterPlugin.ini`: `ThirdParty/` and `Content/Python/` are kept when
  UAT packages the plugin (the filter drops `/ThirdParty` by default, so a
  packaged plugin had no native library and its module failed to load with
  `GetLastError=126`).
- `AliceSDF.Build.cs` delay-loads `alice_sdf.dll` and stages it next to the
  module; `FAliceSdfModule` looks in `Binaries/<platform>` then
  `ThirdParty/.../<platform>` and logs which one it loaded.
- `release.yml` packages the UE5 zip with `--features unreal`, ships
  `Shaders/`, `Config/` and — on Windows — the import library
  `alice_sdf.lib`, and fails if any of them is missing. Without those a user
  could not build the plugin at all.
- `docs/UNREAL_ENGINE.md`: install section rewritten to the real layout
  (the zip, `ThirdParty/`, delay load, the log line to check), Blueprint
  section replaced with the component's actual 124 nodes and palette groups.

### Fixed — Unreal plugin (it had never compiled on UE 5.7; the DLL in the repo was 1.7.2)

- Runtime (game) target: `SetActorLabel` (editor-only) behind a
  `WITH_EDITOR` helper; `UStaticMesh::SetNumSourceModels` /
  `CreateMeshDescription` / `CommitMeshDescription` / `Build` are editor-only,
  so `AAliceSdfNaniteActor` now builds a plain static mesh with
  `BuildFromMeshDescriptions` in cooked games (Nanite still needs the editor
  pipeline); `NaniteSettings` through the 5.7 accessors.
- `UAliceSdfComponent` derives from `USceneComponent` (it evaluated with
  `GetComponentTransform()`, which `UActorComponent` does not have).
- `FSceneViewExtensions::NewExtension`, `FRHIBufferCreateDesc::CreateVertex`
  2-argument overload, `SceneViewExtension.h` instead of the private
  `SceneRendering.h`, missing `Misc/Paths.h`, `ExportObj/Glb/Usda/Fbx`
  parameter `Bounds` shadowed `USceneComponent::Bounds` (now `HalfExtent`).
- Cargo feature `unreal` = `ffi` + `hlsl` + `glsl` + `gpu`: the plugin calls
  `alice_sdf_to_glsl` / `alice_sdf_to_wgsl` (`GenerateGlsl` / `GenerateWgsl`)
  which `ffi` + `hlsl` did not export (link error). This is what
  `scripts/build_ue5_plugin.sh` always built.
- `include/alice_sdf.h` declares the eight exported functions it was missing
  (`alice_sdf_save_abm` / `load_abm` / `export_unity[_binary]` /
  `export_ue5[_binary]` / `save_lod_chain` / `load_lod_chain`); the plugin
  copy of the header was 15 lines behind and is now identical.
- `AliceSDF.uplugin`: `VersionName` 1.7.2 → crate version, `EngineVersion`
  "6.0.0" → 5.7.0.

### Added — VRChat package: the four static samples (Basic / Cosmic / Fractal / Mix)

- Working collision in VRChat for the first time (the base `AliceSDF_Collider`
  gets a UdonSharp assembly definition, the samples override `Evaluate`, the
  body is sampled and the deepest wall pushes sideways), Cosmic / Mix colliders
  carry the full animated shader law (`animTime`), shaders get `Cull Off` /
  closest-approach acceptance / `_LightDir`, generator scenes are playable
  (descriptor, floor or viewing platform). Details in `vrchat-package/CHANGELOG.md`.
- `examples/vrchat_{basic,cosmic,fractal,mix}_golden.rs` and
  `vrchat-package/HostTests~/StaticParity`; `scripts/vrchat-host-parity.sh`
  runs all seven samples.

### Added — VRChat package: DeformableWall sample brought to the Mochi level

- The player collides with the dented wall (not the flat box), the body is
  sampled feet to eyes and pushed out sideways, walking in presses a body
  groove into the wall, desktop punching with the mouse, `[UdonSynced]`
  dents with strength (not `Time.time`) so they sync, no drilling through
  the thin wall, `Log Events`, shader `Cull Off` / closest-approach
  acceptance / hard-union AO / soft shadow. Details in
  `vrchat-package/CHANGELOG.md`.
- `examples/vrchat_deformable_wall_golden.rs` (5100 points, four dents) and
  `vrchat-package/HostTests~/DeformableWallParity` (29-check scenario);
  `scripts/vrchat-host-parity.sh` runs it.

### Added — VRChat package: TerrainSculpt sample brought to the Mochi level

- The player stands on the sculpted terrain: an invisible support box follows
  the player onto the SDF surface every frame (dig under yourself and you
  fall, build under yourself and you are lifted), desktop sculpting with the
  mouse, `[UdonSynced]` sculpt buffer, `Log Events`, shader `Cull Off` /
  closest-approach acceptance / hard-union AO / soft shadow. Details in
  `vrchat-package/CHANGELOG.md`.
- `examples/vrchat_terrain_sculpt_golden.rs` prints the terrain after six
  fixed sculpts from `alice_sdf::eval`; `vrchat-package/HostTests~/TerrainSculptParity`
  compiles the UdonSharp collider against the shared UnityEngine stub and
  checks its `EvaluateSdf` against that golden (4335 points, 1e-5) plus a
  sculpt / stand / wall / buried scenario. `scripts/vrchat-host-parity.sh`
  runs every sample project.

### Fixed — `Terrain` shader emit was invalid GLSL/WGSL/HLSL, and its law drifted from the CPU

The `Terrain` arm in `transpiler_common.rs` wrote raw GLSL (`float`, `vec2`,
`for(int`, an undefined `vnoise`) regardless of the target language; naga
rejected it in GLSL (unknown function) and WGSL (invalid syntax). The CPU
law separately hashed with `fract(sin(·)·43758)`, the same GPU/CPU-divergent
pattern `SurfaceRoughness` moved away from for `hash_noise_3d` (PCG lattice
hash) before this.

- `SdfNode::Terrain`'s 3-octave fbm now samples `hash_noise_3d` on the xz
  plane (y held at 0, degenerating the trilinear blend to bilinear) on the
  CPU (`eval/mod.rs`) **and** through `ensure_helper("hash_noise")` +
  portable `ShaderLang` ops in the shader emit — same law, one source, no
  language-specific string left in `transpiler_common.rs`.
- `TERRAIN_FBM_GRAD` (the `eval_lipschitz` bound) updated 3.208 → 6.42: the
  new noise's range is `[-1, 1]` (was `[0, 1]`), doubling the per-axis
  gradient bound; `lipschitz_claim_bounds_every_difference_quotient`
  verifies it empirically.
- `Terrain` added to the shared GPU-oracle corpus
  (`tests/common/corpus.rs`) — it was the one node in the "144 nodes
  transpile, corpus oracle covers them" (3.0.0) claim the corpus never
  actually exercised. `every_corpus_node_matches_cpu_through_wgsl` /
  `_through_glsl` now cover it; `test_det_golden.rs` gained its pin.
  `test_det_parity.rs` and `test_evaluator_opcode_parity.rs` (which iterate
  the same corpus but exercise the bytecode compiler) now skip nodes with
  no bytecode law — `CompileError::UnsupportedPrimitive` — instead of
  assuming every corpus entry compiles.

### Fixed — `Elongate` shader law disagreed with every other evaluator

The tree evaluator, VM bytecode (`real::elongate`) and both Cranelift JITs
all implement IQ's cheap elongate — `q = p - clamp(p, -a, a)`, the child
evaluated as-is at `q` — but the GLSL/WGSL/HLSL transpilers emitted IQ's
*exact* elongate (`q = max(abs(p) - a, 0)` plus a `min(max(q), 0)` box
correction on the returned distance), a different law that disagreed by up
to 1.0 on interior points (`elongate(1,2,3, sphere(1))` at
`(0.011, 0.666, 0.515)`: cpu `-1.0`, shader `-1.99`). The shader emit now
matches the other four evaluators; `every_grammar_construct_matches_cpu_on_gpu`
(alice-lol) and the corpus GPU-parity tests confirm it.


### Fixed — `SdfField::distance_and_normal` が `distance` と違う距離を返していた

`CompiledSdfField` は trait の既定実装を `eval_compiled_distance_and_normal` で
上書きしていた。この helper は法線の四面体標本 4 点を再利用し、その**平均**を中心の
距離とする (helper 自身の doc が「approximated」「error ≈ O(epsilon²)」と明記している)。
評価回数は 5 → 4 に減るが、返る距離は `distance` と別物になる。

trait の契約は既定実装が定めている (`(self.distance(..), self.normal(..))`、doc は
override の目的を「both を効率よく計算できる実装のため」と書いており、別の答えを
返すためではない)。呼び出し側はそれを前提にしていた —
`alice_physics::sdf_adaptive::AdaptiveSdfEvaluator::evaluate_and_cache` (1.4.0) は
`distance_and_normal` の距離を cache に格納し、`collide_point_sdf` は `distance` から
接触深さを導く。同じ点について 2 経路が食い違っていた。

実測 (sphere ∪ box、24 点): 上書き側の距離は全点で `distance` より大きく、差は
4.768e-7 〜 7.451e-7。全点が同符号なので丸めではなく偏り。

#### 対応

上書きを削除した。trait の既定実装が適用され、距離は `distance` と同じ 1 回の評価に
なる (法線は従来と同じ四面体 4 点)。評価回数は 4 → 5 で、これは厳密な距離の値段。
2 経路が構造的に一致するので、あとから片方だけがずれる余地がなくなる。

`eval_compiled_distance_and_normal` 自体は残している。4 評価の近似であることが doc に
書かれており、そのトレードオフが欲しい呼び出し側は名前で指定できる。

### Added — SDF ↔ Physics 境界の決定論オラクルと、extern 宣言の順序ガード

`tests/test_physics_bridge_determinism.rs` (9 本)。両クレートが別々に bit-exactness を
主張しているが、その合成は誰も測っていなかった (`grep to_bits|deterministic|bit` が
bridge の 2 file で 0 件)。境界は
`Vec3Fix → world_to_local → f32 → SDF 評価 → f32 → Fix128` で、この f32 区間が
Fix128 エンジンの中の非 Fix128 層にあたる。

反復 64 回 / 訪問順の逆転 / collider 再構築 / 衝突 32 回で `Contact` の全 10 word が
bit 一致すること、bridge が `eval_compiled` と bit 一致すること、球の `|p| − r` が
**bit 厳密**に一致すること (既存 bridge test の許容 0.01 を置き換え)、両 stencil が
解析法線に一致して**外向き**であること、表面上の点が衝突しないこと (内側の陽性対照
付き) を確認する。破壊試験 3 種で red を実測済 — うち法線の符号反転は 9 本中 1 本しか
落ちないので、符号は単位長でも反復でも閉形式でも見えず、解析方向との内積だけが
捕まえる。

`scripts/abi_decl_check.py`。`tests/` と `examples/` の `extern "C"` 宣言を
`src/ffi/` の export と**順序付きの型列**で突き合わせる。`scripts/unreal-abi-check.sh`
step 2a は header と C# を見るので、test 内の宣言は第 3 の宣言箇所として無検査だった。
引数順の誤りは SysV (macOS / Linux) では整数と浮動小数でレジスタバンクが分かれ
独立に採番されるため値が正しいレジスタに着いて通り、Microsoft x64 は位置でスロットを
決めるので落ちる。型の集合では検出できない。preflight の source guard 群と ci.yml に
配線した。

### Fixed — test の `alice_sdf_repeat_finite` 宣言が引数順を入れ替えていた

`tests/test_binding_oracle.rs` の宣言が `(node, f32 × 3, u32 × 3)` で、export は
`(node, u32 × 3, f32 × 3)`。run 36680136653 で Windows のみ red になり、
`repeat_finite` が `Vec3(1,0,0)` で FFI -3.0000001e-1 / native 4.0000004e-1。
実装とヘッダと C# バインディングはいずれも正しく、test 側の宣言と呼び出しのみ修正。

### Fixed — FFI / 公開 Rust API から到達する SoA の境界外 read+write

`compiled::eval_compiled_batch_soa_raw` が `count` を 8 の倍数へ切り上げて走るので、
`count % 8 != 0` のとき caller の allocation の外へ最大 7 要素を読み書きしていた。

関数自身の doc は `out_ptr` must point to valid memory of at least `count` f32s と
書いており、`count should be a multiple of 8` は **should** (助言) だったので、
doc どおりに `count` 長の buffer を渡した caller が境界外に落ちる。到達経路は 3 つ:

- `compiled::eval_compiled_batch_soa_raw` の直接呼び出し (`pub`、prelude 経由で再公開)
- `alice_sdf_eval_soa` (C ABI、`count < 1024` の逐次分岐)
- `alice_sdf_eval_animated_batch_soa` (C ABI、恒等変換の分岐 — こちらは 1024 の閾値が
  無いので `count = 1025` でも起きる)

`count` ぴったりの `Vec<f32>` で呼ぶと SIGSEGV になる。範囲内 (`0..count`) の値は
修正前から native `eval_compiled` と bit 一致しており、壊れていたのは範囲外だけ。

⚠️ この形は **publish 済の 3.1.0 と source が同一**だった。3.1 系にも同じ修正を
backport して **3.1.1 として publish 済** (2026-09-30、tag `v3.1.1`、branch
`3.1.x`)。3.1.0 を使っている呼び出しは 3.1.1 に上げるだけで直る。

#### 対応

- raw 関数を `count & !7` の SIMD + `count % 8` の scalar tail に変更。8 の倍数での
  出力は修正前後で bit 一致 (`count=8` digest `5ce40a654075eaa6`、8/64/256/1024/4096)。
- 矛盾していた記述を整理 (`count should be a multiple of 8` / loop 内の SAFETY の
  「rounded up to multiple of 8」/ FFI 側の「handles the 8-wide alignment internally」)
  と、計算して捨てられていた `_aligned_count` / `_simd_count` を削除。
- `tests/test_binding_oracle.rs` に `soa_must_not_write_past_the_documented_count` と
  `exact_size_buffers_survive_and_agree` を追加。修正を戻すと macOS の malloc が
  heap 破壊を検出して SIGTRAP になる。

### Fixed — terrain / destruction の 3 件

- `destruction::remesh_chunk` の marching cubes cell 原点が voxel の角だったのに、
  corner に入れる距離は voxel 中心で評価したものだったため mesh が半 voxel 斜めに
  ずれていた (球 r=1.5、res16 で `max|‖v‖−r|` 0.218 → 0.0040)。
- `destruction::fracture` が voxel size の x 成分を 3 軸すべてに流用していたため、
  非等方 voxel で破片表面の位置と大きさが狂っていた (grid `[24,48,24]` で
  軸平行表面積 71.11 → 42.67、Cauchy の射影公式 `6πr²` = 42.41)。
- `make_tangent_basis` が左手系を返していた (`v = u × n` なので `u × v = −n`) ため
  破片 mesh の面が内向きに巻かれていた (符号付き体積 −14.41 → +14.17、解析 +14.14)。
  既存 unit test は直交性だけを見て利き手を見ていなかった。

### Fixed — gi / volume の 3 件

- `ConeTraceConfig::num_cones` は pub field なので 0 が公開 API から到達するが、
  `generate_cosine_cones` が `num_cones - 1` を u32 で引いていた (release では
  0..4_294_967_295 の loop)。
- `IrradianceGrid::sample` が格子 index を `clamp(0, n-1)` する一方、三線形補間の
  重みを clamp **前**の座標から作っていたため、probe 中心面を境に 1 セル分の
  不連続が出ていた (2³ / [4,3,2] grid では probe 中心が f32 で厳密に境界を踏むので
  現れず、step 0.8 の 5³ で顕在化する)。
- `volume::generate_mip_chain` / `_distgrad` が常に 2×2×2 の子を読むので、level の
  解像度が奇数になる遷移で最後の slab が落ち、min-downsample が footprint の下界に
  ならなくなっていた (`[10,10,10]` も 10→5 で該当)。module doc の
  "preserves the SDF distance property (closest surface wins)" に反する。
  解像度 chain と段数は不変で、2 冪 (非立方 `64×64×1` 含む) の出力も不変。

### Changed — SH1 の球面調和射影に立体角測度を入れた

`SH1::project` が `∫ f Yᵢ dΩ` の測度を落としていたため、再構成が `f(e)/(4π)` に
なっていた (間接光が約 0.08 倍)。射影側に `4π` を入れ、再構成 (`evaluate`) は
標準の `Σ cᵢ Yᵢ` のまま据え置いた。`sample` / `bake_irradiance_grid` の値は
ちょうど 4π 倍になる (110 値で実測、最悪相対偏差 4.5e-6、符号と方向は不変)。

### Added — 解析解 oracle 4 file (合計 68 本) と、それを走らせる CI step

`tests/test_terrain_destruction_oracle.rs` (28) / `tests/test_gi_volume_oracle.rs` (23) /
`tests/test_binding_oracle.rs` (9 + godot in-module 4) /
`tests/test_hlsl_blinkscript_parity.rs` (8) + `tests/common/hlsl_cpu_shim.h`。

- HLSL / BlinkScript は naga frontend が無いので、emit した HLSL を clang++ で
  native 実行して CPU 法と突き合わせる (GPU / dxc / Vulkan 不要)。corpus 152 node を
  `Hardcoded` / `Dynamic` 両モードで通し、glslang + spirv-val が 304 shader を受理。
  `lattice_deform` のみ 1.276e-4 の乖離が残る (中心差分の f32 増幅、Metal も同じ node を
  最悪値に挙げる) ので実測値付きで許容を開示し、他 151 node は 1e-4 → 1e-5 に締めた。
- 既存 unit test の許容を 6 箇所締めた (`test_bilinear_sample` / `test_bicubic_sample` は
  ±1.0 → 1e-5、`test_normal_at` / clipmap は 0.1 → 1e-6 等)。`test_remesh_chunk` は
  assert が 0 個だったので球面上判定を入れた。
- `test_erosion_smooths_terrain` の「Erosion should generally reduce roughness」は
  既定では成り立たない (hydraulic 侵食は roughness を 1.5〜2.7 倍にする)。平滑化するのは
  thermal 単独なのでそちらに分離した。assert が `>= 0.0` だったため露呈していなかった。
- `ci.yml` に oracle step 5 本を追加し、clippy の feature 集合に `blinkscript` を
  加えた (`src/compiled/blinkscript` は一度も lint されておらず、error 3 件が
  残っていた)。`gpu-parity` job に volume の GPU bake oracle を追加。

### Changed — preflight の --quick が最低限の test を走らせる

`scripts/preflight.sh --quick` は test 群の手前で exit していたため、pre-push hook が
`cargo test` を 1 本も実行していなかった。`cargo test --lib` を `--quick` 内に戻し、
成功時の出力に走った step と走っていない step を列挙するようにした。

### Changed — CI が JIT の parity oracle と FFI の unit test を実行するようになった

oracle の棚卸しで、**書かれているが一度も実行されていない oracle** が 2 箇所見つかった。

**(1) JIT backend の parity arm**。`tests/test_det_parity.rs` と
`tests/test_evaluator_opcode_parity.rs` は `JitCompiledSdf` (scalar) と
`JitSimdSdf` を tree evaluator と突き合わせる arm を持つが、いずれも
`#[cfg(feature = "jit")]` で囲まれている。CI の `cargo test --tests` は
default feature で走り、`jit` 付きの `cargo test` は 1 つも無かったため
(`Build (JIT) [T3]` は `cargo build`)、7,675 行の JIT 経路の値の正しさは
検証されていなかった。

test 本数では退行を検出できない点に注意。default でも `test_det_parity` は
1 件、`test_evaluator_opcode_parity` は 10 件を報告し、消えるのは中の比較 arm
だけである。`test_relaxed_tracing` だけが 8 → 9 と変化する
(`relaxed_tracing_matches_oracle_jit`)。

**(2) `src/ffi` の unit test**。15 本あるが `ffi` feature 付きの `cargo test` が
CI に無く (`Build (FFI + shaders)` は `cargo build`)、registry の handle
lifecycle・panic sentinel・poisoned lock 耐性・compiled / batch / SoA eval が
一度も実行されていなかった。

#### 対応

- `ci.yml` に `Test (integration, JIT parity oracles) [T3]` を追加
  (`cargo test --features jit --test test_det_parity --test
  test_evaluator_opcode_parity --test test_relaxed_tracing`)。
- `ci.yml` の `Build (FFI + shaders)` を `Test (FFI + shaders)`
  (`cargo test --lib --features "ffi,hlsl,glsl"`) に格上げ。
- `scripts/preflight.sh` に同じ 2 step を追加し、ffi を builds 群から test 群へ移動
  (ci.yml と逐語対応を維持)。

crate の主張に対して落ちる job を持たせる原則の適用であり、公開 API の変更は無い。

### Fixed — mesh → SDF の符号が三角形の巻き順に依存し、三角形距離の edge clamp も誤っていた

外部で生成された mesh を SDF として取り込む経路が 2 つの独立した理由で壊れていた。

**(1) 符号が巻き順依存**。`MeshBvh::signed_distance` は `|d|` 最小の三角形を選び、
その面法線との内積で符号を決めていた。面法線は頂点の並び順で向きが変わるので、
場が幾何ではなく入力の書き方の関数になっていた。結果として

- 開曲面 (囲む体積を持たない板) の片側に架空の内部ができる、
- index を逆順にすると場全体が反転する、
- 独立に巻かれた部品を連結した mesh では、巻き方が食い違う部品だけ内外が裏返る。

**(2) `Triangle::signed_distance` の edge 2-0 の clamp が符号反転後に適用されていた**。

```rust
let t2 = clamp01((-v02).dot(p2) / v02.length_squared().max(1e-10));
let d2 = (p2 + v02 * t2).length_squared();
```

真のパラメータ `t*` に対して `clamp01(-t*)` を取ってから符号を戻すので、
`t* ∈ [0,1]` (投影が辺の内側) では `v2` までの距離に落ちて**過大**、`t* < 0`
では無限直線上の点までの距離になり**過小**になる。この結果、閉じていて巻き順も
正しい箱ですら符号が壊れていた ─ 半径 (0.7, 0.5, 0.9) の箱を格子 3165 点で
解析解と突き合わせると **207 点 (6.5%) の符号が食い違い**、最大誤差 2.299。

#### 対応

- `Triangle::closest_point` を Voronoi 領域形 (Ericson, *Real-Time Collision
  Detection* §5.1.5) で追加し、`signed_distance` / `unsigned_distance` の大きさを
  そこから導くようにした。`MeshBvh::closest_point` / `MeshBvh::unsigned_distance`
  も符号ロジックを経由しない専用探索にした。
- `src/mesh/mesh_sign.rs` を追加。`SDF(x) = (1 − 2·T(x)) · UDF(x)` で、`T` は
  padding 付き bounding box の外周から 6 近傍 flood fill して得る到達可能性。
  面法線を一切読まないので巻き順・閉曲面かどうか・連結成分数のいずれにも依存
  しない。表面帯のセルは最近接点から離れる向きへ 1 セルずつ歩いて分類済セルの
  label を取るので、セル未満の分解能で符号が決まる。
- **(breaking)** `MeshToSdfConfig` に `sign_mode` / `sign_flood_fill_resolution`
  を追加。`MeshToSdfConfig::default()` は従来どおり
  `MeshSignMode::NearestFaceNormal` なので、既定の呼び出しの符号規則は変わらない
  (符号の大きさは (2) の修正ぶん正しくなる)。⚠️ **ただし struct に
  `#[non_exhaustive]` が無いので、全 field を並べる struct literal
  (`MeshToSdfConfig { a, b, c }`) は field 不足で compile error になる**
  (`cargo semver-checks` の `constructible_struct_adds_field` 2 件)。
  `..Default::default()` / `..MeshToSdfConfig::fast()` を付けるか、
  constructor (`fast()` / `accurate()` / `hybrid()` / `topology_robust()`) を使う。
  依存 30 repo を走査した範囲では網羅 literal は **0 件** (唯一の下流
  `ALICE-Manga/src/vrm_import.rs` は constructor 経由)。
- **(breaking)** `MeshToSdfConfig::accurate()` の符号規則を
  `ExteriorFloodFill` に変更。「accurate」が名乗るとおり、巻き順ではなく幾何から
  符号を決めるようになった。⚠️ **`accurate()` を呼んでいる既存コードは戻り値が
  変わる** (実 caller: `ALICE-Manga/src/vrm_import.rs:1167`)。3.x の挙動が要る
  呼び出しは `cfg.sign_mode = MeshSignMode::NearestFaceNormal` で戻せる。
  ⚠️ 4.0.0 公開前の版 (3.1.1 まで) の利用者には major bump なので自動では
  届かないが、**3.1.x から 4.0.0 へ上げた時点で届く**ので breaking として扱う。
  副作用として、`accurate()` は退化 mesh (bounding box の全辺が 0 / 非有限) で
  `MeshSdf::new` が `None` を返すようになった。理由が要る場合は
  `MeshSdf::try_new` を使う。
- `MeshToSdfConfig::topology_robust()` を追加。`accurate()` への委譲で、
  「精度」ではなく「mesh の出所が信用できない」ことが選択理由である呼び出し側の
  ための明示的な別名。
- `MeshSdf::try_new` を追加。flood fill の構築失敗を従来規則へ黙って落とさず
  `MeshInputError` で返す。

分解能が精度の唯一のつまみで、およそ 2 セルより薄い壁や隙間は潰れる。
`sign_flood_fill_resolution` (既定 64) を最も薄い形状が数セルにまたがるまで上げる。

#### 検証

`tests/test_mesh_sign_topology.rs` は期待値を解析解 (厳密な箱 SDF / 矩形までの
厳密距離) だけから作り、実装を呼んで期待値を組み立てていない。

| oracle | 実装前 | 実装後 |
|---|---|---|
| 開曲面に内部が無い | 符号不一致 1014/2116 (47.9%) | 0 (0.0%)、最大誤差 0.000e0 |
| 巻き反転で場が不変 | 2135/2197 点が相違 (最大 2.691) | 0/2197、bit 一致 |
| 分離部品 + 巻き不一致 | 符号不一致 1797/3325 (54.0%) | 0 (0.0%)、最大誤差 0.000e0 |
| 閉じた箱 = 解析解 | 符号不一致 207/3165 (6.5%) | 0 (0.0%)、最大誤差 0.000e0 |
| 厚さ 0.1 板の内部が負 | (通過) | 通過 |

決定論は保たれる。セル占有は独立な per-cell 距離クエリ (リダクション無し)、
flood fill は整数 index のみ、浮動小数は加減乗除・比較・`sqrt` だけを使う。

### Fixed — `alice_sdf_mirror` / `alice_sdf_repeat_finite` の宣言が Rust の署名と食い違っていた

`include/alice_sdf.h` と `bindings/AliceSdf.cs` が `alice_sdf_mirror` を
`float mx, float my, float mz` と宣言していたが、Rust の export は
`fn(SdfHandle, u8, u8, u8)` である。整数引数と浮動小数引数は AArch64
(x0-x7 / v0-v7) でも x86-64 SysV (rdi-r9 / xmm0-7) でも別のレジスタ群で渡る
ので、`float` として呼ぶと Rust 側は整数レジスタの残留値を mirror フラグとして
読む。crash しないため気付きにくい。

arm64 / release で実測した値 (半径 1 の球を (2,2,0) へ移動 → X 軸だけ mirror
指定 → 点 (-2,-2,0) を評価、3 通りが分離する):

| 呼び方 | 距離 | 実際に立った軸 |
|---|---|---|
| mirror なし | 4.656854 | — |
| `uint8_t` 宣言 (修正後) | 3.000000 | X のみ = 指定どおり |
| `float` 宣言 (修正前) | -1.000000 | X と Y |

残留レジスタの値は呼び出し文脈で決まるので結果は文脈依存だが、**「毎回変わる」
わけではない**。上記の測定では 3 回連続で同じ -1.000000 が出た。つまり
「たまたま動いているように見えて、呼び出し位置を変えると軸が変わる」種類の
壊れ方であり、テストが 1 箇所でも通ってしまえば見逃される。

影響していた経路は 2 つで、どちらも宣言を直すだけで閉じる:

- Unity — `bindings/README.md` が `bindings/AliceSdf.cs` を Unity へコピーさせて
  いるので、`AliceSdf.Mirror()` がそのまま不定動作だった
- UE5 — `AliceSdfComponent.cpp` の呼び出しは `1u` / `0u` と整数で書かれていたが、
  可視のプロトタイプが `float` なので C++ が暗黙に `1.0f` へ変換していた
  (呼び出し側は変更不要)

`alice_sdf_repeat_finite` はヘッダが `int32_t`、Rust が `u32` で幅は同じだが
符号が違うので `uint32_t` に揃えた。C# 側は負の count が約 40 億回の反復に
回り込む代わりに `ArgumentOutOfRangeException` で落ちるようにしてある。

### Added — `unreal-abi-check.sh` に引数型の突合 (step 2a)

この食い違いが 1.7.2 から 4.0.0 まで残った理由は gate の側にある。
`scripts/unreal-abi-check.sh` の step 2 はヘッダの宣言と cdylib の export を
**名前集合でのみ**照合しているので、型が何であっても通る。step 1 の byte 一致も
複製ヘッダ同士の比較なので、両方が同じ間違いを持っていると検出できない。

step 2a を追加し、`include/alice_sdf.h` の各宣言の**引数型**を `src/ffi/**` の
`extern "C"` 署名と突合するようにした (現在 175 関数で不一致 0)。C の `float *`
と Rust の `*const f32` のような表記差は正規化し、`float m[16]` のような配列
記法はポインタと同一視する。名前集合の照合は引き続き step 2 の担当 (実際の
cdylib を見るのでソース解析より強く、feature gate された export も扱える)。

追加後にわざと壊して red を実測した: mirror を `float` に戻す / 引数の数を
減らす / ポインタを値にする / 符号だけ変える (`uint32_t` → `int32_t`) の 4 つは
いずれも fail し、配列記法への書き換えは green のまま (誤検出なし)。

## [v3.1.0] - 2026-09-17

### Changed — cross-platform bit-exact evaluation (alice-det-math)

Distances move in the last ulp everywhere a law calls a transcendental
(twist / bend / TPMS / polar / helix / smooth-exp / …) and wherever
`mul_add` was used; no law changed its meaning. Goldens re-pinned.

- Every transcendental in the evaluator and law directories (`primitives` /
  `modifiers` / `operations` / `eval` / `compiled` / `raycast` / `sdf2d`) goes
  through [`alice-det-math`](https://crates.io/crates/alice-det-math) 0.2
  (scalar and `f32x8`, the crate `alice-physics` 1.4 uses), and `a * b + c`
  is two roundings everywhere (`mul_add` removed — it fuses on FMA hardware
  and not elsewhere). `Real` for `f32` / `f32x8` (`sin_cos` / `atan2` / `exp`
  / `ln` / `round` / `mul_add`) dispatches to it; the SIMD table's own `wide`
  sin / cos are gone.
- The tree evaluator, compiled scalar, `f32x8` SIMD, BVH and Cranelift SIMD
  JIT are **bit-identical** to each other (`tests/test_det_parity.rs`, 144
  corpus nodes × 266 points, `to_bits()` equality) and across x86_64 /
  aarch64 / wasm32 (`tests/test_det_golden.rs`, one SHA-256 per corpus node
  on a libm-free grid; verified on aarch64 and x86_64 via Rosetta locally,
  CI lanes pin it). `Scale` in the tree evaluator uses `p * (1/s)` like the
  compiled evaluators (was `p / s`).
- SIMD JIT: `simd_sincos_approx` (unreduced Taylor, 4e-6 abs error, and its
  `bitselect` masks were never bitcast — twist / bend did not compile on
  Cranelift 0.113, which the tolerance test skipped silently) is replaced by
  the det_math law emitted as IR; `fma` → `fmul` + `fadd`; the length,
  smooth-blend, rotate, cone, rounded-cone and pyramid arms follow the law's
  operation order (`(x*x + y*y) + z*z`, `h = max(1 - |a-b|·rk, 0)`,
  quaternion rotation, division by `k2·k2` / `m2`). Ellipsoid has no JIT arm
  any more: the scalar law is the exact Eberly distance, the JIT arm was the
  IQ approximation (up to 30% off). The scalar tree JIT (`JitCompiledSdf`)
  is held to 1e-5 only (3.2.0).
- Shaders: `alice_atan2` helper (WGSL / GLSL / HLSL) returns the CPU law's
  exact constants on the axes (`atan2(±0, x<0) = ±π`, `atan2(y, ±0) = ±π/2`),
  so polar / polygon / helix sector ties on an axis snap like the CPU
  (`polar_axis_ties_gpu_match_cpu`, WGSL and GLSL). Hardcoded constants are
  printed with round-trip precision (`6.2831855`, was `{:.6}` → `6.283185`,
  which alone flipped a sector at π).
- `security-audit.yml` / preflight: `scripts/det_math_guard.py` fails on any
  libm method call or `mul_add` in the bit-exact directories.
- `benches/sdf_eval.rs`: `transcendental_laws` group (6 laws × scalar / SIMD /
  JIT). SIMD is faster than 3.0.0 (gyroid 121 → 20 µs / 4096 pts, twist 22 →
  12, exp-smooth 23 → 24); scalar is 1.3–2.4× slower (libm 1.5 ns vs det_math
  3.6 ns per `sin`) — the price of the guarantee.

### Fixed

- `tests/test_relaxed_tracing.rs`: the judge re-evaluated a hit with the
  un-renormalised direction (the marcher normalises), which crossed the 1e-4
  band on a grazing gyroid ray by 2e-9.

### Fixed — VRChat package: Mochi sample pushed the player off the floor every frame

- `SampleMochi_Collider.PostLateUpdate` tested the player's feet (5 cm under
  the player position) against `EvaluateSdf`, which includes the ground
  plane `y = 0`. Standing on the world floor was therefore a permanent
  penetration: the collider teleported the player up, gravity brought them
  back, and the view bobbed for as long as they stood still — in every
  version of the sample. The player now collides with the mochis only
  (`EvaluateMochiSdf`, the same smooth union without the ground); the floor
  is the world's own collider at the same height, and `EvaluateSdf` is
  unchanged for the shader / golden parity. `HostTests~/MochiParity` checks a
  floor point away from the mochis is not a penetration. Found in the VRChat
  client after the first Build & Test.

### Fixed — VRChat package: Runtime assembly could not compile inside a VRChat project

- `vrchat-package/Runtime/AliceSDF.Runtime.asmdef` defines `UDONSHARP` when
  `com.vrchat.worlds` is present but referenced no assemblies, so
  `using UdonSharp; using VRC.SDKBase; using VRC.Udon;` in
  `Runtime/Udon/AliceSDF_Collider.cs` did not resolve and the package failed
  to compile in every VRChat world project. `references` now lists
  `UdonSharp.Runtime`, `VRC.Udon`, `VRC.SDKBase`. The host-side parity
  harness could not see this because it compiles without `UDONSHARP`.
  Verified in Unity 2022.3.22f1 + VRChat SDK 3.10.1 (`AliceSDF.Runtime.dll`
  builds, Mochi sample renders in ClientSim, `PostLateUpdate` pushes the
  uniforms every frame).

### Added — VRChat package: host-side parity of the Mochi collider

- `examples/vrchat_mochi_golden.rs` prints the Mochi scene from
  `alice_sdf::eval`; `vrchat-package/HostTests~/MochiParity` compiles the
  UdonSharp collider against a UnityEngine stub and checks its
  `EvaluateSdf` against that golden (1521 points, 1e-5) plus a
  grab / split / merge scenario. `scripts/vrchat-host-parity.sh`, CI job
  `vrchat-host` (setup-dotnet), preflight step.

### Changed — VRChat package: Mochi sample

- Same features, tighter code: ground / mochi shading blends by the
  smooth-union factor (no seam at the neck), LOD-scaled normal epsilon,
  value-noise ground, soft contact shadow, light / fog as material
  properties; the collider owns `blendK` / `groundK` and pushes them to
  the material, hand state is indexed by hand, settle is frame-rate
  independent. Host-verified (glslang HLSL, .NET compile, `EvaluateSdf`
  vs `alice_sdf::eval` parity 6e-8 on 1521 points); not compiled in
  Unity here (see `vrchat-package/CHANGELOG.md`).

## [v3.0.0] - 2026-09-16

Every node kind is transpiled, `ShaderLang` is sealed (the reason for the
major bump), IFS / skinning made sound on the CPU.

### Changed — breaking: `ShaderLang` is sealed

- `compiled::transpiler_common::ShaderLang` is now sealed, like `Real`
  since 2.0: only `WgslLang`, `GlslLang` and `HlslLang` implement it. It
  was left unsealed in 2.0 by oversight; it gains a required method every
  time a node kind needs new syntax (four in this release), and an
  implementation has to supply every helper the emitted laws reference,
  so external implementations were never workable. cargo-semver-checks
  flags both the new required methods and the sealing as major, hence
  3.0.0 rather than 2.2.0. No dependent on crates.io or in the ALICE
  repositories implements the trait; consumers of `to_wgsl` /
  `to_glsl` / `to_hlsl` / `GpuEvaluator` are unaffected.

### Added — every node kind is transpiled (IFS, skinning, lattice, heightmap)

- The four kinds the shaders used to pass through unchanged are now emitted
  in WGSL / GLSL / HLSL: `IFS` (transforms and iterations unrolled as
  literals, `ifs_fold_with_scale` law, child ÷ accumulated scale),
  `SdfSkinning` (each bone's two column-major transforms, weighted mean),
  `LatticeDeform` (control points as a module-scope array, the FFD as a
  module-scope function called three times for the central-difference
  correction), `HeightmapDisplacement` (the map as a module-scope array,
  dominant-axis projection, bilinear sample). `shader_unsupported_nodes`
  now returns an empty list; the corpus oracles cover all 144 nodes.
- `ShaderLang` gained `cast_int` / `decl_int` / `global_float_array` /
  `global_vec3_fn`; `GenericTranspiler::globals` collects module-scope
  declarations that each language emits before `sdf_eval`.

### Fixed — IFS / skinning on the CPU (found by non-identity corpus entries)

- The corpus IFS and skinning entries used identity matrices, so nothing
  had checked the laws with real transforms. With a scale / rotate IFS and
  a two-bone skin: the scalar / SIMD / BVH VM dropped the IFS scale
  correction the tree applies (`/ max(scale, 1e-6)`, now applied at
  `PopTransform`); the interval evaluator treated both as identity maps
  (skinning is one affine map `A p + b` — pushed through exactly; IFS
  uses the hull of the box and its images, divided by the scale range);
  `eval_lipschitz` claimed `2 · L(child)` for IFS (unsound by 280× — the
  nearest-image choice jumps, so it is `INFINITY` like domain repetition,
  pinned set 14 → 16) and `L(child)` for skinning (now `L(child) · ‖A‖`).

## [v2.1.0] - 2026-09-16

Corpus-wide GPU execution oracle (WGSL + GLSL) and the 15 shader laws it
caught, rounded cylinder fixed on the CPU, step budget scaled with the
Lipschitz bound (the gyroid "8.3 % miss"), a slimmer scalar-VM frame, one
VRChat shader source.

### Changed — VRChat package: one shader source

- `vrchat-package/Runtime/Shaders/` is the only copy; the legacy
  `Assets/AliceSDF/Shaders/` fork (which alone had the PBR surface and the
  material-id ops) is merged into it and deleted, together with the June
  `.unitypackage` snapshot. Merged by hand, not yet compiled in Unity
  (see `vrchat-package/CHANGELOG.md`).

### Fixed — 15 shader laws that differed from the CPU (found by the new corpus GPU oracle)

- `tests/test_gpu_law_parity.rs` now runs **every corpus node** through the
  WGSL path *and* through the GLSL path (`GpuEvaluator::from_glsl_compute`,
  wgpu's `glsl` feature / naga glsl-in), on 1024 random points each. The
  hand-picked WGSL tests had covered the laws touched by specific fixes;
  the blanket run found 16 of 142 nodes drifting on WGSL (up to 3.4) and
  18 on GLSL. Fixed to the CPU law in all three transpilers: heart (the
  shaders had a different implicit-cubic heart), pie, vesica (axis and
  sign), box frame (typos in the `max` operands), lidinoid / IWP / FRD
  (different surfaces), columns union / intersection / subtraction (one
  helper per language, `hg_sdf` law; the GLSL helper also used `half`,
  a reserved word), bend (rotation sign), extrude (2-D child in XY, slab
  on Z), displacement (frequency 5, not 10), octant mirror (abs *and*
  sort), icosahedral symmetry (was a pass-through; now the fold).
- **Rounded cylinder was wrong on the CPU**: `sdf_rounded_cylinder` and
  the SIMD table carried IQ's `− 2·ra` literally, so `radius = 0.4`
  rendered as 0.8 on the CPU while the shaders (and the docs) meant 0.4.
  CPU and BVH AABB now use `ρ − radius + round_radius`.
- `compiled::shader_unsupported_nodes(&node)` / `SHADER_UNSUPPORTED`: the
  four node kinds the transpilers pass through unchanged (LatticeDeform,
  HeightmapDisplacement, SdfSkinning, IFS — per-node data with no shader
  binding); the emitted shader carries a comment, the oracles skip them.
- Exact ties (a sector boundary at `atan2 = π`, a columns cell boundary)
  are platform-dependent on the GPU: the corpus oracles use random points,
  `repeat_laws_gpu_match_cpu_at_ties` keeps pinning the WGSL tie behaviour.

### Changed — scalar VM transform frame slimmed

- `eval_compiled` (scalar) pushed opcode + 4 params + aux window on every
  transform; the frame is now the point plus the pushing instruction's
  index, read back at `PopTransform`. Against the tree walker on CSG
  scenes (release, single point): 5 primitives 1.02×, 10 → 1.19×
  (was 1.35×), 20 → 1.17×, 40 → 0.91× (was 1.05×). The 9/16 self-review's
  "still 30 % slower" is this push / pop pair per transform; the scalar VM
  is the front of the SIMD batch path (`eval_compiled_batch_simd`, ~4×
  the tree), which is where compiled evaluation pays.

### Changed — step budget scales with the Lipschitz bound

- `RaymarchConfig::with_bound` multiplies `max_steps` by the bound (steps
  are `d / L`, so the same count covers `1 / L` of the distance) and the
  default budget is 256 (was 128); `high_quality` 512; `relaxed` uses the
  same scaled budget. The 9/16 self-review's "gyroid: 8.3 % of rays lost,
  unchanged in 2.0.0" was budget exhaustion, not a law problem: on 3000
  random rays through `gyroid(1.0, 0.1)` the 1.x default (128 steps at
  L = √3) lost 0.7 %, 444 steps lose 0, and the only case left
  (`gyroid(2.0, 0.1)`: 2 / 2540) is a ray grazing the shell and creeping by
  ≈ ε per step, which 4096 steps resolve. Pinned by
  `tpms_default_budget_random_rays`. A ray that stops inside the ε band
  while grazing (`f = 7e-6`) is a hit by definition even when the first
  sign change is further along.

## [v2.0.0] - 2026-09-16

Taper is a distance bound (with a phantom-free singular plane), the four
breaking changes deferred through 1.x (sealed `Real`, private `CompiledSdf`
fields, `dep:` features, no `lazy_static` feature), dual contouring without
fins, one noise law for texture fitting with GPU parity.

### Changed — **breaking**

- `SdfNode::Taper` gained `reach: [f32; 2]` (the child's `[r_xz, r_y]`
  from its AABB, computed by `SdfNode::taper`); hand-written `Taper { .. }`
  literals must add it (`[f32::INFINITY; 2]` = no cone bound). Serialized
  trees from 1.x load with that default.
- `compiled::real::Real` is sealed (`f32` / `f32x8` only, as documented
  since 1.12.0).
- `CompiledSdf` fields are private: `instructions()`, `aux_data()`,
  `node_count()`, `lipschitz()`; `#[non_exhaustive]` removed.
- Optional dependencies are enabled with `dep:` — `--features wgpu` /
  `clap` / `pyo3` / `numpy` / `cranelift-*` / `pollster` / `bytemuck` /
  `futures-channel` no longer exist (use `gpu` / `cli` / `python` / `jit`);
  `image` stays a named feature (heightmap import). The `lazy_static`
  compatibility feature is gone.
- `optimize`: a taper with factor 0 is dropped as the identity (it used to
  drop factor **1**, which is not the identity).

### Changed — taper is a distance bound (law change, same shape)

- `Taper` returned the child's distance at the tapered point, which is
  not a parent-space distance: default tracing lost 4.9 % of the rays on
  the shrinking side. It now returns `real::taper_bound`: the child
  distance divided by the Jacobian norm over a ball (the map is a
  perspective projection with centre `(0, 1/f, 0)`; the norm grows
  towards that plane, so the ball is capped at half the distance to it),
  combined with the signed distance to the cone ∩ slab that contains the
  shape (from the child's reach). The second term is what keeps the plane
  `y = 1/f` from becoming a phantom surface — the Jacobian term alone goes
  to 0 there and *every* ray crossing the plane stopped on it (508 / 508 in
  the new `taper_singular_plane_is_not_a_surface`). Same law on the tree
  evaluator, compiled scalar / SIMD, interval arithmetic and the three
  shader helpers (`alice_taper_bound`); GPU parity and naga validation
  cover it. `tests/test_relaxed_tracing.rs`: taper moved from the pinned
  (6 %) to the exact set with four scenes, including ones whose singular
  plane lies inside the ray box. `eval_lipschitz` stays `INFINITY` for
  taper (no finite global constant). The BVH AABB of a taper is the cone's
  box (`r_xz (1 + |f| r_y)`), which the old `expand(extent · |f|)`
  undershot for shapes larger than 1.

### Changed — texture-fit uses the crate's PCG noise; GPU parity of the emitted shader

- The texture module had its own value noise (`fract(sin(dot) · 43758.5)`)
  duplicated in the emitted WGSL / HLSL / GLSL under the same
  `hash_noise_3d` name as the SDF transpilers' helper — a second law that
  no GPU reproduces exactly and that clashed when both shaders were pasted
  together. It now uses `modifiers::hash_noise_3d` (PCG lattice hash) on
  the CPU (scalar and SIMD) and embeds the transpilers' own helper text
  (`modifiers::HASH_NOISE_{WGSL,GLSL,HLSL}`, now public). **Fits made
  before this version reconstruct differently and must be regenerated.**
- Oracle `tests/test_texture_shader_gpu_parity.rs` (CI `gpu-parity` job):
  the emitted WGSL rendered through `GpuEvaluator` matches `reconstruct`
  to 3e-7 over a 4-octave result with rotated and axis-aligned octaves.

### Fixed — dual contouring fins at grid-tangent surfaces

- Where the surface is tangent to a grid plane (torus inner equator, sphere
  or cylinder radius on a plane) the cells on both sides see a sign change
  and both get a dual vertex; the quads between the two rows were thin fins
  folded whichever diagonal was chosen, and pointed inward.
  `triangulate_quads` now collapses a quad that folds on both diagonals
  along its shorter pair of opposite edges (a local edge collapse inside the
  cell). `tests/test_dual_contouring_invariants.rs` no longer skips small
  triangles and checks torus / sphere / cylinder at five resolutions.

## [v1.13.0] - 2026-09-16

Oracle tests for the paths that had none (dual contouring, non-Lipschitz tracing, SVO ray query, NPR colour laws, neural SDF, texture fitting, the Python binding) and the fixes they found, plus a local `scripts/preflight.sh` that reproduces every CI gate before a push.

### Fixed — texture-fit (found by the new oracle; the feature had no CI test step)

- The scalar noise (`hash_noise_3d_cpu`, `eval_octave`) had drifted from
  the SIMD lanes: the 1.12.0 clippy pass rewrote it with `mul_add`, and
  `fract(sin(dot) · 43758.5)` turns a 1-ulp difference in `dot` into a
  different corner value (`test_simd_matches_scalar` had been failing;
  no CI step ran the `texture-fit` tests). Scalar and SIMD now share one
  operation order, `#[allow(clippy::suboptimal_flops)]` with the reason.
- The fitter could not recover a texture that *is* one octave of its own
  law (NMSE 0.63 from a single Nelder-Mead start: the DCT band index is a
  coarse frequency estimate and the cost is periodic in phase). Each
  octave now scans 4 frequency scales × 4 phase quadrants with a short
  budget and refines the best start with the full budget; the same
  texture fits to NMSE 0.08 / 29 dB in one octave.
- Padded SIMD lanes of the subsampled cost (sample counts that are not a
  multiple of 8) contributed `amp² · noise(phase)²` each; masked out.
- DC bias accumulated in f32 (third decimal off on large images); f64.
- `TextureFitConfig::tileable` is documented as having no effect (the
  hash lattice does not wrap); `FrequencyBand::frequency` is documented
  as the DCT-II index, not cycles per image.
- Public: `texture::{reconstruct, eval_octave, nelder_mead, OptimizeResult}`.
- Oracle `tests/test_texture_fit_oracle.rs`: Nelder-Mead on a quadratic
  bowl / Rosenbrock / monotonicity, `eval_octave` vs an independent
  evaluation, noise range and continuity, flat image → bias only,
  synthesized octave recovered with reported PSNR ≡ PSNR of `reconstruct`
  and NMSE ≡ MSE / Var, more octaves never worse, determinism, padded vs
  aligned grid, and naga validation of the emitted WGSL / GLSL. CI runs
  the `texture-fit` lib tests and this oracle; clippy covers the module.
  Pending: a GPU parity run of the emitted shader against `reconstruct`.

### Added — Python binding smoke oracle in CI

- `python/tests/smoke.py` + ci.yml `python-smoke` job (`maturin develop
  --features python`, no pytest): every assertion has a closed-form
  answer — unit sphere / box distances, `eval_batch` ≡ |p| − 1,
  compiled ≡ tree, mesh vertices on the sphere with outward winding and
  volume within 5 % of 4/3 π, JSON / `.asdf` round trips. The binding had
  no CI coverage before (release-wheels only builds it).

### Changed — `lazy_static` compatibility feature, local CI preflight

- The FFI registries use `std::sync::LazyLock`; the `lazy_static` optional
  dependency is gone. Because an optional dependency is an implicit public
  feature, the name stays as an empty `lazy_static` feature that `ffi`
  still enables (cargo-semver-checks `feature_missing` /
  `feature_no_longer_enables_feature` are major breaks). Removed in 2.0.
- `scripts/preflight.sh`: every hard gate of ci.yml / security-audit.yml
  / fuzz.yml as the commands CI runs (actionlint, fmt, the three strict
  clippy sets plus an x86_64 cross-lint, MSRV 1.85 checks, feature builds,
  wasm32, rustdoc, semver-checks against crates.io, cargo-deny, machete,
  stub guard, fuzz build; `--quick` skips only the test suites). The
  pre-push hook runs it and blocks the push on failure; the semver break
  above reached CI because this file did not exist yet.

### Fixed — dual contouring (found by the new invariant oracle)

- **Every dual-contouring triangle was wound inward** (sphere res 32:
  0 outward / 3714 inward, signed volume −4.23): the orientation branch per
  edge axis was inverted, the mirror image of the marching-cubes finding.
  Non-planar quads are now split along the diagonal whose two triangles both
  face the quad's mean vertex normal (a fixed diagonal folded triangles on
  the inner ring of a torus), and "inside" is `d < 0` everywhere so a face
  lying exactly on a grid plane no longer produces in-plane quads with an
  arbitrary orientation (the CSG-subtract box lost triangles that way).
  Oracle: `tests/test_dual_contouring_invariants.rs` — outward winding,
  closed, vertices on the surface, signed volume within 5 % of the analytic
  sphere / torus, and the sharp-feature property (box vertices on its faces,
  corners within a quarter cell, volume error below marching cubes').
  Known residue: ~0.5 %-of-a-cell slivers where a surface is tangent to a
  grid plane (documented in the test, QEF clamping is backlog).

### Fixed — sparse voxel octree ray query (found by the new oracle)

- `SparseVoxelOctree::ray_query` sphere-traced with the raw node distance
  (sampled at the node centre, so up to a half diagonal too large inside
  the node) and declared a hit only at `|dist| < 0.001` on a
  piecewise-constant field — 59 of 256 rays through a CSG scene overshot
  and were lost. It now steps by `dist − half_diag(leaf)` (a safe bound for
  a 1-Lipschitz field), treats "within a half diagonal" as the surface
  lying in this leaf and locates the crossing by bisecting the sign of the
  query: 0 misses, every hit within two finest leaves of the analytic
  crossing. Oracle: `tests/test_svo_query_oracle.rs` (query error bounded
  by the leaf size derived from the subdivision rule, error decreasing with
  depth, ray query vs scan, linearisation preserving every node).
- `ffi` registries use `std::sync::LazyLock`; the `lazy_static` dependency
  is gone (the `ffi` feature keeps its name).
- CI: the strict clippy job lints every feature that builds on Linux (the
  crate-wide policy only covered the default + shader set before); the
  feature-gated SVO oracle runs in the test matrix.

### Changed — neural SDF default learning rate (found by the new oracle)

- `NeuralSdfConfig::default().learning_rate` is 1e-2 (was 1e-3). Measured
  against the analytic unit sphere on held-out points, the old default left
  the network at RMSE 0.26 after its 100 epochs (a quarter of the radius,
  11 % of points far from the surface with the wrong sign); 1e-2 reaches
  0.08 in the same time and 0.03 at 300 epochs. Oracle:
  `tests/test_neural_oracle.rs` (RMSE vs analytic, sign agreement, more
  epochs not worse, seed determinism, lossless save / load, `eval_batch` ≡
  `eval`).
- NPR colour laws: `tests/test_npr_analytic.rs` — exact toon band levels,
  ramp / rim / vignette / outline endpoints and monotonicity, posterize
  idempotence, palette endpoints, compiled pipeline ≡ closed-form
  composition (all laws were already correct).

### Added — tracing oracle for the non-Lipschitz laws

- `tests/test_relaxed_tracing.rs::non_lipschitz_laws_default_tracing`:
  domain repetition (`RepeatInfinite` / `RepeatFinite` / `PolarRepeat`) of a
  child symmetric inside its cell traces with 0 mismatches against the scan
  oracle (the common case is a distance field even though `eval_lipschitz`
  cannot prove it); an off-centre repeated child and a tapered box are
  pinned at documented miss-rate ceilings (taper over-estimates on its
  shrinking side, 4.9 % of rays — making the taper law a bound by dividing
  by the local Jacobian norm is backlog).

## [v1.12.0] - 2026-09-15

Bridge features back on crates.io (P15), crate-wide clippy pedantic + nursery policy, every CI test step a hard gate (blocking fuzz seed replay, semver-checks), colour-program stack validation, and the evaluator / marcher / law work that followed the 2026-09-15 maintainer self-review.

### Fixed — panics reachable from untrusted input

- `GpuColorProgram::deserialize` accepted an unbalanced stack program
  (every opcode decoded, operands missing), which then panicked in
  `CompiledColorPipeline::eval`. `ColorOp::stack_effect` is the single
  `(pops, pushes)` table, `CompiledColorPipeline::validate` simulates the
  stack, and `deserialize` returns `DeserializeError::Stack` for an
  unbalanced program; `eval` documents that it panics on one (programs from
  `compile` / `deserialize` never are). The remaining `unwrap` / `expect`
  sites in production paths were audited: infallible `write!` to `String`,
  slices with a checked length, documented-panic APIs with `try_` twins.
- `DeserializeError` and the new `StackError` are `#[non_exhaustive]`
  (error enums grow as validation improves). Adding `Stack` to the exhaustive
  `DeserializeError` is the one-time break this release accepts; the two
  corresponding cargo-semver-checks lints are downgraded to warnings in
  `Cargo.toml` (removed after the 1.12.0 publish) so the CI gate stays hard
  for everything else.
- Texture optimiser / spectrum sorts use `total_cmp` (a NaN cost no longer
  panics the sort).
- `Real` is documented as implemented for `f32` / `f32x8` only (required
  methods are added as laws need them; a private `Sealed` supertrait comes
  with 2.0).

### Changed — clippy policy: pedantic + nursery for the whole crate

- `Cargo.toml [lints.clippy]` now sets `pedantic` and `nursery` to warn
  with every exception listed and justified there (the former `lib.rs`
  allow list moved into it, so tests / benches / examples share the bar),
  and CI's clippy jobs run with `-D warnings`. Landing the policy fixed
  ~480 lib findings: `use_self`, `const fn`, `midpoint`, `mul_add` at 100
  sites (演算の掟 §2-4), a never-read Vec in the IGES writer, contains +
  insert, a decimal bitmask, `hypot`, an integer loop for the stairs step
  index, complete `Debug` impls; two `suspicious_operation_groupings` sites
  are documented false positives.

### Changed — CI gates (review R2-7 follow-up)

- `Test (AAA meta)` and `cargo-semver-checks` are hard gates (both were
  `continue-on-error`). The AAA step had been hiding `npr::scene_composer`
  tests that built GLSL / HLSL sources without those transpiler features;
  each test is now gated on the feature it needs.
- Fuzz: the committed regression seeds are replayed in a dedicated blocking
  step (a known crash regressing fails the job). Until now the seed branch
  never ran in CI — the path was spelled `fuzz/seeds/…` from inside
  `fuzz/`, so the directory test was always false. The time-boxed
  exploration run and the coverage job stay informational by design
  (documented in the workflows).

### Added — bridge features restored (roadmap P15)

- `physics` (alice-physics 1.1), `codec` (alice-codec 0.1.2), `asp`
  (libasp 1.0) and `sdf-cache` (alice-cache 0.2) resolve to the sibling
  crates on crates.io again — they were removed for the 1.7.7 publish while
  those crates were path-only. API drift since then was two `Result`s in
  the codec quantiser (buffers are sized to each other, so the error is
  impossible and is `expect`ed with that invariant) and a missing doc
  comment; the redundant `unsafe impl Send / Sync for CompiledSdfField` is
  gone (the type derives both). `font` stays an inert gate until alice-font
  publishes. New: ASP I-packet round-trip test.
- CI: a `bridges` job builds and tests each bridge feature on its own with
  the real crates.io dependencies, and the main test job runs all four
  together as a hard gate (that step was `continue-on-error` against
  features that did not exist). The `alice-stubs` action and every stub
  workaround in the workflows are removed — there are no path
  dependencies left to satisfy.

## [v1.11.0] - 2026-09-15

Maintainer self-review landing (two rounds, independent Linux x86_64 environment, 2026-09-15): every finding fixed with an oracle test on its path; the Lipschitz bound is applied by every marcher; seven primitive laws are now exact. Shape changes (Egg apex, Horseshoe legs, BlobbyCross arms) and the marching-cubes index order flip are listed under Fixed.

### Added

- `fuzz/fuzz_targets/fuzz_eval_parity.rs`: builds arbitrary primitive / CSG /
  modifier trees and asserts tree ≡ compiled scalar ≡ compiled SIMD at random
  points plus cell / sector / base-plane ties; `fuzz/seeds/<target>/` keeps
  every crash it found as a committed regression input that CI replays first.
- FFI: every exported `extern "C"` function (175) now runs through
  `ffi_guard`, which catches a Rust panic inside the call and returns the
  function's sentinel (null handle, `f32::MAX`, `0`, `false`,
  `SdfResult_Unknown`) instead of unwinding into the host — on Rust 1.81+ that
  unwind aborts Unity / Unreal / the Python interpreter. The message is kept
  per thread and read with the new `alice_sdf_last_error()` /
  `alice_sdf_clear_last_error()` (`include/alice_sdf.h` updated; no new
  `SdfResult` variant, the enum is exhaustive and 1.x stays semver-minor).
- `mesh::MeshInputError` and non-panicking `try_stripify`,
  `try_encode_index_buffer`, `try_encode_filter_oct_i16`,
  `try_decode_filter_oct_i16_in_place`, `try_encode_filter_quat_i16`; the
  existing functions keep their signature and forward to the `try_*` form
  (their `# Panics` contract is unchanged).

### Fixed — evaluation-path parity (found by the new `fuzz_eval_parity` target, 9 findings in its first hour)

- `Scale` / `ScaleNonUniform` in the compiled scalar, SIMD, BVH and JIT-SIMD
  paths multiplied every *leaf* distance by the factor; the tree, JIT-scalar
  and shader paths scale the blended result. The two agree only when every
  operator above the leaves is linear — `Scale(ExpSmoothUnion)` was 21% off,
  `Scale(SmoothUnion / Chamfer / Stairs / Round / Onion)` likewise. The scale
  is now applied when the `Scale` frame pops on every path.
- `Real::signum` is `x < 0 ? -1 : 1` on every path (`f32` used `f32::signum`,
  whose `-0.0 → -1` flipped the pyramid distance sign at its base centre
  against SIMD / JIT); the GLSL / WGSL / HLSL pyramid and hex-prism helpers
  emit the same conditional instead of `sign()` (0 at 0).
- Exponential smooth union / intersection / subtraction use the stable form
  `min(a, b) ∓ k·ln(1 + e^{-|a-b|/k})` on the CPU paths and in the shader
  text: the textbook `-k·ln(e^{-a/k} + e^{-b/k})` underflowed to `ln(0)` for
  `d ≫ k` (`+inf` on libm, NaN on the SIMD polynomial, `-ln(1e-10)·k` in the
  shaders' clamp).
- SIMD `atan2` is per-lane libm: the `wide` polynomial is a few ulp off and
  an odd polar-repeat count puts `atan2(0, -x) = π` exactly on a sector tie.
- Every repeat / polar / helix law is one function: the tree evaluator's
  `modifier_repeat_infinite` / `modifier_repeat_finite` / `modifier_polar_repeat`
  / `modifier_taper` and its `Rotate` arm now call the generic
  `compiled::real` laws (`p * (1 / s)` operand form, two-cross-product
  rotation) instead of keeping scalar copies that rounded differently by an
  ulp and crossed a cell / sector boundary (four nested polar repeats
  amplified it to a whole sector).
- `Taper` denominator `1 - f·y` is kept away from its singular plane
  (`|den| ≥ 1e-6`, sign preserved) on every path (the tree gave NaN, SIMD a
  finite value); the transpilers emitted `1 + f·y` — a *mirrored* taper — and
  multiplied the child distance by `den`, neither of which any CPU path does.
- Shader `RepeatFinite` clamped the cell index to `±count` instead of the CPU
  `±count/2` (twice the extent).
- `tests/test_gpu_law_parity.rs` (feature `gpu`, Metal-verified): taper,
  repeat, polar, pyramid / hex sign, scale-after-blend and exp-smooth laws
  agree with `eval` to 5e-7 relative on the GPU.

### Fixed — self-review 2026-09-15 (round 1: sphere tracing / Lipschitz / CI oracle)

- Over-relaxed sphere tracing (`RaymarchConfig::fast()` ω = 1.2,
  `RaymarchConfig::relaxed()` ω = 1.6, any `omega > 1`) never retreated: on an
  overshoot it advanced from the overshot position, left the ray behind the
  surface with `d < 0` and crawled `min_step` until `max_steps` — a unit
  sphere lost 76 % of its rays at ω = 1.6, a torus 86 %. The tree, compiled
  and JIT marchers (and `raymarch_detailed`, which ignored `omega`) now share
  one `RelaxedStepper` implementing Keinert et al. 2014: when the unbounding
  spheres of two consecutive samples do not overlap, or the sign of `d`
  flips, the ray retreats to the last safe point `t_prev + |d_prev| / L` and
  continues unrelaxed; the overshoot check runs before the `|d| < ε` hit test
  so a relaxed step that lands just past a thin feature is not reported as a
  hit. `raymarch_relaxed` / `raymarch_detailed` are now re-exported from
  `raycast` (they were unreachable dead code). Oracle:
  `tests/test_relaxed_tracing.rs` (24 × 24 rays vs a 0.5 mm scan + bisection,
  6 shapes × 4 configs × 3 paths, 0 hit/miss mismatches; relaxed tracing
  takes fewer steps than plain tracing at grazing incidence).
- `interval::eval_lipschitz` was unsound: the nine triply periodic minimal
  surfaces (Gyroid, Schwarz P, diamond, Neovius, Lidinoid, IWP, FRD,
  Fischer–Koch S, PMY) sat in the "exact SDF, L = 1" arm although they are
  implicit trigonometric functions with |∇F| up to 7 (Neovius) — so
  `RaymarchConfig::relaxed` stepped past their surface and Neovius / IWP could
  not be rendered; the noise / displacement bounds ignored the gradient of the
  offset field (`sin(5x)…` is ×5, sine displacement dropped its frequency,
  Perlin |∇| ≤ 3.5, value-noise fbm ≤ 3√3 per octave); chamfer / stairs /
  engrave (`(a + b)/√2`) and pipe (`√(a² + b²)`) are √2-Lipschitz, not 1; and
  the twist / bend factor assumed a radius of 10 with the wrong norm
  (`√(1 + v²)` instead of the shear singular value `v/2 + √(1 + v²/4)`) — it is
  now taken from the child's AABB (the plane / unbounded-child fallback keeps
  10). The bound is now defined on the exterior `{f ≥ 0}` (what sphere tracing
  needs) and every claim is analytic or a pinned numerical supremum; laws that
  are not Lipschitz there — domain repetition (`RepeatInfinite` / `RepeatFinite`
  / `PolarRepeat`) with an arbitrary child, `Taper` (singular plane),
  `ColumnsUnion` family and `LatticeDeform` (jumps), `HeightmapDisplacement`
  (dominant-axis switch), `SweepBezier` (nearest-parameter jumps), and the
  `Ellipsoid` / `Egg` / `Horseshoe` / `BlobbyCross` / `Stairs` / `Helix`
  primitives (their laws jump or grow unboundedly, see the follow-up entries)
  — return `f32::INFINITY` instead of a guess, and `RaymarchConfig::relaxed`
  falls back to plain tracing for them. Oracles:
  `lipschitz_claim_bounds_every_difference_quotient` (every corpus node,
  13 directions × 2 step sizes × 2600 points, difference quotient ≤ claim) and
  `lipschitz_claims_are_finite_where_the_law_is_lipschitz` in
  `tests/test_evaluator_opcode_parity.rs`; `tests/test_relaxed_tracing.rs::
  tpms_trace_correctly_with_lipschitz_bound` (six TPMS, 0 mismatches with the
  bound, Neovius / IWP demonstrably lose rays without it).
- `interval::eval_interval` returned `EVERYTHING` for the nine TPMS
  surfaces, so interval-based pruning silently did nothing on any scene
  containing one (review SDF-R2-5); they now use the centre sample ± L·ρ
  with the Lipschitz constants above (finite and sound, pinned by
  `tpms_intervals_are_finite_and_sound`).
- `RaymarchConfig::min_step` is now applied in field units (divided by
  `lipschitz` like the step itself). A floor in ray units moved a sample by up
  to `L·min_step` in field value and, for `L·min_step > ε`, carried it across
  the `|d| < ε` hit band into the interior (Neovius at L = 7 lost 16 % of its
  rays that way even with the correct bound). With `min_step ≤ epsilon` plain
  tracing can no longer overshoot at all.

### Added — Lipschitz bound applied by every marcher

- `CompiledSdf` is now `#[non_exhaustive]` (construct it with `compile` /
  `try_compile`; its fields stay readable). The new `lipschitz` field would
  otherwise have broken an exhaustive struct literal — no known consumer
  builds one, since `instructions` comes from the compiler — and the
  attribute keeps later fields semver-minor. Related: `Real` staying
  unsealed until 2.0 is tracked in the roadmap.

- `CompiledSdf::lipschitz` / `JitCompiledSdf::lipschitz()` record
  `eval_lipschitz(node)` at compile time, and `RaymarchConfig::with_bound`
  raises a configuration's `lipschitz` to a finite bound. The config-less
  entry points (`raymarch`, `raymarch_batch*`, `render_depth`,
  `render_normals`, `raymarch_compiled`, `raymarch_simd_8`, `raymarch_jit*`,
  the `*_with_config` compiled / JIT variants) now step by `d / L`, so a
  TPMS surface (L = √3 … 7) traces correctly without the caller knowing it
  is not a distance field: Neovius / IWP / Gyroid report 0 false hits
  against the scan oracle on every path (`default_entry_points_apply_the_
  lipschitz_bound`), where the plain `t += d` lost most rays. Trees with no
  finite bound keep stepping by `d`. `raymarch` on a tree computes the bound
  per call (a tree walk; twist / bend children cost an AABB pass) — the batch
  / render functions compute it once and the compiled marchers not at all.

### Fixed — laws that were not distance fields (found by the Lipschitz property test)

- `Egg` was a three-branch approximation that reported **positive**
  distances for interior points on the axis (`egg(1, 0.5)` at (0, 0.1, 0) =
  +0.9) and jumped by `ra − rb` across the origin. It is now Inigo Quilez's
  exact `sdEgg` (disc of radius `ra` below y = 0, arcs of radius
  `2(ra − rb)`, apex cap `rb` at `y = √3(ra − rb) + ra`) on the CPU and in
  the WGSL / GLSL / HLSL helpers (GPU ↔ CPU 4.2e-7); `eval_lipschitz` is 1
  again and the interval bounding sphere covers the apex. **Shape change**:
  the apex moved from `y = ra` to `y = √3(ra − rb) + ra`.

- `Horseshoe` mixed an `abs(qx)` leg mirror with the width / thickness
  terms and was not a distance field (difference quotients up to √2). It
  is now IQ's exact `sdHorseshoe` (band of half-width `width` around an
  arc of `radius` opened by `angle`, legs of `half_length`) extruded by
  `thickness`, mirrored in the three shader helpers (GPU ↔ CPU 3.0e-7);
  `eval_lipschitz` is 1 again. **Shape change**: legs now end flat at
  `half_length` and the band is symmetric about its centre line.

- `BlobbyCross` was a home-grown "sqrt blend" that jumped by up to 23× the
  sample spacing between its two regions. It is now IQ's exact
  `sdBlobbyCross` (nearest parameter on the parabola arms from the
  depressed cubic, `he = 0.5`) on `|xz| / size`, extruded along Y; CPU and
  the three shader helpers are mirrored (GPU ↔ CPU 8e-5, `pow` / `acos`
  domain), the interval arm is the exact-SDF form and `eval_lipschitz` is
  1. **Shape change**: arms are parabola segments reaching `±size`.

- `SweepBezier` found the nearest curve parameter with 5 samples + Newton on
  the CPU / SIMD paths and with 4 Newton steps from `t = 0.5` in the
  shaders — three different laws, all jumping between local minima
  (difference quotients 800× the sample spacing). The distance is now IQ's
  closed-form `sdBezier` (Cardano / trigonometric cubic roots, degenerate
  curve → segment) in `modifiers::sweep::bezier_distance_2d`, used per lane
  by the SIMD path and emitted as one `bezier_distance_2d` helper per shader
  language (GPU ↔ CPU 4.3e-5); `eval_lipschitz` is the child's bound.

- `Stairs` compared only the step boxes {si − 1, si, si + 1, sj} and so
  missed the nearest step for points above or beside the staircase, jumping
  by up to 84× the sample spacing where the candidate set changed. It now
  takes the exact minimum over all `n_steps` boxes (CPU and the three
  shader helpers, GPU ↔ CPU 2.4e-7); `eval_lipschitz` is 1.

- `Helix` measured the distance to the helix point at the query's own
  azimuth (an over-estimate, and undefined on the axis, where the field
  jumped by 15× the sample spacing). It now finds the true nearest curve
  point by Newton from the same-azimuth candidates of the three nearest
  wraps (brute-force agreement 2e-3 over three pitch / radius ratios,
  continuous on the axis, azimuth pinned to 0 there because GPU `atan2(0, 0)`
  is NaN); the three shader helpers mirror it (GPU ↔ CPU 1.7e-6) and
  `eval_lipschitz` is 1.

- `Ellipsoid` was Inigo Quilez's `k0·(k0 − 1)/k1` approximation: not a
  distance bound (its gradient grows like `(max r / min r)⁴` far from the
  surface, so sphere tracing could skip an anisotropic ellipsoid) and
  discontinuous at the centre. It is now the exact signed distance
  (Eberly's robust nearest-point algorithm: axes sorted, point folded into
  the first orthant, bisection for the Lagrange parameter with the
  lower-dimensional reductions for axis-plane queries), on the CPU, per
  lane in the SIMD path, and as one `sdf_ellipsoid` helper per shader
  language (GPU ↔ CPU 3.3e-7 including on-axis queries and a 10:1 flat
  ellipsoid); brute-force agreement 4e-3 (sampling-limited) and
  `eval_lipschitz` is 1. Cost: up to 64 bisection steps per evaluation on
  this primitive only.

### Changed — compiled evaluator speed (review SDF-R2-4)

- `eval_compiled` zero-filled its three evaluator stacks (≈ 3.4 KB for f32,
  ≈ 6 KB for the SIMD lanes) on every call, a ≈ 21 ns fixed cost that made
  the "recommended" scalar VM slower than the tree walker for anything
  under ~30 nodes (sphere 30 ns vs 8.6 ns, 20-node CSG 82 ns vs 63 ns). The
  stacks are now uninitialised slots written before they are read (the
  stack discipline of the bytecode; debug builds assert every read):
  sphere 4.0 ns, 20-node CSG 58 ns. The SIMD batch path shares the gain.
- `sdf_to_mesh` / `marching_cubes` evaluate the grid through the compiled
  SIMD batch evaluator (tree ≡ compiled by the parity corpus), falling back
  to the tree walker only for trees the compiler rejects: the 20-node scene
  at res 128 goes from 60 ms to 38 ms (bench `marching_cubes/complex`).

### Fixed — self-review 2026-09-15 (transpiler validation, found by the new naga oracle)

- The five GDF polyhedra (`Tetrahedron`, `Dodecahedron`, `Icosahedron`,
  `TruncatedOctahedron`, `TruncatedIcosahedron`) transpiled to a call of
  `sdf_<name>(...)` that no transpiler defined — every WGSL / GLSL / HLSL
  shader containing one failed to compile on the GPU. The helpers are now
  emitted in all three languages, mirroring `primitives::gdf_vectors`
  (GPU ↔ CPU ≤ 3.4e-7 on Metal).
- `ColumnsUnion` emitted a truncated declaration (`var d3_a2 = mi    var
  d3_m = …`) left behind by an abandoned string-building attempt; the arm
  now emits the law once. Its modulo was WGSL `%` / HLSL `fmod` (truncated,
  sign of the dividend) while the CPU law and GLSL `mod` are floor modulo —
  a whole column period of drift for negative operands; `modulo_expr` is
  floor modulo in every language.
- GLSL `PolarRepeat` emitted `atan2(y, x)`, which GLSL does not have
  (`atan(y, x)`); the walker now goes through `ShaderLang::atan2_expr`.
- Each transpiler's `generate_shader` kept a second, hand-copied table of
  helper sources that silently skipped unknown names (`_ => {}`) — that is
  how the polyhedra went missing. The single `helper_source` table is now
  the only source and an unregistered helper panics at transpile time.
- GPU marching cubes failed to build its Pass 3 pipeline on DX12 (Windows,
  FXC `X4505: Sum of temp registers and indexable temp registers exceeds
  limit of 4096`): the 4096-entry triangle table was a WGSL module `const`
  that naga's HLSL backend lowers into indexable temporaries. It is now a
  read-only storage buffer (`TRI_TABLE`, binding 5). Hidden until now by
  the `continue-on-error` on the shader test step.
- Oracle: `tests/test_transpiler_naga_validate.rs` parses **and validates**
  (`naga::valid::Validator`) the WGSL and GLSL of every corpus node
  (features `gpu` / `gpu,glsl`); the corpus moved to `tests/common/corpus.rs`
  so every integration test can share it.

### Fixed — self-review 2026-09-15 (round 2: marching cubes output)

- **Every marching-cubes triangle was wound inward** (CPU `marching_cubes` /
  `sdf_to_mesh`, the compiled and adaptive variants, and the GPU compute
  path): `CORNER_OFFSETS` numbered the cube with its second and third axes
  swapped relative to the Bourke / Lorensen edge and triangle tables, a
  mirror image of the table's cube. A unit sphere at res 32 had 3608 of 3608
  triangles facing inward and a signed volume of −4.088 (truth +4.189); STL
  facets stored the (correct) averaged vertex normal next to a contradicting
  vertex order, so slicers that use the winding read every export as an
  inside-out solid. The corner numbering now matches the tables (0–3 on the
  y = 0 face, 4–7 on y = 1) on both CPU and GPU. **Breaking for consumers
  that compensated for the flip** (e.g. rendered with front-face culling set
  to CW, or negated normals from `(b − a) × (c − a)`): mesh topology and
  vertex positions are unchanged, only the index order per triangle.
- `sdf_to_mesh` was not closed on grids aligned with the surface: a grid
  edge shared by four cells was interpolated from each cell's local endpoint
  order, so the four copies differed in their last bits and vertex
  deduplication could not merge them (16–64 open edges at res ≥ 64). Edge
  vertices are now interpolated from the lexicographically smaller corner in
  every cell (bit-identical), and triangles that collapse when a grid corner
  sits exactly on the iso-level are dropped after deduplication
  (`mesh::remove_degenerate_triangles`, also exported). Oracle:
  `tests/test_mesh_orientation.rs` — all triangles outward against ∇f,
  signed volume positive and within 5 % of the analytic sphere / torus,
  zero open edges, vertex count = distinct positions, STL round trip facet
  normal ∥ winding; the GPU variant runs under `--features gpu-mesh`
  (Metal-verified).

### Changed

- FFI handle registries tolerate a poisoned lock (`PoisonError::into_inner`):
  a caught panic while a registry lock was held no longer turns every later
  FFI call into an error.
- CI: the `unity` / `unreal` meta-feature builds are hard gates
  (`continue-on-error` removed).
- CI: new `gpu-parity` job (ubuntu + Mesa lavapipe software Vulkan) runs
  the GPU ↔ CPU law / noise parity tests, the naga shader validation and
  the GPU marching-cubes orientation test with `ALICE_SDF_REQUIRE_GPU=1`,
  which turns "no adapter → skip" into a failure. Until now the only
  correctness oracle for the transpilers had never executed in CI; the
  `Test (shader transpilers)` step is also a hard gate (its
  `continue-on-error` is removed).

## [v1.10.3] - 2026-09-15

### Fixed

- Cell-boundary rounding now agrees on every evaluation path. The repeat /
  polar-repeat / helix laws snapped with `round`, whose tie direction differs
  per path (`f32::round` ties away from zero; `wide::f32x8::round` ties to even
  on AVX / NEON but away from zero on the SSE2 fallback; Cranelift `nearest`,
  WGSL `round` tie to even; GLSL `round` is implementation-defined; HLSL
  `round` ties away). A point on a cell boundary — every marching-cubes grid
  whose step divides the spacing has them — was folded into a different cell
  per path, changing the distance by a whole cell (1.2 for
  `sphere(0.3).translate(0.6,0,0).repeat_infinite(2,2,2)` at x = ±1: scalar
  1.3 / SIMD 0.1 / JIT 1.3). The canonical rule is now `floor(x + 0.5)`
  (`crispy::round_half_up`, `Real::round_half_up`) in the tree evaluator, the
  generic scalar / SIMD stack machine, the interval evaluator, both JITs and
  the GLSL / WGSL / HLSL transpilers. `Real::round` is unchanged but documented
  as not path-safe at ties.
- `PolarRepeat` tree evaluation used a different law from the compiled paths
  (`%` fold with a `+100·sector` offset) and picked a different sector at exact
  sector boundaries; it now delegates to the same `sector` / `count / TAU`
  round-trick law the compiler bakes into the instruction, and the shader
  transpilers snap with `angle * (n / TAU)` (same operands) instead of
  `angle / sector`.
- Parity corpus: tie sample points and offset (asymmetric) repeat children
  added (`tests/test_evaluator_opcode_parity.rs`); new
  `tests/test_round_tie_parity.rs` pins tree / compiled / SIMD / JIT agreement
  at cell boundaries and asserts the shader text uses `floor(x + 0.5)`.
- Test gating: `tests/noise_shader_validate.rs` and the two WGSL
  `npr::scene_composer` tests require the `gpu` feature (they use
  `WgslShader`) and are now gated on it, so `--features glsl,hlsl` without
  `gpu` compiles and passes.

### Changed

- `rust-version` corrected from `1.75` to `1.85`: the declared MSRV had been
  false since the lockfile picked up `clap_lex 1.1.0` (edition 2024), so
  `cargo check` on 1.75 failed at manifest parsing for the default `cli`
  feature. 1.85 is verified for the default and docs.rs feature sets; a CI
  `msrv` job now pins the declared toolchain.
- docs.rs builds with `glsl, hlsl, jit, svo, terrain, destruction, gi, ffi`
  (`[package.metadata.docs.rs]`); previously only the default feature was
  documented, hiding the transpilers, the JIT and the AAA modules.
- Cargo.toml `description` no longer references 1.7.7 / 1.8.0 for the bridge
  features (they remain path / git only).
- CI: strict clippy runs with `--all-targets` (tests, benches, examples).
- `resolver = "3"` (MSRV-aware dependency resolution, cargo 1.84+): `cargo
  update` no longer selects dependencies whose `rust-version` exceeds the
  crate's, so the lockfile cannot drift away from the declared MSRV again.
- Two `Option::map_or(true, ..)` sites rewritten as `is_none_or` — clippy's
  `unnecessary_map_or` had been silenced by the false 1.75 MSRV.

## [v1.10.2] - 2026-09-14

### Fixed

- `SdfNode` now drops iteratively (`src/types/drop.rs`): children are moved onto an explicit heap stack and released one `Arc` at a time, so freeing a tree no longer recurses once per level. A 2,400-deep `subtract` nest (the shape ALICE-LOL's stdlib products produce) overflowed a 2 MB thread stack on drop; the regression test now builds and drops 100,000-deep chains in a 256 KB thread. Shared subtrees (`Arc::clone`) are left to their last owner as before. Recursive `clone` / `node_count` / evaluators are unchanged.
- crates.io metadata: `homepage` / `documentation` (docs.rs) added to `Cargo.toml` — the crates.io page had no Documentation link before 1.10.2 (published 2026-09-15 together with 1.10.0 / 1.10.1 changes).
- README: bridge-feature notes no longer reference "v1.7.7 / v1.8.0"; bridges remain unavailable on crates.io releases (1.7.7 → 1.10.x).

## [v1.10.1] - 2026-09-14

### Changed — 1.10 Phase 2 (G1 + G2): one law per basic primitive and CSG operator

- The 13 basic primitives (`sphere` / `box3d` / `cylinder` / `torus` / `plane` / `capsule` / `cone` / `ellipsoid` / `rounded_cone` / `pyramid` / `octahedron` / `hex_prism` / `link`) and all 24 CSG binary operators (`union` … `tongue`, smooth / chamfer / stairs / columns families, `exp_smooth_*`) now have a single generic body `sdf_x_r<R: Real>` in `primitives::*` / `operations::*`. The existing scalar functions (`sdf_sphere(Vec3, f32)` etc.) are unchanged in signature and delegate to the generic law; the scalar and SIMD evaluator tables call the same generic function. Branches became `Real::select` (`cone`, `rounded_cone`, `pyramid`, `octahedron`, `ellipsoid` centre, `columns` early-out), `hypot` became `sqrt(x²+y²)` (≤ 1 ulp difference).
- Removed the SIMD-only `smooth_min_simd_rk` / `chamfer_min_simd` / `stairs_min_simd` / `eval_per_lane_binary` helpers (the generic laws replace them; `columns_*` and `exp_smooth_*` are now SIMD-native instead of per-lane).
- Added `Real::signum`.

## [v1.10.0] - 2026-09-14

### Changed — 1.10 Phase 1: one stack machine for scalar and SIMD

- **`compiled::real::Real`** — new scalar abstraction implemented for `f32` and `wide::f32x8` (`sqrt` / `abs` / `floor` / `round` / `min` / `max` / `sin_cos` / `atan2` / `exp` / `ln` / comparisons + `select` / per-lane `map` escape hatches) with `Vec3R<R>`. Every transform, modifier and post-processing law of the bytecode evaluator now exists once, as a generic function in `compiled::real` (`rotate_inverse` / `twist` / `bend` / `repeat_*` / `elongate` / `mirror` / `octant_mirror` / `revolution` / `extrude_*` / `taper` / `polar_repeat` / `shear` / `sweep_bezier` / `exp_smooth_*`), unit-tested against the canonical `modifiers::*` laws on both instantiations.
- **`compiled::eval_core::eval_bytecode<R>`** — the stack machine is generic; `eval_compiled` is `eval_bytecode::<f32>`, `eval_compiled_simd` is `eval_bytecode::<f32x8>`, `eval_compiled_bvh` shares the `f32` instantiation. The 2,250-line hand-written SIMD evaluator and the 1,400-line scalar evaluator are gone; the only per-instantiation code left is the leaf-primitive / CSG-binary law table (`compiled::prim_table::PrimTable`, bodies moved verbatim into `prim_table_scalar.rs` / `prim_table_simd.rs`). Phase 2 folds those into generic `sdf_x<R: Real>` laws.
- SIMD `LatticeDeform` now evaluates the lattice once per lane instead of twice (the per-lane escape returns point and Jacobian together).
- Performance (Apple Silicon, A/B against 1.9.2, min of 3 interleaved rounds): the generic evaluator is faster on every compiled path — `sphere` 38.4 → 30.2 ns (−21%), `translate×5` −17%, `rotate×5` −11%, `round×5` −13%, `twist×5` −9%, BVH sparse scene −5…−11%, 8-lane SIMD `translate×5` −9%, `twist×5` −23%, SoA 10k −5%. Getting there required three fixes worth recording: push frames as a direct struct literal (no temporary), leave the value stack untouched at `PopTransform` for point-only frames, and keep per-lane frame data (Extrude's z, LatticeDeform's Jacobian) in a side array instead of inflating every frame by two `R`s. New `benches/frame_cost.rs` guards exactly this.
- Public API unchanged: `eval_compiled*`, `eval_compiled_simd`, `eval_compiled_batch_simd(_parallel)`, `eval_gradient_simd`, `eval_distance_and_gradient_simd`, `Vec3x8`, `Quatx8`, the SoA entry points and the BVH entry points keep their signatures. `compiled::real` is public so downstream code can write `Real`-generic SDF laws.

### Fixed

- `Noise` evaluated Perlin gradient noise on the CPU / SIMD / bytecode paths but the shader transpilers emitted `hash_noise_3d` value noise. The transpilers now emit `perlin_noise_3d` — a verbatim port of `modifiers::perlin_noise_3d` (xor-multiply lattice hash of the `i32` cell coordinates and seed, 16-entry gradient LUT, quintic fade) — in GLSL / WGSL / HLSL, so every path renders the same Perlin field. `tests/test_gpu_noise_parity.rs` (feature `gpu`) measures |GPU − CPU| ≤ 7.2e-7 for `Noise` as well; `tests/noise_shader_validate.rs` (feature `glsl`) parses the generated WGSL and GLSL with naga. Shader-rendered `Noise` patterns change from value noise to the intended Perlin.
- `SurfaceRoughness` evaluated a different noise on every path: the CPU used its own `sin`-hash value-noise fbm (amplitude 0.5, per-octave rotation) while the GLSL / WGSL / HLSL `hash_noise_3d` helpers used a `sin`-hash fbm with amplitude 1.0 and no rotation, and `sin` of large arguments differs between GPU and CPU anyway. The noise law now exists once: `modifiers::surface_roughness::{hash_noise_3d, fbm}` (PCG lattice hash over the corner bits + seed, trilinear smoothstep blend, `2v - 1`; fbm = `Σ 0.5^i · noise(p · 2^i, 42)`) and all three shader helpers emit the identical function with `floatBitsToUint` / `bitcast` / `asuint`. `tests/test_gpu_noise_parity.rs` (feature `gpu`, skips without an adapter) measures |GPU − CPU| ≤ 7.2e-7 on 2048 points. The interval widening is `|amplitude| · (2 − 2^(1 − octaves))`. Realised roughness patterns change (statistics unchanged); the `Noise` node still pairs CPU Perlin with shader value noise and is tracked separately.
- `interval::eval_interval` violated its own contract (`lo ≤ sdf(p) ≤ hi`) for 32 node kinds — 2,045 violations on the 120-node parity corpus. Bounding-sphere lower bounds assumed a radius the shape exceeded or an exact distance the evaluation does not provide (`RoundedCylinder`, `HexPrism`, `Tube`, `TriangularPrism`, `Tetrahedron` / `Dodecahedron` / `Icosahedron` / `Truncated*`, `BoxFrame`, `Ellipsoid`, the extruded 2D shapes, …), `Taper` / `Shear` / `RepeatFinite` / `OctantMirror` / `IcosahedralSymmetry` / `LatticeDeform` mis-modelled their domain maps, and `Chamfer*` / `Stairs*` / `ExpSmooth*` under-estimated the blend widening. Arms now use a Lipschitz form (`eval(centre) ± L·half_diagonal`, sound for every 1-Lipschitz law), exact interval arithmetic on the actual formulas (`Superellipsoid`, `BlobbyCross`, `Tunnel`, `Helix`, chamfer), or interval images of the domain maps. `tests/test_evaluator_opcode_parity.rs::interval_eval_contains_point_values` pins the contract on the whole corpus; `analytic_gradient_matches_numerical` does the same for `eval::gradient` (already sound).
- `modifiers::surface_roughness` hash was `fract(sin(h)) * 43758` (±43758) instead of `fract(sin(h) * 43758)`, and `value_noise` hid it with a trailing `fract()` that turned the "smooth value noise" into a discontinuous sawtooth in (-1, 1); fbm therefore left `[-1, 1]` and the roughness interval was unsound. Fixed at the source (GLSL-style non-negative fract, no wrap); the shader paths already used their own `hash_noise_3d` fbm and are unaffected.
- `examples/gpu_eval.rs` did not build with `--features gpu` (`WgslShader::transpile` gained a `mode` argument). CI now builds the feature-gated examples (`cargo build --examples --features "glsl,hlsl,gpu"`) so example API drift fails fast.

## [v1.9.2] - 2026-09-14

**One law per opcode, every path** — closes the follow-ups left open by 1.9.1: the shader / JIT backends now share the CPU sign convention, the BVH is an annotation pass over the main compiler instead of a third hand-copied compiler, the JIT SIMD compilers fail loudly instead of emitting `f32::MAX`, and the parity corpus covers six evaluation paths plus an AABB-conservativeness oracle. First crates.io release since 1.9.0 (1.9.1 was never published; its notes below are included).

### Fixed

- **`Plane` sign in GLSL / WGSL / HLSL / BlinkScript transpilers and the Cranelift JITs** (`dot(p, n) + d`) now matches `sdf_plane` and every CPU evaluator (`dot(p, n) - d`, "distance from origin"). **Shader output changes for scenes using `Plane`** — flip the sign of `distance` if you relied on the old convention.
- **`sdf_regular_polygon` was unbounded**: the sector fold only handled `z >= 0` and the 2D term was a half-plane distance, so half the plane evaluated as "inside". Replaced with the exact regular-polygon law (circumradius `radius`, XZ plane) in Rust and in all three shader helper libraries. Caught by the new AABB-conservativeness test.
- **`LatticeDeform` outside its bounding box**: points were clamped to the boundary (every outside point mapped to the same deformed point) and the `0.1` Jacobian floor inflated distances 10x. Outside points now pass through unchanged with correction `1.0` (standard FFD). Tree result changes for scenes evaluating `LatticeDeform` outside the lattice.
- **BVH compiler was a third hand-copy of the compile law** (68 arms, no AABB laws for 60+ primitives, so it rejected them). `CompiledSdfBvh::try_compile` now reuses `CompiledSdf::try_compile` and computes AABBs with the instruction-driven walker in `compiled::refit` — every tree the main compiler accepts, the BVH accepts (the nine kinds 1.9.1 rejected included). `refit::primitive_aabb` / `csg_binary_aabb` / `transform_or_modifier_aabb` are exhaustive over `OpCode`.
- **`refit` scene AABB** was the union of every intermediate push (an inner child's untransformed bound leaked into the scene bound after `refit_all`); it is now the root's AABB.
- **`refit` `RoundedCone` AABB** ignored the end-cap spheres (`y` range is `[-hh - r1, hh + r2]`).
- **JIT SIMD (`jit::JitSimdSdf` / `JitSimdSdfDynamic`) silently pushed `f32::MAX` for the 82 opcodes without a codegen arm** and treated `Noise` as a no-op. `compile` now returns `Err("JIT SIMD: no codegen arm for opcode …")` so callers fall back to the interpreter instead of rendering nothing.
- **Cranelift JIT law drift** caught by the extended corpus: `Ellipsoid` centre (`0` instead of `-min(radii)`), `Engrave` (`0.5` instead of `1/√2`), `RepeatFinite` (clamped to `±count` instead of `±count/2`), `Bend` rotation sign, and unreduced degree-5 Taylor sin/cos (>10% error for `|x| > 2` in `Twist` / `Bend` / `PolarRepeat`) — both JITs now use range reduction to `[-π/2, π/2]` plus degree-9/8 series (≤ 3e-5 abs error).

### Added

- `compiled::OpKind` + `OpCode::kind()` — exhaustive stack-machine classification (`Primitive` / `Binary` / `Transform` / `Modifier` / `PopTransform` / `End`); `is_primitive` / `is_binary_op` / `is_transform` / `is_modifier` are now derived from it instead of numeric ranges.
- `CompiledSdfBvh::aux_data` — the BVH now carries the side buffer (heightmaps, lattices, bones, IFS matrices, polygon vertices). **Struct-literal constructors of `CompiledSdfBvh` outside the crate must add the field.**
- `tests/test_evaluator_opcode_parity.rs` now compares six paths (tree / scalar / SIMD / BVH / Cranelift JIT / JIT SIMD, the last two under `--features jit`) and adds `primitive_and_scene_aabbs_are_conservative` (grid-samples every corpus node: `sdf(p) ≤ 0 ⇒ p ∈ scene AABB`).

### Changed

- `compiled::jit_simd::JitSimd` is **deprecated** and is now a thin wrapper over `compiled::jit::JitSimdSdf` (it was a 2,500-line divergent copy). `compile` / `eval` / `eval_soa` keep their signatures.
- `refit::RefitError::UnsupportedOpcode` is no longer produced (every opcode has an AABB law); the variant is kept for API compatibility.

## [v1.9.1] - 2026-09-14

**Compiled evaluator parity** — every compiled evaluation path now executes the same law as the tree evaluator, and the opcode dispatch is exhaustive by construction.

### Fixed

- **Scalar / BVH evaluators silently mis-evaluated 11 / 18 opcodes.** `eval_compiled` lacked arms for `Circle2D` / `Rect2D` / `RoundedRect2D` / `Segment2D` / `Polygon2D` / `Annular2D` / `ExpSmoothUnion` / `ExpSmoothIntersection` / `ExpSmoothSubtraction` / `Shear` / `Animated`; `eval_compiled_bvh` additionally lacked `IFS` / `SdfSkinning` / `LatticeDeform` / `HeightmapDisplacement` / `IcosahedralSymmetry` / `ProjectiveTransform` / `SurfaceRoughness`. A `_ =>` fallback evaluated unknown primitives as a unit sphere, unknown binary ops as plain `min`, and unknown modifiers as a no-op (which for `Shear` then underflowed the coordinate stack at `PopTransform`). Both evaluators are now thin wrappers over a single exhaustive stack machine (`compiled::eval_scalar_core`), so a new `OpCode` without an evaluator arm is a compile error.
- **`Polygon2D` lost its vertices at compile time** and evaluated as a unit sphere on every compiled path. The compiler now serialises vertices into `aux_data` and all paths evaluate the real polygon.
- **`SineDisplacement` lost its frequency at compile time** (collapsed to the legacy `Displacement` law with frequency 5). `Instruction::displacement` now carries `[amplitude, fx, fy, fz]` and a new `Instruction::sine_displacement` preserves the per-axis frequency.
- **`LatticeDeform` ignored the Jacobian correction** on compiled paths; the tree law `eval(child, q) / correction` is now applied at `PopTransform` (per lane on SIMD).
- **BVH compiler silently replaced unsupported nodes with `sphere(0.001)`** (`IFS` / `SdfSkinning` / `LatticeDeform` / `HeightmapDisplacement` / `IcosahedralSymmetry` / `ProjectiveTransform` / `SurfaceRoughness` / `SineDisplacement` / `Terrain`). `CompiledSdfBvh::try_compile` now rejects them with `CompileError::UnsupportedPrimitive`; `BvhCompiler::compile_node` is exhaustive.
- **BVH compiler dropped `OctantMirror`** (compiled the child only). It now emits the modifier with a symmetric cube AABB.
- **`CompiledSdf` compiled `Terrain` to a silent sphere**; `try_compile` now rejects it with `UnsupportedPrimitive("Terrain")`.
- **SIMD (`eval_compiled_simd`) diverged from the scalar law** on: `Plane` (`dot + d` instead of `dot - d`), `Ellipsoid` (0 instead of `-min(radii)` at the centre), `RepeatFinite` (clamped to `±count` instead of `±count/2`), `HeightmapDisplacement` (added instead of subtracted the displacement, sine fallback when aux missing), `SurfaceRoughness` (ad-hoc FBM instead of `modifiers::surface_roughness`), `Segment2D` / `Polygon2D` (bounding-sphere fallback), `ExpSmooth*` (Schraudolph exp + a Padé ln whose linear term was ~2x off → up to 35% error), and every trig-based opcode (Bhaskara I sin/cos with 1.6e-3 abs error, 3.8e-3 rad atan2 — amplified to >10% on TPMS / `Twist` / `Bend` / `PolarRepeat`). SIMD now uses `wide`'s `sin` / `cos` / `atan2` and calls the shared scalar law per lane where no exact SIMD form exists.

- **`--features font` (and therefore `--all-features`) did not build on crates.io.** The empty `font` feature gated `font_bridge`, which imports the undeclared `alice_font` crate, so every user enabling it — and `cargo-semver-checks`, which enables all features — hit `unresolved import alice_font`. The feature is kept (removing it would be a semver-major break) but is now inert: `font_bridge` and the `text_to_3d_demo` example additionally require `--cfg alice_font_bridge` plus a local `alice-font` path dep.
- **`godot` feature did not build**: `to_glsl` called a non-existent `compiled::glsl::transpile_glsl`; it now uses `GlslShader::transpile(node, GlslTranspileMode::Hardcoded).source`.
- **`MeshRepair::repair_all` left non-manifold edges behind.** `merge_duplicate_vertices` can collapse two vertices of a sliver triangle (new zero-area face) and make two neighbouring slivers reference the same three vertices (duplicate face → edge with 4 incident triangles). The old order (`degenerate → merge → fix_normals`) never cleaned what the merge created — a marching-cubes `sphere(10)` at resolution 96 kept 96 non-manifold edges after repair (measured 2026-09-14 in the text-to-print 3MF export path). `repair_all` now runs `degenerate → merge → degenerate → remove_duplicate_triangles → fix_normals` and the sphere / table regression test asserts 0 non-manifold and 0 boundary edges.

### Added

- `MeshRepair::remove_duplicate_triangles` — drops winding-insensitive duplicate faces and index-collapsed triangles (keeps the first occurrence).
- `SdfNode::box3d_half_extents(hx, hy, hz)` — half-extent spelling of the plain box, matching `rounded_box` and the LOL DSL `box3d`. `box3d` (full dimensions) and `rounded_box` (half-extents) docs now state the asymmetry explicitly; neither signature changes.
- `primitives::{sdf_circle_2d, sdf_rect_2d, sdf_rounded_rect_2d, sdf_segment_2d, sdf_annular_2d, sdf_polygon_2d, sdf_polygon_2d_xy, sdf_polygon_2d_flat, extrude_2d}` — single-source 2D-extruded primitive laws used by tree / scalar / BVH / SIMD.
- `operations::{sdf_exp_smooth_union, sdf_exp_smooth_intersection, sdf_exp_smooth_subtraction}` — blend-width (`d/k`) exponential smooth laws (distinct from the rate-based `smooth_min_exp`).
- `modifiers::modifier_shear` — inverse shear law shared by all evaluators.
- `Instruction::sine_displacement(amplitude, fx, fy, fz)`.
- `tests/test_evaluator_opcode_parity.rs` — 120-node corpus covering every compilable `SdfNode` variant, compared across tree / scalar / SIMD / BVH at 8 sample points, plus a guard that the corpus reaches all 124 emitted opcodes and that unsupported nodes are rejected loudly.

### Changed

- `compiled::eval` and `compiled::eval_bvh` are now thin wrappers; the stack machine lives in `compiled::eval_scalar_core` (~2,300 lines of duplicated dispatch removed).
- `CompiledSdfBvh::try_compile` rejects the nine node kinds listed under Fixed (previously accepted and mis-compiled).

### Known limitations

- (both resolved in 1.9.2) The shader / JIT `Plane` sign and the `LatticeDeform` outside-bbox law.

## [v1.9.0] - 2026-09-13

**NPR compiled pipeline + SIMD batch + GPU bytecode** — Phase 12-D / 13 / 14 landing as additive minor bump on top of 1.8.0 NPR module foundation. Plus rustdoc broken-intra-doc-link fix and 6-issue clippy cleanup in test code.

### Added

- **Phase 14** — GPU bytecode serialisation and WGSL evaluator emitter. New public API:
  - `npr::compiled_color::gpu_opcode_tag` — stable `u32` tag constants for all 17 native opcodes (public so the WGSL evaluator's constants stay in lockstep with Rust)
  - `npr::compiled_color::gpu_palette_source_tag` — stable `u32` tag constants for `PaletteSource`
  - `npr::compiled_color::GpuColorProgram` — upload-ready flat `[u32]` bytecode stream with `as_words` / `byte_len` / `deserialize` (round-trip check that decodes the stream back into a `CompiledColorPipeline`)
  - `npr::compiled_color::SerializeError` / `DeserializeError` — non-panicking error surface (`Fallback` rejected up front; unknown opcode / truncated payload / unknown palette source detected on decode)
  - `npr::compiled_color::opcode_word_count` — payload-word count lookup keyed by opcode tag
  - `CompiledColorPipeline::serialize() -> Result<GpuColorProgram, SerializeError>` — encode the CPU-side opcode stream into a GPU-uploadable buffer
  - `npr::compiled_color::emit_wgsl_bytecode_evaluator() -> String` — canonical WGSL source that defines `AliceNprBytecodeCtx` + `alice_npr_eval_bytecode(program_len, ctx) -> vec3<f32>` (stack depth 32). The caller supplies `fn alice_npr_load(index: u32) -> u32`, decoupling the evaluator from any specific bind-group layout and avoiding the `unrestricted_pointer_parameters` WGSL extension.
- Round-trip tests: `serialize_all_native_variants_roundtrip` covers every native opcode; `serialize_deep_composition_roundtrip` covers a nine-level composition tree. Encode → decode → scalar `eval` matches the original pipeline lane-for-lane.
- Naga validation tests (new `tests/npr_bytecode_wgsl_validate.rs`): the emitted evaluator wrapped in a minimal fragment-shader entry point parses (`naga::front::wgsl::parse_str`) and passes full semantic validation (`naga::valid::Validator` with `ValidationFlags::all()`).
- **Phase 12-D** — `CompiledColorPipeline` native opcode coverage extended to all 17 current `NprColorNode` variants. New `ColorOp` variants: `Multiply` / `Add` / `OutlineOver` / `Fresnel` / `Saturate` / `Bloom` / `PosterizeColor` / `Vignette` / `Palette3` / `Palette5` / `Hatch` / `Tonemap` / `SpeedLine`. A well-formed pipeline compiled from any current DSL surface now contains zero `Fallback` opcodes; the `Fallback` opcode is preserved as a forward-compat seam for future variants.
- **Phase 13** — 8-lane SIMD batch evaluator via `wide::f32x8`. New public API:
  - `npr::compiled_color::NprColorBatch8` — SoA 8-lane RGB colour batch with `splat` / `from_vec3s` / `to_vec3s` / `lerp` / `scale` / `mul_componentwise` / `add_vec3x8` / `dot_scalar` / `max_channel`
  - `npr::compiled_color::NprBatchContext8` — SoA 8-lane shading context (derived scalars only: `n_dot_l` / `n_dot_v` / `sdf` / `uv_x` / `uv_y` / `time`), built from `[NprColorContext; 8]` via `from_contexts`
  - `CompiledColorPipeline::eval_batch8(&NprBatchContext8) -> NprColorBatch8` — evaluates the same bytecode across 8 lanes in parallel
  - SIMD-native path for 14 opcodes (`PushConstant` / `Toon` / `SoftToon` / `TwoTone` / `Multiply` / `Add` / `Scale` / `OutlineOver` / `Saturate` / `Bloom` / `PosterizeColor` / `Vignette` / `Palette3` / `Hatch` / `Tonemap`); per-lane scalar over the SoA batch for the remaining 3 (`Fresnel` uses `powf`, `SpeedLine` uses `atan2`, `Palette5` walks a 4-segment palette).
- Benchmarks: `bench_color_pipeline` gains `deep_composition_eval` / `deep_composition_compiled_eval` (6-level composition touching `Toon` + `OutlineOver` + `Fresnel` + `Vignette` + `Saturate` + `Tonemap`) plus P13's `toon_batch8_eval` / `toon_with_outline_batch8_eval` / `deep_composition_batch8_eval` per-call figures.
- Tests: `npr::compiled_color::tests` gains 16 native-opcode coverage tests plus `all_current_variants_compile_without_fallback` regression guard, and 19 batched tests (`vec3x8_from_vec3s_roundtrip` + `batch_matches_scalar_for_*` for every current variant + full-variant composition regression) asserting `eval_batch8` == 8 x `eval` per lane.

### Changed

- `npr::dsl::palette_source_scalar` promoted to `pub(crate)` so `compiled_color::ColorOp::{Palette3, Palette5}` can share the tree-eval scalar-source semantics.
- `prelude` re-exports `NprBatchContext8` and `NprColorBatch8` from `npr::compiled_color`.

### Performance (Apple Silicon, Phase 13)

Per-lane cost of the batched path (total time / 8):

| Pipeline | Tree eval (scalar) | Compiled scalar | Batch8 per-lane | Batch8 vs tree |
|----------|--------------------|-----------------|-----------------|----------------|
| `toon` shallow | 4.98 ns | 21.3 ns | 5.2 ns | ~1.04× (parity) |
| `toon` + outline | ~5.0 ns | 21.7 ns | 5.5 ns | ~1.10× |
| Deep 6-level composition | 18.2 ns | 28.9 ns | **11.4 ns** | **0.63×** |

The deep-composition case is the first regime where the compiled pipeline beats the tree walker outright. Shallow `toon` remains parity because opcode-fetch overhead dominates trivial arithmetic.

## [v1.8.0] - 2026-09-13

**NPR module landing** — a new procedural NPR (Non-Photorealistic Rendering) subsystem across 12 phases (P1 through P12-A) landing as `alice_sdf::npr`. The 5 bridge dependencies (`alice-codec` / `alice-physics` / `alice-cache` / `alice-font` / `alice-asp`) remain trimmed as in 1.7.7 because they have not yet been published to crates.io; scheduled restoration in a future release once upstream publishes.

### Added

- **`npr` module** — Procedural NPR (Non-Photorealistic Rendering) primitives across 9 categories, all closed-form and texture-free (Phase 2 Law-only compliant)
  - `npr::toon` — `toon_ramp`, `soft_toon_ramp`, `two_tone`, `posterize_color`
  - `npr::outline` — `distance_field_outline{,_soft}`, `curvature_outline`, `depth_step_outline`, `composite_outline`
  - `npr::sky` — `sky_gradient_bands`, `puffy_cloud_layer`, `distance_color_quantize`, `light_shaft_beam`, `sun_disc`
  - `npr::rim` — `fresnel_rim`, `procedural_matcap` (2x2 palette bilinear, no texture), `stylized_specular`
  - `npr::hatch` — `hatch_lines`, `cross_hatch`, `paper_grain`, `pencil_shade`
  - `npr::distortion` — `hand_drawn_jitter`, `sketch_wobble`, `line_boil`
  - `npr::palette` — `palette_gradient`, `time_of_day`, `season_palette`
  - `npr::composition` — `vignette`, `bloom_toon`, `chromatic_offsets`
  - `npr::motion` — `speed_line`, `impact_flash`
  - `npr::noise` — `NoiseField` trait + `HashNoise` deterministic hash-based value noise + `PerlinNoise` gradient noise + `WorleyNoise` cellular noise + `SimplexNoise` skewed-lattice gradient noise + `fbm` multi-octave composer
  - `npr::sdf_integration` — Adapters that consume `SdfNode` via `eval`, `eval_normal`, and `autodiff::mean_curvature`: `curvature_outline_from_node`, `distance_outline_from_node`, `toon_shade_from_node`, `soft_toon_shade_from_node`
  - `npr::dsl` — `NprColorNode` expression tree + `NprColorContext` for composing NPR primitives into a color pipeline
  - `npr::shader_glue` — Core (14 primitives) + palette (`sky_gradient_bands_3`, `palette_gradient_5`, `time_of_day`, `season_palette`) GLSL / WGSL / HLSL helper string constants + `helpers_for` / `palette_helpers_for` / `full_helpers_for(ShaderLanguage)` dispatch
- All NPR items re-exported from the `prelude` module
- `examples/npr_toon_demo.rs` — 9-category primitive tour
- `examples/npr_background_scene.rs` — Shadertoy-style raymarching background scene composing multiple NPR primitives
- `benches/npr_primitives.rs` — Criterion benchmarks across all 9 categories plus noise and DSL evaluation
- `npr::scene_composer::SceneShaderBuilder` (feature-gated: `glsl` / `hlsl` / `gpu`) — Builder that composes the NPR helper library, the transpiled SDF evaluator, and a canonical raymarching `main()` per shader language into a single shader source string
  - `.with_pipeline(NprColorNode)` — Replace the default `soft_toon + composite_outline` hit-branch colour block with a custom `NprColorNode` expression tree
- `npr::dsl_shader::transpile_npr_color_node` — Transpile an `NprColorNode` DSL tree into a shader-language snippet (`NprShaderSnippet`) usable across GLSL / WGSL / HLSL
- `NprColorNode` new variants: `Multiply` / `Add` / `Scale` / `Fresnel` / `Saturate` / `Bloom` / `PosterizeColor` / `Vignette` / `Palette3` with builder helpers (`.multiply`, `.plus`, `.scale`, `.with_fresnel`, `.saturate`, `.bloom`, `.posterize`, `.vignetted`)
- `PaletteSource` enum (`NDotL` / `NDotV` / `Sdf` / `UvY`) driving `Palette3`
- `NprColorContext.uv: Vec2` + `NprShaderContext.uv: &str` for UV-dependent variants
- `alice_saturate(color, factor)` added to `NPR_GLSL_HELPERS` / `NPR_WGSL_HELPERS` / `NPR_HLSL_HELPERS`
- `alice_palette_gradient_3(t, c0, c1, c2)` added to `NPR_*_PALETTE_HELPERS`
- `NprColorNode::Hatch { base, angle_rad, density, thickness, ink }` variant with `.with_hatch` builder helper
- `alice_hatch_lines(uv, angle_rad, density, thickness)` added to `NPR_GLSL_HELPERS` / `NPR_WGSL_HELPERS` / `NPR_HLSL_HELPERS`
- `NprColorNode::Palette5 { source, c0..c4 }` variant reusing `alice_palette_gradient_5`
- `NprColorNode::Tonemap { child, exposure }` variant with `.tonemap_reinhard` builder helper
- `NprColorNode::SpeedLine { base, focus, count, thickness, ink }` variant with `.with_speed_lines` builder helper
- `alice_tonemap_reinhard(color, exposure)` and `alice_speed_line(uv, focus, count, thickness)` added to `NPR_GLSL_HELPERS` / `NPR_WGSL_HELPERS` / `NPR_HLSL_HELPERS`
- `NprColorContext.time: f32` + `NprShaderContext.time: &str` (canonical `"iTime"`) for animation
- `PaletteSource::TimeCycle` — `fract(time)` driver for cyclic palettes
- `SceneShaderBuilder` shader output now declares an `iTime` uniform (`layout(binding=0) uniform SceneUniforms.iTime` in GLSL, `SceneUniforms.iTime` in WGSL aliased as `iTime` in `fs_main`, `cbuffer SceneCB.iTime` in HLSL)
- `npr::compiled_color::CompiledColorPipeline` — Host-side bytecode compilation of `NprColorNode` trees into a flat `ColorOp` stream evaluated by a small stack machine. Currently natively supports `Constant` / `Toon` / `SoftToon` / `TwoTone` / `Scale`; other variants use a transparent `Fallback` opcode that delegates to the recursive tree walker. Ships now to lock in the API ahead of SIMD / GPU integration; on shallow trees scalar bytecode is presently slower than tree eval (measured on Apple Silicon: 3.5 ns vs 19 ns for `toon`)
- `benches/npr_primitives.rs::bench_color_pipeline` gains `toon_compiled_eval` and `toon_with_outline_compiled_eval` benchmarks that compare the compiled pipeline against tree evaluation
- `NprShaderContext.n_dot_v` field for Fresnel-driven pipelines; canonical scene shader now declares `ndv = -dot(n, ray_dir)` in the hit branch
- `tests/npr_shader_validate.rs` — Naga-based validation of `SceneShaderBuilder` GLSL and WGSL output (default pipeline + `.with_pipeline` custom trees), plus `naga::valid::Validator` semantic validation on the full-variant WGSL pipeline
- `alice_sun_disc` added to `NPR_GLSL_HELPERS` / `NPR_WGSL_HELPERS` / `NPR_HLSL_HELPERS`
- `examples/npr_scene_shader.rs` — Emit a fully-composed shader for a small CSG scene via `SceneShaderBuilder`
- `.github/workflows/npr-bench.yml` — Benchmark regression watchdog that compares NPR primitive latency between PR head and `main` baseline

## [v1.7.7] - 2026-09-12

**crates.io landing** — first release published to https://crates.io/crates/alice-sdf Absorbs the Unreleased mesh-optimization batch plus the 1.7.4-1.7.6 preparation work (bridge trim + security fixes + fuzz + CI hardening)

### Security

- **RUSTSEC-2025-0020** (pyo3 `PyString::from_object` buffer overflow) — resolved by pyo3 `0.23 → 0.29` major bump
- **RUSTSEC-2026-0177** (pyo3 `PyCFunction::new_closure` `Sync` missing) — resolved by pyo3 `0.23 → 0.29`
- **RUSTSEC-2025-0141** (bincode 1.x unmaintained) — resolved by bincode `1.3 → 2.0`; wire format compat kept via `config::legacy()` so existing `.asdf` files remain readable

### Removed (temporary, restoration scheduled in 1.8.0)

- **5 optional path deps + associated features**: `alice-codec`, `alice-physics`, `libasp` (ALICE-Streaming-Protocol), `alice-cache`, `alice-font` are removed from `[dependencies]`, and the matching features `codec` / `physics` / `asp` / `sdf-cache` / `font` from `[features]` The corresponding `src/*_bridge.rs` modules remain `#[cfg(feature = "...")]`-gated and simply do not compile on crates.io 1.7.7 Users who need the bridges keep using `path` / `git` deps against the sibling repos
- Previously prepared as v1.7.4 (2026-07-23) but that tag/publish was skipped; this release folds the trim + subsequent 1.7.5 / 1.7.6 (internal) hardening into a single crates.io landing

### Added — Mesh optimization batch (23 methods absorbed from zeux/meshoptimizer)

Large batch of mesh-optimization work absorbing 23 methods from the
zeux/meshoptimizer C++ library, adding meshopt binary-compatible codecs,
`EXT_meshopt_compression` glTF integration, vertex filters, triangle
stripification, and Nanite-style meshlet clusters No breaking API changes;
all additions are opt-in

### Added

#### meshopt binary-compatible codec

- **`mesh::meshopt_index_codec`** — indexcodec v1 port (EdgeFIFO +
  VertexFIFO + 16-entry `codeaux` table + 4-mode encoding: edge FIFO
  match, codeaux fast path, full triangle encode, reset detection)
  Public API: `encode_index_buffer(indices) -> Vec<u8>`,
  `decode_index_buffer(bytes, index_count) -> Result<Vec<u32>, CodecError>`
- **`mesh::meshopt_vertex_codec`** — vertexcodec v0/v1 port (16-byte
  groups + bit widths 0/1/2/4/8 + control byte 4-mode: bit-encoded,
  zero, literal, XOR+rotate channel) Public API:
  `encode_vertex_buffer(data, size)`,
  `encode_vertex_buffer_level(data, size, level)` with `level` selecting
  `0=scalar / 2=u8-u16 estimate / 3=u8-u16-u32 XOR+rot estimate`,
  `decode_vertex_buffer(bytes, count, size)`
- **`estimate_rotate` heuristic** — 8-rotation bit-consistency search
  matching meshopt `estimateRotate`, activated at `level >= 3`
- **`tests/meshopt_reference_vectors.rs`** — cross-verification against
  8 fixtures generated by the meshoptimizer v0.24+ C++ library
  (`tri_single`, `strip_small`, `seq_100`, `large_500`, `uniform`),
  proving binary compatibility of the Rust decoder with C++-encoded bytes

#### glTF `EXT_meshopt_compression`

- **`io::meshopt_gltf`** module — compact GLB writer applying meshopt
  encoding to POSITION / NORMAL / TEXCOORD_0 / JOINTS_0 / WEIGHTS_0 /
  indices `MeshoptGltfConfig { export_normals, export_uvs, level,
  double_sided }` with public API `export_glb_meshopt` /
  `export_glb_meshopt_bytes` and skinned variants
  `export_glb_meshopt_skinned` / `export_glb_meshopt_bytes_skinned`
- **`MeshoptSkinning { joints: Vec<[u8; 4]>, weights: Vec<[u8; 4]> }`**
  — external per-vertex bone indices + weights for glTF skinning without
  extending the `Vertex` struct (backward compat)
- **`GltfConfig::meshopt_compress: bool` + `meshopt_level: u8`** — enable
  the meshopt path from the existing `export_glb` / `export_glb_bytes`
  entry points via delegation to `io::meshopt_gltf`; existing
  KHR_mesh_quantization / material / bufferView paths are unaffected
  when the option is off

#### Vertex filters

- **`mesh::meshopt_filter`** module — three encoders + matching in-place
  decoders:
  - **Octahedral** (`encode_filter_oct_i16` / `decode_filter_oct_i16_in_place`)
    — unit-vector projection for normals/tangents, 50–75% smaller than
    raw `f32×3` storage with <1% angular error
  - **Quaternion** (`encode_filter_quat_i16` / `decode_filter_quat_i16_in_place`)
    — largest-component + cyclic-swizzle storage, double-cover discards sign
  - **Exponential** (`encode_filter_exp_u32` / `decode_filter_exp_u32_in_place`)
    — per-lane mantissa (24 bit) + shared exponent (8 bit) pack

#### Mesh optimization primitives

- **`mesh::stripifier`** — Evans-Skiena-Varshney greedy strip generation
  (`stripify(indices, vertex_count, restart_index)` /
  `unstripify(strip, restart_index)`) with 8-triangle lookahead buffer,
  primitive-restart or degenerate-triangle joining Empirical index
  reduction ~48% on closed sphere meshes
- **`mesh::meshlet`** — Nanite-style meshlet clustering
  (`build_meshlets_scan` V1 and `build_meshlets_adjacency` V2 with
  `MeshletConfig::quality()` enabling `adjacency_grow=true` +
  `cone_weight=0.25`) Emits Vulkan `VK_EXT_mesh_shader` /
  DirectX 12 mesh-shader-ready cluster data
- **`ClusterBounds` + `NormalCone { axis, cutoff_cos, apex }`** —
  cluster culling data with `cone_apex` computed via
  `NormalCone::from_normals_and_positions` for tighter backface rejection
- **`mesh::overdraw::optimize_overdraw`** — view-independent triangle
  sort preserving vertex-cache clusters, plus
  `optimize_overdraw_with_views` for custom view directions
- **`mesh::spatial_order::optimize_spatial_order`** — 30-bit Morton
  Z-order spatial locality reorder for BVH build speedup
- **`mesh::optimize::optimize_vertex_fetch`** + **`compute_atvr`** —
  vertex-fetch order + Average Transformed Vertex Ratio metric

#### Quantization + mesh codec

- **`mesh::quantization`** — snorm/unorm i8/i16 encode/decode helpers +
  IEEE 754 binary16 (`half_encode` / `half_decode`)
- **`mesh::mesh_codec`** — custom varint delta codec (independent from
  meshopt binary format) with header `b"ASDF"`, LEB128 varint, zigzag
  signed delta, per-slot triangle index delta encoding, per-byte
  position stream delta Typical index 2–3×, regular position 4–8×
  compression
- **glTF quantization integration** —
  `GltfConfig::quantize_positions` refactored to
  center-based `snorm_i16_encode` (full i16 range, 2× precision vs the
  legacy `[0, 32767]` half-range mapping); new
  `GltfConfig::quantize_normals` (`SBYTE snorm`),
  `quantize_uvs` (`USHORT unorm`), `quantize_colors` (`UBYTE unorm`),
  `quantize_tangents` (`SBYTE snorm`) with unified
  `KHR_mesh_quantization` extension trigger

#### Simplifier / decimation

- **`DecimateConfig::lock_vertices: Vec<bool>`** — per-vertex lock mask
  (meshopt `lockVertices` equivalent) for LOD-seam preservation
- **`DecimateConfig::error_absolute: bool`** (default `true`) — when
  `false`, `max_error` is scaled by the mesh AABB diagonal so the
  threshold applies proportionally to the mesh size, matching the
  meshopt `simplifier.cpp` non-`SimplifyErrorAbsolute` semantics

#### Mesh repair + UV metrics

- **`MeshRepair::orient_faces`** — BFS + signed-volume face reorientation
  for consistent winding
- **`MeshRepair::fill_holes`** — connected-component + triangle-fan hole
  filling
- **`MeshRepair::drop_specks`** — Union-Find + `min_ratio` (`f32`)
  small-island removal
- **`compute_uv_density`** — per-face texel-density measurement with
  `UvDensityReport`, `RECOMMENDED_MIN_TEXELS_PER_FACE = 30.0`, and
  `WARN_LOW_DENSITY_RATIO = 0.05`

#### glTF materials

- **`GltfConfig::double_sided`** — force `doubleSided: true` on all
  materials, addresses back-face culling of mixed-orientation faces from
  Dual Contouring / Marching Cubes output

### References

- zeux/meshoptimizer (MIT) v0.24+ — indexcodec, vertexcodec, stripifier,
  simplifier, clusterizer, overdrawoptimizer, spatialorder,
  vfetchoptimizer, quantization, vertexfilter
- Evans, Skiena, Varshney "Optimizing Triangle Strips for Fast
  Rendering" (1996)
- Cigolle et al "A Survey of Efficient Representations for Independent
  Unit Vectors" (2014)
- Fabian Giesen "Simple lossless index buffer compression" (2013)
- Conor Stokes "Vertex Cache Optimised Index Buffer Compression" (2014)

### Added — Morphology (SDF offset + tolerance fit check for 3-D-print clearance)

- **`morphology` module** (~300 LOC): SDF morphological operations for CAD tolerance / print-clearance workflows
  - `eval_offset(node, point, radius)`: canonical signed offset (exact for `A ⊕ B_r` dilate when `r > 0`, `A ⊖ B_r` erode when `r < 0`)
  - `eval_offset_batch` / `eval_offset_batch_parallel`: batch variants matching the existing `shell` module API surface
  - `tolerance_fits(inner, outer, tolerance, samples, half_extent)`: sample-based test that `inner ⊂ outer ⊕ B_tolerance`
  - `tolerance_max_violation(...)`: worst-case penetration depth (ALICE-Bamboo safety validator uses this for auto-adjusting clearance)
  - Tests: 10 unit (offset scalar/batch/parallel + tolerance-fits accept/reject + violation reporting + panic paths); library total 1311 → 1321 passing
  - Note: set-theoretic `open` / `close` compositions do not reduce to closed-form SDF on arbitrary shapes; flagged as future work in module docs

### Fixed

- **Fuzz-found DoS in `load_asdf`** (`src/io/asdf.rs`): valid ASDF magic + malformed body triggered a bincode 2 `decode_from_slice` `Vec` capacity-overflow panic (attacker-controlled `.asdf` could abort the process). Fixed by `bincode::config::legacy().with_limit::<256 MB>()` allocation cap + panic → `Err(IoError::Serialization)` graceful conversion. Wire format compat preserved (encode side bit-exact) Regression test `test_malformed_body_no_panic` uses the exact fuzz artifact
- **`cargo fmt` regression** (`src/python/*.rs` × 4 sites): `Python::detach(|| ...)` single-line collapse was missed in the pyo3 `0.23 → 0.29` migration; applied and CI restored
- **CI `stub-guard` regex false-positive**: trait default methods with `panic!("... not implemented by this backend")` were being flagged as unshipped stubs; regex tightened to `panic!\([^)]*STUB` (uppercase-only), `todo!` / `unimplemented!` still detected

### Changed — CI hardening

- **`actions/checkout` `@v4 → @v5`** across all workflows (Node.js 20 deprecation), 20+ sites
- **`security-audit.yml` — 2 new informational jobs**: `coverage` (`cargo-llvm-cov`) and `semver-checks` (`cargo-semver-checks`) Semver-checks runs `continue-on-error: true` because 1.8.0 physics/font restoration is a planned major-bump event
- **`security-audit` path filter expanded**: `.github/actions/**` and sibling crate `Cargo.toml` under `examples/*/` and `bindings/**/` now trigger the workflow
- **`alice-stubs` action Cargo.toml template**: `license = "MIT OR Apache-2.0"` added so `cargo-deny` licenses check passes for CI-generated bridge stub crates (stubs are ephemeral, not shipped)
- **`deny.toml`**: `[[licenses.exceptions]]` for `alice-physics` (AGPL-3.0, internal sibling crate) added to bypass mechanical SPDX rejection under `--all-features`; redundant empty `exceptions = []` removed
- **`machete` CI job**: `alice-stubs` step wired for path-dep resolution + `[package.metadata.cargo-machete].ignored` added to 3 Cargo.toml files (`alice-sdf` / `alice-sdf-wasm` / `alice-sdf-bevy`) to suppress false positives for feature-gated planned deps
- **`cargo-fuzz` scaffold + Fuzz workflow** (`.github/workflows/fuzz.yml`) — 3 fuzz targets (`fuzz_sdf_eval` / `fuzz_asdf_decode` / `fuzz_bincode_roundtrip`), nightly toolchain override, matrix parallel, daily `03:00 UTC` schedule, `workflow_dispatch` with `duration_seconds` input Local 5-second smoke: 609k / 52k / 524k executions, 0 crashes each Day-1 real DoS bug catch (see Fixed above) validated the ROI

## [v1.7.4] - 2026-07-23

_Prepared but never tagged / published; the trim plus subsequent 1.7.5 / 1.7.6 (internal) hardening were folded into v1.7.7 (2026-09-12) Preserved below for historical accuracy of the initial trim plan_


### Removed (temporary, restoration scheduled in 1.8.0)

- **5 optional path deps + associated features**: `alice-codec`,
  `alice-physics`, `libasp` (ALICE-Streaming-Protocol), `alice-cache`,
  `alice-font` were removed from `[dependencies]`, and the matching
  features `codec` / `physics` / `asp` / `sdf-cache` / `font` from
  `[features]`, so the crate can be published to crates.io without
  waiting on the transitive dep chain (15+ crates deep). The
  corresponding `src/*_bridge.rs` modules are unchanged and remain
  `#[cfg(feature = "...")]`-gated — they simply never activate on
  crates.io 1.7.4. Users who need the bridges keep using `path`/`git`
  deps against the sibling repos as before.

### Scheduled restoration (1.8.0)

Once `alice-crypto` / `alice-analytics` / `alice-ml` / `alice-db` /
`alice-cache` / `alice-codec` / `alice-physics` / `libasp` /
`alice-font` (and their own transitive deps) reach crates.io, 1.8.0
will restore the 5 features and dep entries with `version =` pins so
`cargo add alice-sdf --features physics` starts working on
downstream consumers.

### Fixed

- Keyword `signed-distance-function` (24 chars) → `distance-field`
  (14 chars) to satisfy the crates.io 20-char limit.
- Description expanded to note the temporary bridge removal.

## [v1.7.3] - 2026-07-04

### Changed

- **`wgpu` dependency: 23 → 24** — GPU features (`gpu`, `volume`, `gpu-mesh`) の内部 wgpu を major bump。API 表面は不変、`Instance::new()` が `wgpu::InstanceDescriptor` を値渡しから参照渡しに変わったため内部 5 箇所 (`src/mesh/gpu_marching_cubes.rs` / `src/compiled/wgsl/gpu_eval.rs`) で `Instance::new(&desc)` に変更。ALICE-TRT v0.8.0 と wgpu version を揃えて **単一 `GpuDevice` を alice-sdf + alice-trt 間で共有可能** に (下流 crate が両方使う場合の VRAM 節約 + wgpu type mismatch 解消)
- **README** — Engine integrations 列挙を `Unreal Engine 5 / 6` に更新 (英語/日本語)

### Added

- **Unreal Engine 6.0 (UE6) support** — `unreal-plugin/AliceSDF.uplugin` の `EngineVersion` を `6.0.0` に bump (UE6-main `f602d4b` time point)。UE5.5+ で導入された最新 RHI API (= `FRHIBatchedShaderParameters` / `FRHIBufferCreateDesc::CreateVertex/CreateIndex` / 4 引数 `SubscribeToPostProcessingPass` / `DispatchComputeShader` / `IMPLEMENT_GLOBAL_SHADER` / `LAYOUT_FIELD` / `FSceneViewExtensionBase` / `GScreenRectangleVertexBuffer` 等) が UE6 にも残存、`UE_DEPRECATED(6.x)` 0 件確認、Build.cs / `.cpp` / `.h` / `.usf` 改変ゼロで論理互換。実機 UE6 Editor build 検証は別途実施推奨

### Backwards compatibility

- Public API 変更なし
- **注**: `--features gpu` (または `volume` / `gpu-mesh`) を有効化する下流 crate は自身の `wgpu` を 24 に揃える必要あり (同 major でないと `wgpu::Device` / `wgpu::Buffer` の型が別種扱い)。ALICE-Metaverse など path dep で追従する crate は自動同期

## [v1.7.2] - 2026-06-08

### Added

- **core clippy-strict CI** — `clippy` job を informational から `-D warnings` 化 (no-default-features + glsl/hlsl/gpu の 2 matrix)。新 lint 混入を即 CI fail で発見
- **Pre-built wheel CI** (`.github/workflows/release-wheels.yml`) — tag push (`v*`) で linux-x86_64 / linux-aarch64 / macos-arm64 / macos-x86_64 / windows-x86_64 の wheel を maturin で abi3-py310 ビルドして Release に attach。1 wheel で Python 3.10–3.13 をカバー
- **REST server smoke test** CI job — `/version` / `/eval` / `/op` / `/mesh` / `/splat` / `/vox` の全 endpoint を curl で叩く
- **WASM build** CI job — `cargo build --target wasm32-unknown-unknown --features wasm` で artifact 生成検証
- **Three.js TypeScript type-check** CI job — `tsc --noEmit` で TypeScript 健全性確認
- **Mobile sample compile** CI job (macOS runner) — iOS は xcodebuild build-for-testing、Android は `gradlew assembleDebug` でリグレッション検出
- **visionOS XCFramework support** — `mobile/packaging/ios/build-xcframework.sh --with-visionos` で `aarch64-apple-visionos` / `aarch64-apple-visionos-sim` slice を追加 (nightly + `-Z build-std`)
- **REST server hardening**:
  - `Authorization: Bearer <ALICE_SDF_TOKEN>` middleware (env が空でなければ全 endpoint で必須化、`/` `/version` は除外)
  - `tower_governor` レート制限 (per-IP、デフォルト 20 RPS / burst 60、`ALICE_SDF_RPS` / `ALICE_SDF_BURST` で上書き可能)
  - `RequestBodyLimitLayer` で 1 MiB JSON body 上限
- **`docs/USAGE.md` / `docs/USAGE_JP.md`** — README から詳細セクション 1675 行を移動
- **`docs/PUBLISH.md`** — crates.io 配布戦略の現状とロードマップを明文化

### Changed

- **STEP / IGES README claim 是正** (`README.md` / `README_JP.md`) — 「Fusion 360 / SolidWorks / OnShape / Rhino / AutoCAD / FreeCAD 互換」を撤回。実態は `POLY_LOOP` + `FACE_OUTER_BOUND` の faceted mesh / Entity 134+136 FEM mesh で、`MANIFOLD_SOLID_BREP` を要求する CAD ツールでは開けない可能性がある旨を明記
- **REST server resolution / size 検証** — 旧 silent `clamp(8, 192)` を `400 Bad Request` に変更 (out-of-range を明示的にエラー返却)
- **README 分割**: 2585 → 913 行 (35%)、JP も同様
- `pyproject.toml`: `requires-python = ">=3.9"` → `">=3.10"` (abi3-py310 と整合)
- `pyproject.toml`: project version 0.1.0 → 1.7.2 (Cargo.toml と同期)

### Fixed

- `src/python/compiled.rs`: 未使用の `source_node` field 削除 (`dead_code` warning 除去)
- `src/io/iges.rs`: `format!()` を str literal に置換 (clippy `useless_format`)
- `src/io/vox.rs`: `cfg.size.min(256).max(1)` → `cfg.size.clamp(1, 256)` (clippy `manual_clamp`)

### Compatibility

- Mobile: iOS / Android **+ visionOS** (XCFramework スクリプトに追加)
- Unreal Engine: 5.7.0 〜 5.7.4 / 5.8.0-preview-1 (変更なし)

## [v1.7.1] - 2026-06-08

### Added

- **REST server endpoint 拡張** (`server/`) — `POST /mesh` (Marching Cubes vertices+normals+indices)、`POST /splat` (3D Gaussian Splats、`format=bytes` で base64 32-byte stream)、`POST /vox` (voxel 配列) を追加。`/version` が全 endpoint を列挙
- **OpenXR `SceneFrame` / `SphereBeacon` / `RayHit` API** (`bindings/openxr/`) — フレーム 1 回分のシーン状態を builder style で組み立て、head/left/right の raycast と手メッシュ→beacon 最小距離をワンメソッドで取得
- **OpenXR `examples/quest_demo.rs`** — Meta Quest 風の 60-frame loop 完全実装サンプル
- **visionOS `makeSDFMeshEntity` / `makeBlobEntity`** — 任意 SDF closure を voxel-fill で評価し RealityKit `ModelEntity` 化 / 2 球 smooth-union を Rust `AliceSDFFramework` 直呼出で blob 生成
- **visionOS `AliceSDFFramework` 統合** — Swift 側 SDF 計算を Rust UniFFI コアにルーティング (`sdfSphere` / `opSmoothUnion` / `sphereBatch` / `aliceSdfVersion`)、`canImport(AliceSDFFramework)` でフォールバック実装も保持

### Changed

- **STEP / IGES export を Marching Cubes 化** (`src/io/step.rs` / `src/io/iges.rs`) — 旧 naive voxel quads を `mesh::sdf_to_mesh` (実 MC アルゴリズム) に置換。res=16 で <100 verts → 数千 verts の品質向上
- **PyO3 を `abi3-py310` に固定** — Python 3.10 / 3.11 / 3.12 / 3.13 を 1 つの `.so` でサポートし、再ビルド不要に
- **CHANGELOG split**: v0.1.0 – v1.3.0 を `CHANGELOG-history.md` に分離 (本ファイルの肥大化対策)
- **CI `clippy-strict` トリガ拡張**: `paths-filter` で `code` (core src/**) 変更時も mobile wrapper の strict clippy を実行 (uniffi-wrapper は alice-sdf core を path dep として再 clippy するため、core の変更が見落とされる設計ミスを修正)
- **CI mobile job**: `cargo test --tests` (debug プロファイル) を追加し、12 公開 wrapper 関数を 26 統合テストで網羅
- README (英日) の Python 節に abi3 / pre-built wheel 説明を追加

### Fixed

- `src/io/vdb.rs`: `VdbError::Io` / `VdbError::InvalidBounds` の missing variant docs (clippy strict 対応)

### Quality

- **Core**: 1,093 tests passing (+10 vs v1.7.0 — STEP/IGES 各 +3 quality tests + Bevy +7 + OpenXR +8 + mobile +22 + server +4)
- **OpenXR**: 4 → 12 tests
- **Bevy**: 4 → 11 tests (normals 単位長 / vertex bounds / annulus / cap planes / plugin build)
- **mobile/uniffi-wrapper**: 4 unit + **26 integration tests** (全 12 公開関数を網羅)
- **server**: 0 → 4 tests
- 全 clippy-strict (`-D warnings`) pass: openxr / mobile / bevy

## [v1.7.0] - 2026-06-06

### Added

#### 3D / Modern rendering

- **3D Gaussian Splatting I/O** (`src/io/splat.rs`) — Inria 3DGS 互換 `.splat` バイナリ (32 bytes/splat: pos + scale + RGBA + compressed quat) の読書き、`sdf_to_splats()` で SDF 表面近傍を Gaussian Splat 化、4 tests
- **MagicaVoxel I/O** (`src/io/vox.rs`) — `.vox` v150 RIFF (SIZE + XYZI chunks) の読書き、`sdf_to_vox()` で SDF を voxelize、4 tests
- **STEP AP203 export** (`src/io/step.rs`) — ISO 10303-21 ASCII Faceted BREP、Fusion 360 / SolidWorks / OnShape / Rhino / FreeCAD 互換、2 tests
- **IGES export** (`src/io/iges.rs`) — IGES ASCII Entity 134 (Node) + 136 (Finite Element) で三角形メッシュ表現、Rhino / AutoCAD 互換、2 tests

#### Web / Mobile / XR

- **WebXR raymarching helpers** (`src/wasm.rs` 拡張) — `raymarch_sphere` / `raymarch_two_spheres_smooth` / `sphere_batch_flat` で VR/AR コントローラ・ハンドメッシュ用 SDF クエリ
- **Three.js / React Three Fiber TypeScript wrapper** (`bindings/threejs/`) — `@alice-sdf/threejs` npm パッケージ、`AliceSDF` クラス + `createSliceTexture()` Three.js helper + `<AliceSDFSlicePlane>` R3F コンポーネント + WebXR 統合例
- **OpenXR native helpers** (`bindings/openxr/`) — `XrPose` 変換 + `raymarch_sphere` + ハンドメッシュバッチ評価、Meta Quest / PC VR / Apple Vision Pro 対応、3 tests
- **visionOS Swift Package** (`mobile/swift-package-visionos/`) — Apple Vision Pro 用 RealityKit ヘルパー (`makeSphereEntity` / `makeBoxEntity`)、`AliceSDFFramework` (XCFramework) を再利用

#### DCC ツール統合

- **Blender Add-on** (`bindings/blender/`) — Blender 4.0 / 4.2 LTS / 4.4+ プラグイン: `.asdf` Import operator + sphere/box/torus 生成 + N-panel UI
- **Houdini Python plugin** (`bindings/houdini/`) — Houdini 20.0 / 20.5 / 21+ 用 Python SOP body + 自動 install.sh (python3.10libs/3.11libs 検出)
- **Maya Python plugin** (`bindings/maya/`) — Autodesk Maya 2024 / 2025 / 2026+ 用 Python module + MFnMesh + `register_menu()`
- **Nuke Python plugin** (`bindings/nuke/`) — Foundry Nuke 15.x / 16.x 用 Python module + Volume export + Slice render
- **Cinema 4D Python plugin** (`bindings/cinema4d/`) — Maxon Cinema 4D 2024 / 2025 / 2026+ 用 Python module + PolygonObject 生成

#### Cloud / Server

- **REST API server** (`server/`) — `axum` 0.7 + `tokio` 1.40、`POST /eval` (primitive 評価) + `POST /op` (operation) 公開、`alicelaw.net/sdf-metaverse` バックエンド向け

### Changed

- README (英日) に Web/VFX/Bevy/Splat/Vox/Blender/Houdini/Maya/Nuke/Cinema 4D/Three.js セクション追加
- DCC ツールの対応バージョンを各 README で **後方互換維持 + 新バージョン明示** (Maya 2024-2026、Houdini 20.0/20.5/21、Nuke 15.x/16.x、Blender 4.0/4.2/4.4)
- `AliceSDF.uplugin`: VersionName 1.6.0 → 1.7.0、Version 3 → 4

### Fixed

- `src/io/vox.rs` / `src/io/iges.rs`: pub struct field の missing docs (clippy strict 対応)
- `src/io/iges.rs`: unused `mut` / 使われない変数を削除
- `src/eval/mod.rs`: `43758.5453` の f32 過剰精度を `43758.547` に修正 (clippy strict `excessive_precision` 対応)

## [v1.6.0] - 2026-06-06

### Added

- **`wasm` feature** — WebAssembly bindings (browser): wasm-bindgen + js-sys。`sdf_sphere` / `sdf_box` / `sdf_torus_w` / `sdf_cylinder_w` / `sdf_plane_w` / 6 op + `render_sphere_slice_rgba` を JavaScript から呼び出し可能。`cargo build --target wasm32-unknown-unknown --features wasm` で動作
- **`openvdb` feature** — OpenVDB Float Grid I/O (Houdini / Maya / Nuke 等の VFX/DCC ツール連携): `bake_dense_grid()` / `bake_to_vdb()` / `load_dense_grid_from_vdb()`。vdb-rs 0.6 ベース。`io::vdb` モジュール、4 tests
- **Bevy plugin** (`bindings/bevy/alice-sdf-bevy/`) — Bevy 0.18 用 ECS 統合: `AliceSdfPlugin` + `SdfShape` Component (Sphere/Box/Torus/Cylinder)、Mesh 自動生成 system、`examples/sphere_demo.rs`、4 tests
- **CI matrix 拡張**: `wasm` / `openvdb` / `bevy` の 3 ジョブ追加、`physics` strict 化 (continue-on-error 削除 + 実 ALICE-Physics clone + 1088 tests カバー)

### Changed

- README (英日) に "Web (WebAssembly) / VFX (OpenVDB) / Bevy エンジン" セクション追加
- `AliceSDF.uplugin`: VersionName 1.5.0 → 1.6.0、Version 2 → 3

### Quality

- 全 CI matrix green: macOS ARM64 / Linux x86_64 / Windows x86_64 + Mobile + Physics strict + wasm + openvdb + bevy + clippy + clippy-strict + fmt
- 全 strict job pass (continue-on-error なし)

## [v1.5.0] - 2026-06-06

### Added

- **Mobile SDK (iOS / Android)** — `mobile/` 配下に [UniFFI](https://mozilla.github.io/uniffi-rs/) ベースの Swift / Kotlin 公開 SDK
  - `mobile/uniffi-wrapper/` — UDL 定義 + Rust ラッパークレート (`sdfSphere` / `sdfBox` / `sdfTorus` / `sdfCylinder` / `sdfPlane` / `sdfRoundedBox` + 6 op + `sphereBatch` + version)
  - `mobile/packaging/ios/build-xcframework.sh` — `AliceSDF.xcframework` (device 44MB + sim fat 88MB) 自動生成
  - `mobile/packaging/android/build-aar.sh` — 4 ABI `libuniffi_alice_sdf.so` (250-400KB) + Kotlin bindings 自動生成
  - `mobile/swift-package/Package.swift` — SwiftPM パッケージ (binaryTarget + Swift bindings 2層)
  - `mobile/samples/ios-swiftui/` — SwiftUI サンプルアプリ (xcodegen + Bridging Header 方式)
  - `mobile/samples/android-compose/` — Jetpack Compose サンプルアプリ (AGP 8.5.2 + Kotlin 2.0)
  - 実機検証: iPhone 17 Pro Simulator (iOS 26.0) + Pixel 6 Emulator (Android 14 / API 34) で iOS と Android 数値完全一致 (sphere d=0.2806, smooth union=0.2056)
- **Rendering metaverse features** — RenderConfig に分光レンダリング / 破壊 / VFX / マイクロ法線 / インテリアマッピング / dual SDF 還元
- **`WgslShader::transpile_material()`** — WithMaterial サブツリーからマテリアル評価関数を WGSL 生成
- **Terrain primitive** — 地形プリミティブ + フルレンダリングパイプライン
- **`examples/sword.lol`** — LOL DSL で記述した剣のサンプル
- **Unreal Engine 5.8 互換性確認** — `AliceSDF.uplugin` に `"EngineVersion": "5.7.0"` 明示、UE 5.7.0 〜 5.7.4 stable + 5.8.0-preview-1 で改修不要を実証 (Shader Parameter API: `FRHIBatchedShaderParameters` + `SetBatchedShaderParameters` + `FRHIBufferCreateDesc::CreateStructured` + `FRHIViewDesc::CreateBufferSRV/UAV`)
- **README リンク**: ALICE SDF Metaverse demo (https://alicelaw.net/sdf-metaverse) + alicelaw.net repo を Related Projects に追加 (英日)

### Changed

- **CI/CD 大規模強化**:
  - `concurrency: cancel-in-progress` で連続 push 時の前 run 自動 cancel
  - `dorny/paths-filter@v3` で README/docs only push の full CI skip
  - `.github/actions/alice-stubs` composite action で dep stub 生成を DRY 化 (60行 × 2 jobs)
  - `mobile` job 新規: iOS 3 target + Android 4 ABI cross-compile + Swift/Kotlin bindings 生成検証 + gpu (Metal) feature ビルド
  - `clippy-strict` job: mobile/uniffi-wrapper のみ `RUSTFLAGS="-Dwarnings"` 厳格
  - `nick-fields/retry@v3`: cargo build 3 リトライ (HTTP/2 framing layer 一過性失敗対策)
  - `CARGO_NET_RETRY=5` + `CARGO_HTTP_MULTIPLEXING=false` env
  - `fmt` job 拡張: core + mobile/uniffi-wrapper 両方
- **Author email**: `Moroya Sakamoto <sakamoro@alicelaw.net>` に統一 (Cargo.toml authors)

### Fixed

- **`optimize.rs`**: 4 パスを値渡し化、未最適化ノードの deep clone 除去 (perf)
- **BVH**: `split_off` 化、mipchain clone 除去、abm `read_to_end` 事前確保 (perf)
- **`check_min_tests`**: 算術エラー修正、cargo 失敗時の安全な skip
- **`ecosystem-tests` schedule**: 削除 (CI では兄弟クレート不在で動作不可)
- **`transpile_material`** ヘルパー重複定義の排除
- **cargo fmt** 差分修正 (CI rustfmt 互換)

### Quality

- **1,379 tests passing** (src/ 1,375 + mobile/uniffi-wrapper 4), 0 failed (+205 from v1.3.0)
- 0 clippy pedantic+nursery warnings (core)
- 0 clippy `-D warnings` (mobile wrapper、strict mode)
- 0 fmt diffs (core + mobile)
- CI matrix: macOS ARM64 + Linux x86_64 + Windows x86_64 + macOS Mobile cross-compile

### Compatibility

| Platform | Status |
|----------|--------|
| Linux x86_64 / aarch64 | 🟢 |
| macOS Apple Silicon / Intel | 🟢 |
| Windows x86_64 | 🟢 |
| **iOS aarch64 / sim** | 🟢 v1.5.0 新規 |
| **Android arm64-v8a / armv7 / x86_64 / x86** | 🟢 v1.5.0 新規 |
| Unreal Engine 5.7.0 〜 5.7.4 (stable) | 🟢 |
| Unreal Engine 5.8.0-preview-1 | 🟢 改修不要見込み |
