# Star Fox (2026) `data.zip` tools

All tools run from the project root (the folder containing `tools/`) with a local venv: `.venv/bin/python -I tools/<script>.py ...`. Setup and the end-to-end workflow are in the top-level `README.md`.

## Extract
```
.venv/bin/python -I tools/extract.py <path to>/romfs/data.zip extracted
#   --filter SUBSTR   only extract paths containing SUBSTR
#   --list            only write the manifest
```
This writes the files under `extracted/data/...`, plus `extracted/_manifest.csv`, which lists every index key with its path, status, offset and size.
Files with no recovered name go to `extracted/_unnamed/<key>.<guessed ext>`.

## Archive format (engine "veclipse", `src/shared/core/fs/vfs.zip.c`)
* `data.zip` is a real ZIP64 file (`PK\3\4` local headers, a central directory and a ZIP64 EOCD), with a `VZIP` lookup index added at the front.
* Index: `"VZIP"`, `u32 count`, then `count` records of 40 bytes each:
  `u32 name_off, u32 unk(0x65ffffff), u64 data_offset, u64 csize, u64 usize, u32 compressed, u32 fnv1a32(name)`.
  The records are sorted by the last field so the engine can binary-search it. `name_off` points into a string pool at `12 + count*40`.
* The member names are hex keys: `'%lx' % fnv1a64(lowercase(path.lstrip('/')))`, e.g. `data/eclipse/...`.
* Data: if `compressed == 1`, the data is a sequence of `[u32 size][LZ4 block]` entries. Each block decodes to 64 KiB of output and can reference the previous block's output (a linked-block LZ4 dictionary). If `compressed == 0`, the data is stored raw.
* The index has about 49k more keys than the ZIP has members. Several keys can point to one blob: real deduplication (e.g. identical `.raw` mesh chunks), plus one opaque alias key for most assets (rule not recovered).

## How names were recovered
1. Path strings were harvested from every decompressed asset and from the decompressed `main` NSO. Each one was hashed with no suffix and with `.import` appended.
   * Source assets compile to `<path>.import` (VIPR binary or JSON).
   * GPU data goes in `<path>.<N>.nvn_gen2.raw`.
2. Wwise audio: the engine rewrites `GeneratedSoundBanks/Windows` to `GeneratedSoundBanks/Switch2`.
   * Banks: `data/eclipse/audio/eclipse/generatedsoundbanks/switch2/<bankname>.bnk`.
   * Localized banks: `switch2/<lang>/vo.bnk`.
   * Media: `switch2/media/[<lang>/]<sourceid>.wem`, where the IDs come from bank HIRC/DIDX.
   * Languages: english(us), japanese(jp), french(fr), french(ca), german(de), spanish(es), spanish(419), italian(it), korean(kr), chinese(cn), chinese(tw), portuguese(br), dutch(nl).
3. `names.json` (key → path) is the result. To add more names, compute `key(path)` with `resolve.py` and add the matches.

## Files
* `vzip.py`: archive reader.
* `resolve.py` / `fastfnv.py`: hashing.
* `extract.py`: extractor.
* `sg_defaults.py`: a shader graph's compiled-in default uniforms and textures (used by `model_export.py`).
* `check_outputs.py`: checks every exported file (see the end of this file).

## Audio (Wwise 2024-era, bank v154)
* `wwise.py`: bank parser (DIDX/DATA embedded media, HIRC objects).
* `audio_map.py extracted audio_wem/embedded audio_plan.csv`: extracts the embedded `.wem` files and walks event → Play action → containers/tracks → sources.
  * Event names are recovered by FNV-1/32 hashing identifiers taken from `eclipse.wproj.import`, with optional `play_`/`stop_` prefixes. This names all 4,357 events.
  * Add extra name candidates in `tools/wwise_names.txt`, separated by whitespace.
  * Voice lines: `data/eclipse/locs/*.locs_strings` (JSON) holds one entry per line, whose `id` is the voice event name (`A6010` = `a6010`). It gives the speaker (`vo.speaker` attribute) and the text per language (`k_language_xx` / `k_country_yy`; the entry without a language is US English). When a source plays from several events, the first one with an entry in that language's own bank is used. Sources can be shared between languages while playing for different events in each: the English recording of `ME910A` is also stored in every other language, where it plays only for `ME910`, which has no text. 1,697 of 1,766 voice events have one; the rest are grunts, shouts and some multiplayer lines.
* `audio_convert.py audio_plan.csv audio_out --vgmstream bin/vgmstream/vgmstream-cli`: converts with vgmstream, then ffmpeg FLAC (level 8).
  * Tags: title (event, or line ID for voice lines), album (bank), WWISE_SOURCE_ID / WWISE_EVENTS / WWISE_BANKS, language, LOOPSTART/LOOPLENGTH for looping sounds, and ARTIST (speaker) / LYRICS (subtitle text) for voice lines.
  * `--retag` rewrites the tags of existing files by stream copy, without decoding again.
  * The output contains the full sample with loop points ignored (`-i`).
  * Layout: `audio_out/<bank>/<event>__<id>.flac`, `audio_out/vo/<lang>/<Speaker> - <LINE_ID>.flac` (plus `_lines.csv`), `audio_out/_unreferenced/`. Voice lines without a dialogue entry stay `<event>__<id>.flac`.
* Codecs: Wwise Opus (0x3041), Wwise Vorbis (0xFFFF), PTADPCM (0x8311). All need vgmstream.
* Bank copies of streamed sounds are only prefetch heads, so `audio_map.py` drops them (5,252) and keeps the full streamed file.
* Music tracks (HIRC type 11, v154): `u32 numSources` at offset 0, followed by 14-byte source entries.
* Requires `vgmstream-cli` (passed with `--vgmstream`) and FFmpeg; see the top-level `README.md` for where to get them.
* Output: `audio_out/` holds 28,655 FLACs (7.0 GB); `audio_plan.csv` (written by `audio_map.py`) maps each file to its source ID, events and banks.
* Music linking happens in two passes:
  * A strict child-list walk decides names and folders (27,670 sources).
  * A second pass follows music-container references outside the child list (transition rules, decision-tree playlists). It only labels sources the strict walk can't reach: 65 music tracks, marked `link=transition` in `audio_plan.csv`.
* Re-running after `audio_map.py` changes: `audio_convert.py ... --prune`. Only new paths are converted, then any `.flac` the plan no longer lists is deleted.

## Music sequencing (`music_order.py extracted audio_plan.csv audio_out`)
* Within a level: event → Play → MusicSwitch decision tree.
  * Entries are 12 bytes (`key, node, weight, prob`), and key 0 is the default branch.
  * States are ordered by `music_stage_NN`.
  * Each state leads to a MusicRanSeq playlist tree, which ends its payload: `u32 count` + 30-byte items (`seg, itemID, nChildren, rsType, loop i16, …`). Loop 0 means forever.
  * Playlist segments lead to tracks. Several tracks in one segment are stems that play together.
* Levels and routes come from `data/eclipse/levels/global.level`: the `path_definition` components (`next_map`, `path_id`) and the map definitions (`wwise_map_state`). There are 25 routes from Corneria.
* Output in `audio_out/_playlists/`:
  * `levels/NN_<level>.m3u`
  * `routes/NN_<easy|hard>-ending__<route>.m3u` (prologue → levels with `mu_mb_*` briefings → Venom cinematic → ending → credits)
  * `levels_structure.txt`

## Models (`model_export.py extracted models_out`)
* Writes glTF 2.0 binaries: `models_out/<path>.gr2.glb` / `.fbx.glb`, one per `_vrender_model_t` import.
  * Imports whose root is an animation, timeline or physics mesh are skipped (9,725 files).
  * `--lods` adds every LOD as its own mesh (default: LOD0 only), `--filter SUBSTR`, `--list FILE` (output paths relative to out), `-j N`, `--force`.
  * Cinematic LOD (`cinematic_lod`): when the top LOD level holds more than 1.5× the vertices of the lowest, it is the cinematic version the engine forces in cutscenes (`force_lod_cinematic`; every Arwing, the Great Fox parts). It is also written as `<name>.cin.glb`, which `cinematic_export.py` prefers over `<name>.glb`.
  * Before running, build `work/guid_index.json` with `guid_index.py extracted work/guid_index.json` (GUID → asset path).
* Texture roles (`pick_tex`, shared with `level_export.py`): binding names from `ROLE_NAMES` in priority order, except that generic names (`_texture`, `_texture_NN`) are classified by the file suffix (`_a`/`_bc`/`_d` colour, `_n` normal, `_rmao`, `_e`): e.g. `venom2_unique_blend` binds `_rmao` as `_texture` and the colour map as `_texture_01`. Before this, 98 models had RMAO as colour (magenta) or no normal/RMAO.
  * Never colour: terrain blend masks (`*_blend*`), splat maps (`_spt`, `_splat`) and engine colour fills (`/data/game/textures/red.png` etc.). Before this, Fichina's ground rendered red (22 models).
  * Layered terrain shaders without a layer 01 take the lowest `_BC_NN` / `_N_NN` / `_RMAO_NN` present; `_BaseColor_Channel_NN` / `_BaseNormal_Channel_NN` count as numbered layers. Splat terrain whose channel-01 albedo is compiled into the graph (Katina's ground plane, the Corneria grounds) takes the albedo next to `_RMAO_Channel_01`.
* Cloud cards (`cloudcard`, `cloudcard_cheap`, `cloudcard_02` shader graphs, 21 materials): the colour (`_Diffuse`, RGB) and the opacity (`_Mask`, greyscale, named `*_a.png`) are separate textures; the mask x the `opacity` uniform is baked into the alpha of a derived `<diffuse>.<mask>_masked.png` (`special_material`). The other cloudcard graphs bind a single RGBA texture.
* Water (`water_far*` shaders, `special_material`, shared with `level_export.py`): baseColor = `WaterColor_Sediment`, roughness = `RoughnessMinimum`, ocean normals. The game adds sky reflections and highlights, which a viewer's environment lighting stands in for.

### Container: VIPR / GARD "vbin-2" (`vbin.py`, generic, driven by the reflection DB)
* `data/game/types.c.import` is the engine's full reflection database (vjson). It has 8,918 types: structs with field names, bit offsets and types, plus enums, vectors and typedefs.
  * A type's hash is `fnv1a64('_<type name>')`.
  * Type GUIDs are `00000001-0000-0000-<hash>`, printed with a word shuffle (`typedb.g2h`).
  * Builtin kinds are the hashes of `k_type_kind_*` names.
  * `typedb.py` loads and caches the database (`work/typedb.pkl`).
* File layout:
  1. `"VIPR"` and a manifest.
  2. A `GARD` block holding the vbin-2 header. At +0x28 is the rtti vector: entries are `{1, type hash}` or a 16-byte import GUID. At +0x40 is the export GUID vector.
  3. One `GARD` block per segment (`default`, `gpu-nvn-gen2`).
  4. `"GARDBYE!"`.
* Each segment's base is the byte after its `GARD`. Root objects are listed by a `void*` vector at segment+0x40.
* Tagged u64 values (the high 16 bits are the tag):

  | Tag | Meaning |
  |---|---|
  | `0x8fff` | Same-segment offset |
  | `0x9000+k` | Pointer into segment k |
  | `0xbfff` | rtti index: the vtable or an external object reference |
  | `0xcfff` | Index of a GPU blob |

  Vectors are `{ptr, n, -n, 0}` (24 bytes). A vstring is 32 bytes: `u32 len|flags`, then the characters inline, or a pointer at +8 if flag 0x40000000 is set.
* A 16-byte GUID prints as `u32le-u16le-u16le-<2 raw bytes>-u16le u32le`. The result matches the vjson GUID strings (verified).

### Render model `_vrender_model_t`
* `draw_calls[i]` is stored in GPU file `<model>.<i>.nvn_gen2.raw`, and `dc_source_lod_levels[i]` gives its LOD.
* `vertex_data_stream_offsets` give separate streams:
  * Indices: u16 or u32. Decide from the stream size, because the `index_type` enum isn't reliable.
  * P: snorm16×4. Position = xyz × `quantization_scale` + `quantization_offset`. w is the tangent handedness, and glTF w = −w.
  * C: rgba8. Exported as the custom attribute `_COLOR` (it looks like mask/AO data, not display colour).
  * T: snorm16×4. Two UV sets, each = uv × `uv_quantization_scale` + `uv_quantization_offset`. V is already top-down (glTF convention).
  * N: half4. Octahedral normal in xy and octahedral tangent in zw, with values in [0,1].
  * S: u8×4 weights (sum 255), then u8×4 joint indices into the skeleton's bone array.
* Blendshapes (format `pctns_bpn`): each `dc.blendshapes[k].vertex_data_stream_offsets` holds a position delta (snorm16×4, same quantization including the offset) and the morphed octahedral normal/tangent (absolute). These are exported as glTF morph targets with `extras.targetNames`.
* `skeleton_data` is an embedded Granny 64-bit `granny_file_info` blob. Its pointers are unrelocated offsets into the blob. The skeleton has 164-byte bones: name, parent, local transform (flags, pos, quat xyzw, 3×3 scale/shear) and InverseWorld4x4. See `granny_skel.py`. The IBMs are written to glTF as stored.
* Materials:
  * Mesh slot names come from `material_slots`.
  * The real materials come from the `.model` assets that reference the mesh's export GUID (`material_overrides` per slot).
  * Each override points to a `.material_instance`, whose `texture_bindings` (`_albedo`, `_normals`, `_rmao`, …) are texture GUIDs, which resolve to `*.png.import`.
  * All of this goes into each glTF material's `extras`.
  * With `--textures textures_out`, materials also reference the exported PNGs by relative URI. Binding names vary by shader graph, so each glTF role takes the first matching name from a priority list:
    * base colour: `Albedo`, `BaseColor`, `Diffuse`, …
    * normal: `Normals`, …
    * emissive: `Emissive`, …
    * occlusion + metallicRoughness: an `*.orm.png` derived from the `RMAO` texture and cached next to it (glTF wants R = AO, G = roughness, B = metal).
  * Cull mode `none` makes the material `doubleSided`. Render type `blended` maps to `BLEND`, and `mask`/`cutout` to `MASK`.
  * Shader-specific inputs (for example fur `_fur_direction_map` / `_height_texture`) are left in `extras`.
  * `.model` overrides are matched to mesh slots by `name_hash`, falling back to name. The `.model` `slot` numbers can be stale; `sk_andrew` was shifted by one.
  * Unbound shader parameters fall back to the shader graph's default texture (`SG_DEFAULTS`). The fur-card graph defaults `_VAHAlpha` to `characters/shared/textures/t_chr_shared_fur_cards_var.png`.
  * Fur cards (`sg_chr_shared_furcard`, `sg_chr_fox_fur`, and also `sg_chr_shared_feather` (Falco) and `sg_boss_hair` (Andross), all four sharing an identical depth pre-pass):
    * UV0 samples the strand atlas (`_VAHAlpha`); UV1 samples the fur colour (`_BaseColor`).
    * Cutout (from the disassembly): with `a = VAH.a` and `c = AlphaClip` (default 0.5), compute `v = c<0.5 ? 2ac : 1−(2−2a)(1−c)` and keep the pixel if `v ≥ 0.5`. In glTF terms that's `alphaCutoff = 0.25/c` when c < 0.5, otherwise `1 − 0.25/(1−c)`.
    * Export: the base texture is a white `*.cutout.png` carrying the strand alpha on UV0, with `MASK`, double-sided. Card colour (`_BaseColor` sampled on UV1) is averaged per triangle and k-means-clustered into 12 colours. By default there are 24 colours, each applied as `baseColorFactor` on the shared white cutout. `--fur-baked-colors` instead uses 12 pre-tinted cutouts (`*.cutout.tint_rrggbb.png`) and constant fur roughness, for viewers that ignore factors. `extras.color_linear` keeps the exact colour.
    * Colour isn't stored in `COLOR_0`, because some viewers ignore vertex colour: macOS Preview/USDZ rendered every card white.
  * Untextured blended materials (lenses, visors) become clear glass: `Glass_Tint` (if present) at alpha 0.25, roughness 0.05.
  * Draw calls whose material has `render_type` `k_vrender_material_type_disabled` (`disabled.material_instance`, e.g. the eye covering in the comms models) are skipped: the engine never draws them.
  * Shader-graph defaults (`sg_defaults.py`, survey in `work/sg_defaults.json`): uniforms a material instance doesn't set fall back to the graph's compiled-in values (merged into `extras.uniforms`). Default *texture* bindings are applied only for the lens graphs; elsewhere they're recorded in `extras.default_textures` (most are black placeholders; the rest are scaled/masked by graph logic not yet ported).
  * Character lenses (`chr_lens_lit` / `chr_lens`, disassembled in work/nvdisasm/lens_0.sass, lensunlit_0.sass): mask texture R/G/B = projector/edge/lines. Colour `lerp(lerp(Color_Base, Color_Projector, R*Op_Projector), Color_Lines, B*Op_Lines)`, strength `(G*Op_Edge + Op_Base + B*Op_Lines) * scanline(uv*ScanlineScale) + R*Op_Projector`, output `colour*sat(S)` (premultiplied) over lit dark glass. Baked to emissive + base alpha (`lens_bake`), scanline scroll frozen at time 0.
* Shell fur (`fur_vertex_color*.shader_graph`, 27 material instances):
  * The fur draw call is N coincident copies of the skin, with the layer height `h` in vertex colour R (32 layers on Fox).
  * `shell_fur.py` is an exact port of the game's shaders, recovered by disassembly (see below).
  * Vertex: extrude by `h^shell_distance_attenuation × max(height.r, 0.005) × shell_length` along the normal.
  * Depth pre-pass fragment:
    1. `uv2 = uv + (dir.xy×2−1) × h^fur_direction_attenuation × fur_direction_multiplier`
    2. `cell = int((uv2.x + floor(uv2.y·s))·s)`, where s is `strand_density`
    3. Hugo Elias integer noise: `n = cell ^ (cell<<13)`, `rnd = ((n·(n²·15731+789221)+1376312589) & 0x7fffffff)/2³¹`
    4. `len = 1 + rnd·(H.r−1)`, `d = |fract(uv2·s)·2−1|`
    5. Keep the pixel if `h ≤ 0.01` or `(len−h)·H.g·thickness ≥ d`.
  * glTF mapping:
    * The test becomes `A ≥ h` with `A = len − d/(H.g·thickness)`, stored once as alpha in `<albedo>.fur_s<density>_t<thickness>.png` (4096², ≈5.5 texels per strand cell).
    * Each layer is its own primitive, with a MASK material and `alphaCutoff = h`. That's identical to the shader's test, up to 8-bit alpha (floor-quantized, so exact at layer heights).
    * The per-layer UV comb is applied exactly to each shell's own UV copy (`uv + δ` per vertex). An earlier version shifted the geometry instead, which pushed fur out through clothing.
  * Shell materials have `metallicFactor` 0 (the colour pass has no metal term; the inherited body ORM otherwise caused glints at grazing angles). With `--fur-baked-colors` the ORM texture is dropped instead: roughness 0.85, metal 0.
  * Per-layer fake AO from the colour pass is applied: `baseColorFactor = min(1, h^occlusion_attenuation + occlusion_bias)`.
  * Not reproduced: the rim light, and the bind-pose extrusion runs before skinning rather than after.
  * `--no-fur` keeps the raw coincident layers.
* Uniforms:
  * Defaults come from the shader graph's `default_uniform_buffer_data` (value for GPU `c5[x]` is at blob offset x+0x10). Material instance `uniform_buffer_data` overrides them.
  * The GPU offsets were matched to names through the graph's `typeinfo` segment (CPU struct offset = GPU + 0x0c).
* Models are Z-up. The glTF root node rotates −90° about X. Units are as stored (Fox is about 17.4 units tall).

## Animations (`anim_export.py extracted models_out anims_out`)
* Sources: `*.anim.fbx.import` (5,881) and `*.anim.gr2.import` (688, mostly facial "navi" poses) hold one `_vanim_animation_t` each. Its `data` buffer is a 64-bit `granny_file_info` with unrelocated pointers, the same as model skeletons. `*.timeline.fbx.import` (cinematic object and camera paths) is a different type and isn't exported.
* `granny_anim.py` reads it: `file_info.Animations` (array at +0x78) → animation {name, duration, time step, oversampling, track groups} → track group {vector tracks, transform tracks (60 bytes: name, flags, orientation / position / scale-shear curves)}.
* Curves are variants {type definition*, object*}. The type definitions are embedded (44-byte member entries: type, name, reference type, array width), so curve objects are read by member name. All 18 formats occur:
  * Constants and identity: `DaIdentity`, `DaConstant32f`, `D3Constant32f`, `D4Constant32f`.
  * Float keys: `DaK32fC32f`, `DaKeyframes32f`, `D3I1K32fC32f`.
  * Quantised: `DaK16uC16u`/`DaK8uC8u` (per-component scale/offset), `D3K16uC16u`/`D3K8uC8u`, `D3I1K16uC16u`/`D3I1K8uC8u` (one value along a direction), `D9I1*`/`D9I3*` (uniform or per-axis scale). Knots are `k / OneOverKnotScale`; `OneOverKnotScaleTrunc` holds the top 16 bits of the float.
  * Quaternions `D4nK16uC15u`/`D4nK8uC7u`: smallest-three encoding. Each 3-word control holds the 3 smallest components plus 2 bits saying which component was dropped and a sign bit for it. `ScaleOffsetTableEntries` selects one of 16 scale/offset pairs per component (tables as in Norbyte's LSLib).
* Curves are B-splines (degree 2 in practice) with one knot per control. The full knot vector is `[K0] + K + [K(n-1)] × degree`, which makes the valid range exactly [K(degree-1), K(n-1)] = [~0, duration]. Constant tracks reproduce the model's bind pose exactly.
* Frame rate = 1 / (time step × oversampling): 30 fps for most, 60 for some.
* Blendshape animation: `blendshape_tracks` maps morph target names to Granny vector tracks (1-D curves, weights 0–1). They are written as glTF morph weights on every mesh with those target names.
* Matching to models: by bone names, then tie-breaks (see `anim_export.py`). Cinematic clips also contain the scene's group nodes above the skeleton (`VEHICLES > Vipers_Grp > viper12 > root`); tracks that are pure identity are ignored for matching. Tracks the model has no bone for are not exported. Across all exported clips: 6,392 lose nothing; 102 lose a fixed offset on a group node (e.g. a fish's place in its school), so the model plays at its own origin; 5 lose real motion (the Spyborg arm nodes in `l_arm_spyborg_head`, `r_arm_spyborg_head` and `r_arm_spyborg_out`, and eyelid bones missing from the matched model in `mission_01_granga_shot_02_fox_cin` and `mission_01_granga_defeat_shot_02c_falco_cin`). Copies of the model glb get the animation added; texture URIs are re-relativised. Scale/shear keeps only the scale diagonal, since glTF has no shear.
* Key times are sampled at the clip's rate and stored as float32; a key that rounds onto the previous one is dropped (a clip a hair longer than a whole number of frames would otherwise end on two equal keys, which glTF forbids).
* Clips in which no bone leaves the bind pose (38) get only the constant channels below, so they still play for their own length; scene extras `animation_still: true`.
* `boss_*_voice_*.anim` (16) animate only `amplitude_joint` / `frequency_joint`, the speech signal on `boss_spyborg_voice.fbx`, a helper rig whose only material is `disabled.material_instance`. model_export skips never-drawn models, so these clips have no model and are listed as unmatched.
* Every joint of the skin gets rotation, translation and scale channels. Bones that never leave the bind pose get a two-key constant, so no joint falls back to its node default in viewers that treat unanimated joints differently.
* Recentering: horizontal offset = frame-0 position of the lowest common ancestor of all skinned joints (the pelvis for characters, the root for props); vertical offset = how far the lowest skinned joint sits above or below its bind-pose height at frame 0. The offset is removed from the top-level node's translation channel (`T -= R·S·offset`, in that node's parent space) and written to scene extras as `animation_recentered_by`.
* macOS Preview converts glb to USD through Apple's copy of Adobe's USD-Fileformat-Plugins. `usdcat file.glb -o out.usda` reproduces that conversion, and the resulting UsdSkel data evaluates correctly; the stray fur Preview shows on Fox comes from its renderer. Splitting the meshes by vertex count, by joint count, or into one skeleton per mesh didn't remove the strays.

## Textures (`texture_export.py extracted textures_out`)
* Handles every `*.png|tga|jpg|hdr.import` (`_vrender_texture_t`): 8,780 textures, all 2D with one layer.
* Output: `textures_out/<path>.png`, or `.hdr` (Radiance) for float formats.
  * The source extension is dropped (`x.png.import` → `x.png`). When a non-PNG source collides with a `.png` source of the same name, it keeps its extension (`x.tga.png`).
  * 16-bit formats are written as 16-bit PNG.
* Options: `--mips` also writes `.mipN` files; plus `--filter`, `-j`, `--force`.
* `backend[8]` (`k_vrender_backend_nvn_gen2`) describes `.0.nvn_gen2.raw`:
  * the fields are `format`, `width`/`height`, `mip_levels` and `mip_offsets`;
  * `data_sizes` equals the raw size in every case;
  * `layout & 0xf` is log2 of the block height in GOBs.
* `.1.nvn_gen2.raw` is a small low-res streaming copy and isn't used.
* Tiling: NVIDIA block-linear, with 512-byte GOBs (64 B × 8 rows) and blocks 2^n GOBs tall. The standard per-mip shrink rule applies.
  * Within a GOB, Switch 2 orders its 16-byte sectors by the address bits `y0, y1, x16, y2, x32` (low → high). Tegra X1 uses `y0, x16, y1, y2, x32`; the Switch 2 order was found by brute force and checked visually.
* Formats:
  * BC1/BC3/BC4/BC5/BC7 decode through Pillow's `bcn` decoder.
  * r8, r16, rgba8, rgba16 unorm, rgba16f and r11g11b10f are handled too.
* `_vrender_packed_swizzle_t` (r/g/b/a → identity/zero/one/r/g/b/a) is applied; BC4 greyscale, for example, uses (r, r, r, 1).
* Alpha is dropped when the source had none or it's fully opaque. Images whose R, G and B are equal are written as L (greyscale).
* Data ordering: `rmao` is R = roughness, G = metal, B = AO. UVs are V-down, matching the image orientation directly (checked on Fox).

## Levels (`level_export.py extracted models_out textures_out levels_out`)
* `.level` is vjson: `segments[0].exported_objects[].entities[]`, each entity {name, guid, disabled?, components[], children[]}. Component vtables are either engine type hashes (`00000001-0000-0000-…`) or the GUID of a `.vscript` (look them up in `work/guid_index.json`).
* Transform: vtable `…4ceb-d2a532c085ba`, fields `position` / `rotation` (quaternion x, y, z, w) / `scale`. Omitted fields and components take the default (0, identity, 1); a quaternion with `w` omitted has w = √(1 − x² − y² − z²). Local matrix = T·R·S; children inherit. `inherit_mask` (281 uses) is ignored.
* Models: any component with a `_model` field (the engine model component `…2de7-15e06f1cd63c` and script components such as `model_material_overrides.vscript`). `_model` is a `.model` asset → `model` (mesh GUID) → the mesh's `.fbx.import` → `models_out/<path>.glb`. Optional `pivot_position` / `pivot_rotation` / `pivot_scale` place the mesh under the entity; `visible: false` hides it; `material_slot_overrides` [{slot_name, material_instance}] replace materials on top of the `.model`'s own `material_overrides`.
* Prefabs: `prefab.vscript` components instance another `.level` (`level` GUID) under the entity. `prefab_overrides` [{component: {guid, path_hash, debug_description}, field_name, value_storage}] patch fields of components inside the prefab. Values: `bool_value` (omitted = false), `int_value`, `float_value`, `vec3f_value` / `vec4f_value` (omitted axes = 0), `handle` (a GUID for `k_vm_type_ref`; omitted = none), `list_handle`. Overrides are matched by component GUID; outer prefabs win over inner ones. `path_hash` (which nested instance is meant) is ignored, so an override on one of two copies of the same nested prefab applies to both.
* Of 3,975 levels, 1,895 are used as prefabs by others. The 370 with a `.level.package` are the ones the game loads directly; minus the preload lists, 289 remain, 219 of them with models. No placed model is missing from `models_out`.
* Output: one glb per level; each distinct source glb's buffers, meshes and materials are copied once, and every placement copies its node tree (and skin, re-pointed at the copied joints). Engine space is Z-up with a single Y-up root node.

## Cinematics (`cinematic_export.py extracted models_out textures_out cinematics_out`)
* `*.cinematic` is vjson: `scenes[]`, each with `stage` (`level`: the stage level holding the set and every entity the scene drives; `stubs`) and a tree of `_vcinematic_track_t` (`display_name`, `entity_ref.guid`, optional `stub_id`, `children`, `clips`). Track trees are grouped by shot ("Shot_01 …"); the first level of the tree is used as the shot name.
* Bindings: `entity_ref.guid` is an entity of the stage level, or, with `stub_id`, an entity inside the level of the `cinematic_stub_prefab.vscript` component with that `stub_id` (e.g. Fox's Arwing). Disabled entities in the stage that a clip drives are enabled by the cinematic (props with `cinematic_visibility_control`); disabled applies to the whole subtree, and disabled entities nothing drives are left out (editor helpers such as a 1000x `cube.model` box around the camera, cubemap-probe debug spheres, the sun's orientation cylinder).
* Clip timing (`start_time_ns`, `crop_start_time_ns`, `duration_ns`): active over [start, start + duration − crop], source time = t − start + crop (checked against shot cuts: e.g. "Shot_01 - Trimmed 84 frames at head" has crop 1.4 s and ends where Shot_02 starts). After a clip, its last value holds; overlapping clips: the later start wins.
* Clip types: `_vcinematic_clip_animation_t` (`animation` → `.animation` → `src` = an `.anim.fbx.import`; bones relative to the entity's model, not recentred), `_vcinematic_clip_timeline_t` (`timeline.imported_data` = `*.timeline.fbx.import`, or `timeline.tracks` inline), `_make_visible_t`, `_subtitle_t` (`subtitle` = GUID of a `.locs_strings` entry, `hold_duration_ns`), `_sfx_event_t` (`component_name` = Wwise event), `_framerate_t` (`k_vcinematic_framerate_half`), `_script_event_t`, `_vfx_timeline_t`, `_credits_page_t`, `_unskippable_t`.
* Timelines (`_vtimeline_track_t`): `component_type` + `target_name` (+ `vector_element`) name a field; transform `position` / `scale` per axis and `rotation` (quaternion: `vec4f_value` in imported data, `vec4packed_value` inline) replace the entity's local transform; `camera.vscript vertical_fov` is in degrees; `model_material_overrides.vscript visible` (bool, constant keys) shows / hides the model. Inline keyframes omit default fields: time 0, value 0 / false, timing `k_timeline_timing_undefined` (= linear); an all-zero quaternion is identity. Timings: linear, cubic Bezier (Hermite with `tangent_in/out` in units per second; 121 weighted keys are treated as unweighted), constant, ease in / out / in-out (`ease_power`). Imported timelines are baked at 60 fps from Maya; 11,702 of the 15,978 story timeline clips are inline.
* Cameras: `camera.vscript` (`vertical_fov`, `near_plane`, `far_plane`) looks along the entity's −X with +Z up (the subject of every Corneria intro shot is on the camera entity's −X axis). Exported as a child node with rotation (0.5, 0.5, 0.5, 0.5) carrying the glTF camera; yfov is animated with `KHR_animation_pointer` (`/cameras/N/perspective/yfov`).
* Sampling: every scene is sampled at 30 fps plus a key 1 ms before every clip boundary (hard cuts), then each channel keeps only the keys needed for linear interpolation to stay within 0.001 units / 2e-5 (rotation) of the samples (about 9x smaller; the largest scene went from 493 MB to 192 MB).
* Multiplayer cinematics: the stage holds only the camera (`cinematic_stage_root`); positions are on the multiplayer map, named in the sidecar as `map_glb` from the cinematic's name (`mp_<map>_…` → `mp_map_<map>.level`).
* Sound cues: `audio_plan.csv` `events` → FLACs. Voice lines are also triggered as sound cues (event = line ID, played at the cue's time, which can differ from the subtitle's); their files are listed per language as `voice`, and players should use those rather than the subtitle's voice file; about a fifth have none: mixer events (mute / stop / lpf / fade), events not in any Switch 2 bank, events with no actions, Stop actions (e.g. `cin_corneria_intro_music`, action type 0x103) and music state changes (`mu_switch_stage_NN`).
* Music cues carry the Wwise track placement (`wwise.music_track_timing`): `play_at` and `trim` [begin, end] in seconds. File time f plays at cue time + f + `play_at`, and only the trimmed window is heard (the hard ending: `play_at` −1.625 s, begin 1.709 s = its entry cue). A briefing scene's music comes from the briefing controller prefab's `music_event` override (an index into `music_manager`'s music enum).
* Lights (`LIGHT_DEF`, `light_values`): `spot_light`, `point_light`, `area_light` and `sun_light` components → `KHR_lights_punctual`. Omitted fields take the vscript defaults in `LIGHT_DEF`. Colour × black-body colour of `temperature` (K, Helland's fit, luminance 1). The game's light loop (main.frag) divides `power` by π for spots and 4π for point and area lights; that is candela, × 1e4 for glTF (distances are centimetres, the falloff works in metres). Range = `bounding_radius`; cone angles are full angles (up to 250°) → half-angles. Area lights keep their cone. A sun's light travels along its entity rotation applied to `direction`; `intensity` is illuminance (π = white at 1.0). Timeline tracks on light fields (`LIGHT_ANIM`) animate through `KHR_animation_pointer`; `cast_shadows`, `volumetric_fog_strength` and `shadow_outer_angle` keys go to the light's extras (`shadow_outer_angle` / `shadow_inner_angle`: the shadow camera's cone, 0 = the light's own cone).
* Post-processing (`POST_COMPS`): the highest-priority enabled `fog`, `bloom`, `ambient_occlusion`, `color_grading`, `presentation_adjustments`, `shadow_settings`, `depth_of_field` and `camera_global_settings` components of the stage, as stored (omitted fields at the vscript default), → scene extras `post`. Timeline field tracks on them → `post_keys` {comp: {field: [[t, value or null = the stage's own value]]}}: a clip holds over duration + hold, keys are linear in clip time, later starts win. Enabled `cubemap_probe` components → `probes` [{ibl, priority, ...}].
* Sockets (`attach_sockets`): `socket_transform` entities follow a bone of a model in their parent's prefab every tick; their nodes are re-parented under that bone's node.
* Per-placement material uniform overrides (`level_export.uniform_overrides`, used by level and cinematic exports): a model component's `material_uniform_override_slot_names` / `_names` / `_values` (slot `""` = every slot) become a material variant. `Emissive_Scale` / `Emissive_Color` recompute the emissive factor (Emissive_Color × Emissive_Scale), and all overrides go to the material's `extras.uniform_overrides`. Ending B Part 3: the parked fighter in the opening shot has `Emissive_Scale` 0 (engines and lights off).
* Cinematic environment levels (`cin_env_levels`): script events `show_<key>_env` / `hide_<key>_env` (the `cin_env_visibility_*` script graphs) spawn and hide the levels `*_<key>_cin_env.level` next to the stage level, which the cinematic's own level holds as manually spawned sub-levels. Each one shown in the scene is added under a root node `cin_env:<level>`, visible from its show event to its next hide event (scale animation). Ending B Part 3: `ending_b_part3_cin_env` (mountains, tower, parked fighters outside the hangar door) for 0–7.23 s. A level that is only hidden is not added. These levels have no `.level.package`, so `level_export.py`'s default sweep skips them.
* Branches (`cond_ok`, `state_value`): tracks, clips and scenes carry `condition`s on game-state variables. Unset variables default to the best outcome: names ending `_is_alive`, `_is_present`, `_stealth_success`, `hits_achieved` are true, other booleans false, numbers 0. `--set VAR=VALUE` overrides; the sidecar's `branches` lists the values used.
* Environment destruction: cinematic script events fire small script graphs (`cin_destroy_environment`, `cinematic_tag_destroyer`, `<scene>_env_manager`) whose string tables read "<target>.vscript world.get_all_components … entity.destroy … <event>". They destroy every entity in the stage and mission map carrying a `<target>` component whose `destructible_tag` matches the firing component's. Sidecar `destroy` [{time, event, guids}]; destructions from earlier scenes of the same cinematic carry over at time 0. level_export writes each entity's GUID as node `extras.entity_guid` so these can be matched.
* Mission maps: a mission cinematic staged inside its mission's map names it in the sidecar (`map_glb`, a `levels_out` path, and `map_xform`).
* Music: the `cinematic_music_trigger` on the stage → music id → Wwise event via the global music manager (`music`, `source` = how it was found). A scene that starts after the music began in an earlier scene gets a music cue at a negative time.
* Fades: `ui_box` alpha timelines on the full-screen fade boxes only (`temp_fadeout`, `fadeout`, `fade_to_black`) → `screen_fade` [[t, alpha]]. Captions, chyrons, letterbox bars, logos and HUD panels also animate `ui_box` alpha and are ignored.
* Mix levels: `gain_db` {file: dB} = the static volume of the sound / music / voice plus its bus chain, for every file the sidecar references.

## Reflection probes (`ibl_export.py extracted ibl_out`)
* `*.ibl.import` is a `_vrender_stored_probe_t`: `texture` (BC7 unorm 2D array, linear layout like the atlases, 2 layers × 10 mips, 512²), `rgbm_exposure`, and `diffuse_coefficients` (6 RGB values: an ambient cube for +X, −X, +Y, −Y, +Z, −Z).
* Mapping (`ibl/cube_to_octahedral.comp` writes it, `main.frag` reads it): each layer is a hemisphere in a 45°-rotated hemi-octahedral square, layer 0 = +Z (up), layer 1 = −Z, horizon on the border pixels (texel i at i / (size − 1)). For a direction with s = |X| + |Y| + |Z|: x = 0.5 + (X − Y)/2s for Z ≥ 0, 0.5 + (Y − X)/2s for Z < 0; y = 0.5 + (X + Y)/2s. The axis order comes from the `TEX.LL ARRAY_2D` operands in `main.frag` ({layer, x}, {y, lod}), and was checked against the sun light direction of `env_corneria.level` (the probe's sun is within 13° of it; the mirrored mapping would put it on the opposite side).
* Mip m is prefiltered for roughness m/8 (`lod = roughness × 8`).
* Decode: c = rgb × a, radiance = c / (1 − max(c)) × scale, an inverse Reinhard on the largest channel. Fitting each probe's cosine-weighted radiance against its own ambient cube gives scale ≈ 1.1 × `rgbm_exposure` (median over 173 probes). The images are written without the scale.
* Output: equirectangular in Blender's convention (u = −atan2(y, x)/2π + 0.5, row 0 = +Z), engine axes.

## Output check (`check_outputs.py`)
* Structural checks by default, decode-level checks with `--deep`; see the script's docstring for the full list. Untextured materials (glass, flat colours) are reported as warnings. `--deep` also verifies that animation key times strictly increase.

## Texture atlases (`atlas_export.py extracted textures_out`)
* `_vrender_atlas_t`: `texture` is a BC7 2D-array `_vrender_texture_t` stored linearly (`layout` 0, layer i at `i * slice_bytes`), plus parallel `keys` / `areas` vectors. `areas[i]` = {atlas_x, atlas_y, atlas_layer, width, height}.
* `keys[i]` = fnv1a64 of the source texture path with a leading slash (`/data/.../x.png`), the same hash as archive names but without stripping the slash.
* 107 atlases, 266 entries: 224 resolve to textures that exist as standalone `.import` files. Of the 18 distinct remaining keys, 11 resolve from paths in `.level`/`.json`/`.csv` files (copies of the laser-damage decals in the Granga boss and a whitebox folder, `gobo_venomcrack_01`, a lighting-test gradient); 7 stay unnamed.

## Fonts (`font_export.py extracted fonts_out`)
* `_vrender_font_t` holds the original TTF/OTF in its `data` buffer (segment base + buffer offset), plus rasterisation settings (`glyph_range`, oversampling, sizes).

## Text (`text_export.py extracted text_out`)
* `*.locs_strings` are JSON: `exported_objects` with `id`, `type`, `attributes` (`vo.speaker`, `vo.time`, `legacy.id`, per-language subtitle split points) and `translations` [{language: {language, country}, text}]. The translation without a language is US English. 14 languages including en-gb, which has no voice-over.
* `eclipse.locs_config` lists locales, number formats and the audio language for each.

## Mario Kart Live: Home Circuit (older engine, Switch 1)
Read by the same tools; each detects the older format, so Star Fox input takes exactly the old code paths.
* Archive (`vzip.py`, format `vzip-old`): `'VZIP'`, `u32 count`, then `count` records of 288 bytes: `char name[256], u64 offset, u64 csize, u64 usize, u32 method, u32 hash`, sorted by the hash. `method` is the ZIP compression method: 8 = raw deflate, 0 = stored (no LZ4). Detected by the second u32 of the first record: Star Fox's is always `0x65ffffff`.
* Names: the base game (v0) stores paths (`data/car/...`), which `extract.py` uses directly. The update (v196608) stores Star Fox-style hex keys, same hash rule. `names_mklhc.json` = the base game's 9,902 paths + 2,352 path strings harvested from every asset of both versions (with and without `.import`): 12,182 of 12,211 keys.
* Assets: the base game ships nearly everything as vjson text, textures included (pixels as base64). The update ships 5,755 binary `vbin-1` files (textures, models, effects, shaders).
* `vbin-1` (`vbin.py`): the `vbin-2` layout (manifest, header with the rtti vector at +0x28 and exports at +0x40, roots at segment +0x40) with other tags: 0x9fff same segment, 0xa000+k segment k, 0xffff rtti index; rtti entries are 24 bytes (`{u64 kind, u64 hash}` + 8 bytes). GUIDs print as four u32le words (`00000001-00000000-<lo>-<hi>` for types; same fnv1a64 type hash).
* Type database (`typedb.py`): each game's own `data/game/types.c.import` (struct layouts differ). `typedb.use_for(extracted)` (called by `texture_export.py`) or `VECLIPSE_TYPES=<path>` selects it; the cache goes to the `work/` folder beside that `extracted/`.
* Textures (`texture_export.py`): `_vrender_texture_t` has per-backend arrays (`format`, `width`, `height`, `mip_levels`, `mip_offsets`, `layout`, `swizzle_r/g/b/a`, 9 slots; slot 1 = NVN, the only block-linear one) instead of `backend[8]`. The pixels are in the image: `data.buffer_versions[10]` (`k_vrender_buffer_type_nvn`) points at a `_vrender_nvn_texture_t` in the `gpu-texture-nvn` segment. Tegra X1 GOB order (sectors by y0, x16, y1, y2, x32); block height `1 << (layout & 0xf)` as in Star Fox. Base-game JSON textures have no `mip_offsets` (mips packed back to back) and no `source_has_alpha` (alpha kept unless fully opaque). The update's and base game's exports of the same texture agree (median difference 1.5/255 after compositing, from re-encoding).
* Models (`model_export.py`): `_vrender_model_t` is a subset of Star Fox's (no blendshapes, no UV quantization); the LOD level is per draw call (`source_lod_level`). The vertex data of each draw call is a `_vrender_nvn_buffer_t` in the `gpu-nvn` segment (`data_buffer.data.buffer_versions[10]`). `vertex_data_stream_offsets[9]`: indices, P snorm16x4 (quantized as in Star Fox, w = tangent handedness), C rgba8, UV half4 (uv0 xy, uv1 zw), half4 (uv2/uv3, mostly the constant (0, 1); not exported), normal half2 and tangent half2 (octahedral, [0,1]), W u8x4 (sum 255), J u8x4. `pctn` (static) has no W/J: their offsets equal the end. Checked on 120 random models: unit normals in every draw call, weights sum to 255 and joints stay inside the (Granny, as in Star Fox) skeleton in every skinned one.
* Materials: a `.model` lists `{model, material_overrides}` per entry of `lods`. A material instance lists `textures` [{texture, binding_location}] without names; its `.material` template (`material`) names the slots (`texture_slot_names`: Albedo, Normals, 'Roughness, Metal, AO Packmap' (R, G, B as in Star Fox), Emissive -> `_albedo`, `_normals`, `_rmao`, `_emissive`) and supplies defaults. The template is kept in `extras.material_template`. `main*` templates: baseColorFactor = the `color` uniform, `uv_scale` = texture transform (inferred from Star Fox's main shader; 464 of the 1,023 main-template instances tint, e.g. `placeholder_brown`).
* Animations (`anim_export.py`): `_vanim_animation_t` with an embedded Granny 64-bit file, as in Star Fox; `granny_anim.py` reads it unchanged once the game's type database is selected. 1,253 clips (`*.anim.gr2`): 1,250 matched to a model (median bone coverage 1.0; Luigi's go to `chr_luigi_knight`, there is no T-pose Luigi); the 3 `item_paint_bucket_trackBuild_*` clips reach 0.4 coverage on `item_paint_bucket_rig` and are skipped (`--min-coverage`).
* Levels (`level_export.py`): the same entity/component JSON with other spellings, renamed to Star Fox's on read (`hc_fields`): model components use `initial_model`, `initial_pivot_position/rotation/scale`, `initial_visible` and one slot override (`initial_override_slot_name_string` + `initial_override_material_instance`); the transform component has the type hash `00000001-00000000-d2a5eb4c-32c085ba` (Star Fox's in the older GUID format) and `initial_position/rotation/scale`. Prefab overrides are `overrides: {overrides: [{component: <guid string>, ...}]}` instead of `prefab_overrides`. A `.model`'s mesh is in its first `lods` entry. The GUID index is read from the `work/` folder beside the extracted folder (falls back to the tools' own `work/`), and the game's type database is selected with `typedb.use_for`.
* Audio (`wwise.py`, `audio_map.py`): one bank (`default_sound_bank.bnk`, plus `Init.bnk`) at Wwise bank version 140, in `data/car/audio/car/GeneratedSoundBanks/Switch` (found by pattern). Differences from v154 that matter: a music track starts with a u8 flags byte before its source count (`music_track_sources(version=140)`: 528 of 530 sources found in the media). The `children` heuristic (last "count + known ids" run) picks a one-item switch-group list in v140 switch containers, so v140 child lists are built from each object's parent pointer instead (`Bank.parent_v140`: NodeBaseParams after the sound's 14-byte source or a music node's u8 flags = u8 overrideFx, u8 numFx, [u8 bypass + numFx x 7 bytes], 3 flag bytes, u32 overrideBus, u32 parent; 5,586 of 5,646 parents list the object back, 44 are roots, 16 are plugin sounds whose parent is elsewhere); music tracks hang off the segment that lists them and that they point back to. Star Fox (v154) keeps the heuristic. Linked sources: 1,944 of 2,060 (736 with the heuristic).
* Audio names: the Wwise project import has no event names, so `tools/wwise_names_mklhc.txt` holds 636 names (446 of the 552 events, plus switches, states and containers) found by hashing every identifier-like string in both versions' assets (bare, with `play_` / `stop_`), then common variants of the hits (numbering, `_loop` / `_start` / `_stop`, word swaps). `audio_map.py` reads it only for this game (`data/car`), so it can't rename Star Fox objects through a hash collision. `audio_convert.py --album` sets the album tag prefix.
* Fonts (`font_export.py`): `*.ttf.import` / `*.otf.import` hold `_vrender_font_file_t` (`path`, `data`; no `glyph_range`) instead of `_vrender_font_t`, with the font file unchanged in the same `data` buffer. The game's type database is selected with `typedb.use_for` (without it the import doesn't decode).
* Source quirks, not export errors: the T-pose Mario's hair pokes through his cap (the game's geometry); some props use the engine's dummy/placeholder materials; the 7 `vfx_master` effect materials (generic slots `texture_0..3`) export untextured.

## GPU shader disassembly
* NVN gen2 shader blob layout:
  * `u32 magic 0x19866891`, `u32 code_size` at +4;
  * a 0x98-byte header (including the shader program header), then the code;
  * NOP padding and zero padding, then a footer starting `34 12 76 98`.
* The code is NVIDIA Ampere SASS. NVIDIA's `nvdisasm`, part of the CUDA toolkit (Linux and Windows; the `cuda-nvdisasm` package is enough), decodes it: `nvdisasm -b SM86 shader.code`, where `shader.code` is the code section cut out of the blob.
  * Disassembly isn't needed to run the exporters: the recovered fur shader logic is already ported in `shell_fur.py` and `model_export.py`.
* Constant banks:
  * `c[0x5][…]` is the material uniform buffer (byte x = uniform-buffer object offset 16 + x; field offsets from the graph's own typeinfo segment, see sg_defaults.py).
  * `c[0x6][0x3ac]` multiplies emissive output (engine exposure for emissive); `c[0x6][0x344]` is time.
  * Attributes: vertex `a[0x80]` = position, `a[0x90]` = colour, `a[0xa0]` = uv.
  * Interpolants: fragment `a[0xa0]` = h, `a[0xb0]` = uv.
