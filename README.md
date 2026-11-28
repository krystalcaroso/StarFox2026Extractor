# Star Fox (2026) asset extraction

Tools for extracting the contents of the game's asset pack (`romfs/data.zip`) and converting them into usable formats:

* **Models:** glTF 2.0 (`.glb`) with skeletons, skinning, morph targets, materials and textures.
* **Animations:** glTF 2.0 (`.glb`), one per animation, each with the model it animates.
* **Levels:** glTF 2.0 (`.glb`) scenes with every model placed as in the game.
* **Textures:** PNG (Radiance `.hdr` for float formats).
* **Lighting:** the baked reflection probes as 360° HDR images.
* **Cinematics:** the cutscenes as animated glTF scenes with the game's cameras, plus their subtitles and sound cues, and a script that sets them up in Blender.
* **Soundtrack:** tagged FLAC with playlists.
* **Voice lines:** tagged FLAC in 13 languages, named by speaker and line, with subtitle text.
* **Fonts:** the original TTF/OTF files.
* **Text:** every string in the game (menus, subtitles, tips) as CSV, one column per language.

This repository contains no game data. You must supply your own legally obtained dump of the game. `tools/names.json` lists only the file paths inside the asset pack, recovered from hashes so that extracted files get their real names. It contains no assets, code or other content from the game.

All scripts live in `tools/`. Run them from this folder (the one containing `tools/`). Format notes and reverse-engineering details are in [`tools/README.md`](tools/README.md).

## Requirements

* **Python 3** with a virtual environment and three packages:
  ```
  python3 -m venv .venv
  .venv/bin/pip install lz4 numpy pillow
  mkdir -p work
  ```
  Pillow must be a recent version that includes the BCn texture decoder (tested with 13.0). The `work/` folder holds caches and intermediate files.
* **For the soundtrack only:**
  * **[vgmstream](https://vgmstream.org)**: `vgmstream-cli` decodes the game's Wwise audio (Opus, Vorbis, PTADPCM). Prebuilt command-line releases for Windows, macOS and Linux are linked from <https://vgmstream.org> and published at <https://github.com/vgmstream/vgmstream/releases>. It can also be built from source: <https://github.com/vgmstream/vgmstream>. The examples below assume the binary is at `bin/vgmstream/vgmstream-cli`.
  * **[FFmpeg](https://ffmpeg.org)**: used for FLAC encoding. Install it with your package manager (for example `brew install ffmpeg` or `apt install ffmpeg`). It must be on `PATH`, or pass its location with `--ffmpeg`.
* **Disk space:** roughly 46 GB for the extracted files, 22 GB for textures, 2 GB for models, 33 GB for animations, 4 GB for levels, 1.4 GB for lighting maps, 7.5 GB for cinematics and 7 GB for audio.

## 1. Extract the asset pack

```
.venv/bin/python -I tools/extract.py <path to>/romfs/data.zip extracted
```

This decompresses every asset and names it from the recovered name table (`tools/names.json`). Files appear under `extracted/data/...`. A manifest of every archive entry is written to `extracted/_manifest.csv`.

Every later step reads from `extracted/`.

## 2. Models, textures, animations, levels, lighting and cinematics

### 2.1 Build the GUID index

```
.venv/bin/python -I tools/guid_index.py extracted work/guid_index.json
```

Assets refer to each other by GUID. This index lets models find their materials, and materials find their textures. The model exporter reads it from `work/guid_index.json`.

### 2.2 Export textures

```
.venv/bin/python -I tools/texture_export.py extracted textures_out
```

This decodes all 8,780 textures to `textures_out/<path>.png`, or `.hdr` for float formats. Run it before the model export, which links to these files.

Options:

| Option | Effect |
|---|---|
| `--filter SUBSTR` | Only export paths containing `SUBSTR` |
| `--mips` | Also write every mip level |
| `-j N` | Number of parallel processes |
| `--force` | Overwrite existing output |

Decal textures packed into texture atlases (`*.atlas`) are exported separately:

```
.venv/bin/python -I tools/atlas_export.py extracted textures_out
```

Most atlas entries are copies of textures already exported above, so only the 42 that exist nowhere else are written, to `textures_out/<atlas path>/<name>.png`. 8 of them have no known source name and are named by their hash. `--all` writes every entry.

### 2.3 Export models

```
.venv/bin/python -I tools/model_export.py extracted models_out --textures textures_out
```

This writes 3,203 models to `models_out/<path>.glb`. Each model includes:

* geometry (highest LOD by default), with normals, tangents and UVs;
* the skeleton and skinning;
* blendshapes as morph targets;
* materials linked to the PNGs in `textures_out/`;
* shell fur and fur cards, reproduced from the game's own fur shaders.

A few models (every Arwing, the Great Fox parts) keep a much more detailed version for cutscenes in a separate LOD level, with an opening canopy, glass, seat and dashboard. The game switches to it in cinematics. For these the exporter also writes `<name>.cin.glb` next to the normal file, and the cinematic export (2.7) uses it.

The exporter also writes a few derived textures next to their sources in `textures_out/` (`*.orm.png`, `*.cutout.png`, `*.fur_*.png`, and `*.lens_*.png` for the character lenses). The `.glb` files reference textures by relative path, so keep `models_out/` and `textures_out/` side by side, or move them together.

Options:

| Option | Effect |
|---|---|
| `--filter SUBSTR` | Only export paths containing `SUBSTR` |
| `--lods` | Export every LOD as its own mesh |
| `--list FILE` | Only export the output paths listed in `FILE` (relative to the output folder, e.g. `data/.../x.fbx.glb`) |
| `--no-fur` | Leave shell-fur layers unbaked |
| `--fur-baked-colors` | Bake fur-card colours into textures (for viewers that ignore material colour factors) |
| `-j N` | Number of parallel processes |
| `--force` | Overwrite existing output |

### 2.4 Export animations

```
.venv/bin/python -I tools/anim_export.py extracted models_out anims_out
```

This exports 6,483 skeletal animations to `anims_out/<path>.glb`. Run it after 2.3: each file is a copy of the matching model from `models_out/` (mesh, skeleton, materials and textures) with the animation added, so it plays directly in a viewer.

* The game doesn't record which model an animation belongs to, so each is matched by bone names. Many models share a skeleton (for example `fox`, `fox_comms` and `fox_cinematics`), so ties go to the model whose name best fits the animation's path, e.g. radio-comms animations to `fox_comms`. The match and how many of the animation's bones the model has are listed in `anims_out/_index.csv`.
* Bones are sampled at the animation's frame rate (30 or 60 fps). Facial blendshape animation is included as morph target weights.
* Every clip is moved so the character starts at the origin. Many cinematic clips are authored in scene space, hundreds of units away. The skeleton's root is shifted horizontally so the character's hips start at the origin, and vertically so its feet start where they are in the model's rest pose; the motion within the clip is unchanged. The shift is stored as `animation_recentered_by` in the scene's extras, so the original placement can be restored.
* 38 clips hold the model still in its rest pose for their whole length, for example `*_stationary`, `*_closed` and the 0° end of a turret's turning range, which the game blends with other poses. They're exported as still animations of their real length and marked `animation_still` in the scene's extras.
* 86 animation files are skipped and listed in `_index.csv`: 54 facial poses that contain no animation data, 16 reference animations from the 3DS game (`3ds_reference/`) that have no matching model, and 16 Andross and Spyborg voice clips. Those drive an invisible helper rig with the speech signal the game uses to pulse the bosses as they talk, not a visible model.
* The files reference the textures in `textures_out/` by relative path, so keep `anims_out/`, `models_out/` and `textures_out/` side by side.
* View them in Blender (File → Import → glTF 2.0) using Material Preview shading. macOS Preview/Quick Look draws stray pieces of fur away from the body on some animated characters (e.g. Fox); this is a bug in Preview's renderer, as the same files play correctly in Blender.

Options:

| Option | Effect |
|---|---|
| `--filter SUBSTR` | Only export paths containing `SUBSTR` |
| `--list FILE` | Only export the output paths listed in `FILE` (relative to the output folder, e.g. `data/.../x.anim.fbx.glb`) |
| `--dry-run` | Only match animations to models, write `_index.csv` and estimate the output size |
| `--fps N` | Sample at `N` frames per second instead of each animation's own rate |
| `--min-coverage F` | Skip animations whose best model has less than this fraction of their bones (default 0.5) |
| `-j N` | Number of parallel processes |
| `--force` | Overwrite existing output |

### 2.5 Export levels

```
.venv/bin/python -I tools/level_export.py extracted models_out textures_out levels_out
```

This assembles the game's levels from the exported models: 219 scenes, 57,762 placed models, 3.6 GB, written to `levels_out/<path>.glb`. Run it after 2.3.

* By default it exports every level the game loads directly (each has a `.level.package`), such as `environments/fichina/map_fichina.level`, the multiplayer maps, the briefing rooms and the cutscene sets. Levels that only list assets to preload (`*prewarm*`) are skipped.
* Each placed model keeps its position, rotation and scale, and the file keeps the level's hierarchy of groups and prefabs, with the game's names. Materials follow the level's per-object overrides, so recoloured copies of a model get their own materials.
* Each distinct model is stored once per file and reused for every placement, so large levels stay small: Fichina places 1,277 models in 4.8 MB.
* 70 loadable levels contain no models and are only listed in `levels_out/_index.csv`: cutscene scripts (`*_cin.level`), whose characters and cameras come from cutscene timelines, and menus.
* Only static placement is exported. Enemies, effects, lights and anything placed by scripts at runtime are not included, and objects the game hides until a script shows them are skipped.
* Sky domes are very large (millions of units across). In Blender, raise **View → Clip End** in the sidebar (N) to see them, or delete the sky object to frame the playable area.
* The files reference the textures in `textures_out/` by relative path, so keep `levels_out/` and `textures_out/` side by side.

Options:

| Option | Effect |
|---|---|
| `LEVEL ...` | Export only these levels, e.g. `/data/eclipse/environments/corneria/map_corneria.level` |
| `--filter SUBSTR` | Export every `.level` whose path contains `SUBSTR`, including prefabs and props |
| `--hidden` | Also place models the game starts hidden |
| `-j N` | Number of parallel processes |
| `--force` | Overwrite existing output |

### 2.6 Export lighting maps

```
.venv/bin/python -I tools/ibl_export.py extracted ibl_out
```

This writes the game's 173 baked reflection probes as equirectangular HDR images (2048 × 1024, Radiance `.hdr`), to `ibl_out/<path>.hdr`. Each probe is a 360° view captured inside a level, cockpit or briefing room, used in-game for reflections and ambient light.

* In Blender, use one as **World → Color → Environment Texture**. The images use Blender's layout and the engine's axes (the same axes the level files import with), so a probe lines up with its level without rotating it.
* The probes are named by GUID in folders named after the level they belong to, for example `environments/macbeth/map_macbeth.level.cubemaps/`. `ibl_out/_index.csv` lists each probe's folder, its exposure value and its ambient-light colours.
* Brightness is relative: an open sky is about 1. Multiply by the probe's `rgbm_exposure` in `_index.csv` for the game's absolute scale.
* One probe is entirely black in the game data and is only listed in `_index.csv`.

Options:

| Option | Effect |
|---|---|
| `--width N` | Image width (default 2048; height is half) |
| `--mips` | Also write the blurred versions the game uses for rough surfaces, as `<name>.roughNNN.hdr` (roughness 0.12 to 1.12) |
| `--raw` | Also write the decoded source layout, `<name>.octa.hdr`: the upper hemisphere on the left, the lower on the right |
| `--filter SUBSTR` | Only export paths containing `SUBSTR` |
| `--force` | Overwrite existing output |

### 2.7 Export cinematics

```
.venv/bin/python -I tools/cinematic_export.py extracted models_out textures_out cinematics_out
```

This rebuilds the game's real-time cutscenes as animated glTF scenes: 135 scenes from the 98 story cinematics (81 minutes), and the 98 multiplayer camera sequences (15 minutes). Run it after 2.3 and 2.5. Each scene is written to `cinematics_out/<cinematic path>/<cinematic>__<scene>.glb` with a sidecar `.json` of the same name.

* Each file holds the scene's set, every character, ship and prop the cinematic drives, and the cinematic camera. One animation covers the whole scene: characters' body and facial animation, moving objects, the camera's moves and field of view, and hard cuts between shots.
* Objects appear and disappear as they do in the game (scaled to zero while hidden, the usual glTF stand-in for visibility).
* The sidecar lists the shots, the subtitles (speaker and text in all 14 languages, plus the voice-line file in `audio_out` for each language), sound effect cues with their files in `audio_out`, and where the game switches to half frame rate. It also holds:
  * `music`: the music the game starts with the cinematic, found from its music trigger (a cue with a negative time started in an earlier scene and is still playing);
  * `gain_db`: the game's static mix level of every referenced audio file (sound, music or voice volume plus its bus chain), in dB;
  * `screen_fade`: the full-screen fade-to-black opacity over time;
  * `destroy`: entities that cinematic script events destroy (for example a building that collapses), with the time they disappear, including those destroyed in earlier scenes of the same cinematic;
  * `branches`: the game-state values used when the cinematic branches (see `--set` below).
* Lights: the stage's spot, point, area and sun lights are exported as `KHR_lights_punctual` lights. Intensity, colour (including colour temperature), range and cone angles are converted from the game's units and animated where the cinematic animates them (through `KHR_animation_pointer`). Light extras keep the game's shadow and volumetric-fog settings.
* Post-processing settings: the scene's extras hold `post`, the stage's fog, bloom, ambient occlusion, colour grading, presentation, shadow, depth of field and camera settings as the game stores them, and `post_keys`, the per-shot changes the cinematic makes to them. `probes` lists the stage's baked reflection probes (files in `ibl_out`, see 2.6). These are data for a renderer; the glTF itself has no post-processing.
* Socket entities (pilots in a cockpit, engine effects) are re-parented under the bone they follow, so they move with the animated model.
* The multiplayer sequences are cameras over a multiplayer map. Their files hold only the camera; the sidecar names the map's file in `levels_out`. Mission cinematics set inside a mission map name it the same way (`map_glb`, with `map_xform` placing it).
* Branching cinematics: tracks, clips and scenes can depend on game state (`falco_is_alive`, `great_fox_is_damaged`, ...). The game plays only the matching branch, so the exporter does too. By default it exports the best outcome (everyone alive, nothing damaged or low on health, objectives met); use `--set` for others.
* Not included: particle effects and on-screen UI. About a fifth of the sound cues have no file: most are mixer commands (mute, fade, filter), events that the game's sound banks don't contain, or changes of music state, which the game's interactive music system turns into music.
* The files reference the textures in `textures_out/` by relative path, so keep `cinematics_out/` and `textures_out/` side by side.

Options:

| Option | Effect |
|---|---|
| `CINEMATIC ...` | Export only these, e.g. `/data/eclipse/cinematics/mission_01/mission_01_intro/game_assets/cinematics/corneria_intro.cinematic` |
| `--filter SUBSTR` | Only export cinematics whose path contains `SUBSTR` |
| `--fps N` | Animation sample rate (default 30) |
| `--set VAR=VALUE` | Game state for branching cinematics, e.g. `--set falco_is_alive=false`; repeatable. Values: `true` / `false`, integers, or text |
| `-j N` | Number of parallel processes |
| `--force` | Overwrite existing output |

## 3. Soundtrack

### 3.1 Map events to audio

```
.venv/bin/python -I tools/audio_map.py extracted audio_wem/embedded audio_plan.csv
```

This parses the Wwise sound banks and names all 4,357 audio events. Sounds embedded inside banks are written out to `audio_wem/embedded/`. Voice lines are matched to the game's dialogue files (`data/eclipse/locs/`) for their speaker and subtitle text. The output is `audio_plan.csv`, which lists every sound with its events, banks, language, output name and, for voice lines, line ID, speaker and text.

### 3.2 Convert to FLAC

```
.venv/bin/python -I tools/audio_convert.py audio_plan.csv audio_out --vgmstream bin/vgmstream/vgmstream-cli
```

This decodes every sound with vgmstream and encodes it as FLAC with FFmpeg: 28,655 files, about 7 GB. That includes the voice lines (22,810 files, 3.9 GB); see [section 4](#4-voice-lines) to convert only those.

* Music and effects go to `audio_out/<bank>/`, voice lines to `audio_out/vo/<language>/`, and the soundtrack itself to `audio_out/music/`.
* Each file is tagged with title, album, Wwise IDs, events, banks and language. Looping tracks also get `LOOPSTART`/`LOOPLENGTH`.

Options:

| Option | Effect |
|---|---|
| `--ffmpeg PATH` | Use this FFmpeg binary instead of the one on `PATH` |
| `-j N` | Number of parallel conversions |
| `--filter S` | Only convert rows whose output path contains `S` |
| `--limit N` | Only convert the first `N` rows |
| `--retag` | Rewrite the tags of existing files without decoding them again |
| `--prune` | After a full re-run, delete FLACs the plan no longer lists |

### 3.3 Build the playlists

```
.venv/bin/python -I tools/music_order.py extracted audio_plan.csv audio_out
```

This sequences the music from the game's event and route data into M3U playlists under `audio_out/_playlists/`:

* `levels/`: 16 per-level playlists.
* `routes/`: all 25 routes through the game. Routes 01–14 take the easy ending (Bolse → Venom) and 15–25 the hard ending (Area 6 → Venom).
* `other/`: 8 playlists for the music not used on any route (menus, jingles, multiplayer and so on).
* `levels_structure.txt`: an overview of each level's music structure.

The playlists refer to the files in `audio_out/music/` by relative path.

## 4. Voice lines

### 4.1 Map events to audio

```
.venv/bin/python -I tools/audio_map.py extracted audio_wem/embedded audio_plan.csv
```

This is the same step as 3.1; skip it if `audio_plan.csv` already exists. Each voice line is matched to its entry in the game's dialogue files (`data/eclipse/locs/`), which gives its line ID, speaker and subtitle text in every language.

### 4.2 Convert to FLAC

All 13 languages:

```
.venv/bin/python -I tools/audio_convert.py audio_plan.csv audio_out --vgmstream bin/vgmstream/vgmstream-cli --filter vo/
```

One language, for example US English:

```
.venv/bin/python -I tools/audio_convert.py audio_plan.csv audio_out --vgmstream bin/vgmstream/vgmstream-cli --filter "vo/english(us)/"
```

The language folders are `english(us)`, `japanese(jp)`, `german(de)`, `french(fr)`, `french(ca)`, `spanish(es)`, `spanish(419)`, `italian(it)`, `portuguese(br)`, `dutch(nl)`, `korean(kr)`, `chinese(cn)` and `chinese(tw)`. Each holds about 1,750 lines (about 300 MB).

* Files go to `audio_out/vo/<language>/` and are named `<Speaker> - <line ID>.flac`, for example `Peppy - A6110.flac`.
* Each file is tagged with the line ID as `TITLE`, the speaker as `ARTIST` and the subtitle text in that language as `LYRICS`.
* Each language folder also gets a `_lines.csv` listing every file with its line ID, speaker and text.
* About 60 lines per language (grunts, shouts and some multiplayer lines) have no dialogue entry. They keep their event name, for example `ex_fox_01__<id>.flac`.
* A handful of language-neutral lines go directly in `audio_out/vo/`.

The options are the same as in 3.2.

## 5. Fonts and text

### 5.1 Fonts

```
.venv/bin/python -I tools/font_export.py extracted fonts_out
```

This writes the game's 20 fonts to `fonts_out/<path>.ttf` or `.otf`, unchanged from the originals. They include the UI fonts and the Japanese, Korean and Chinese fonts.

### 5.2 Text

```
.venv/bin/python -I tools/text_export.py extracted text_out
```

This writes every string in the game's text files (`data/eclipse/locs/`): 3,720 entries covering menus, HUD, loading tips, unlocks and all dialogue.

* `text_out/<file>.csv` for each of the 63 text files, and `text_out/_all.csv` with all of them plus a `file` column.
* Columns: `id`, `type` (`translate`, `placeholder`, `draft` or `universal_text`), `speaker` (for voice lines), then the text in 14 languages: `en-us`, `en-gb`, `fr-fr`, `fr-ca`, `de-de`, `es-es`, `es-419`, `it-it`, `pt-br`, `nl-nl`, `ja-jp`, `ko-kr`, `zh-cn` and `zh-tw`.
* The files are UTF-8 with a byte-order mark so that spreadsheet apps such as Excel and Numbers detect the encoding.

## 6. Check the exports

```
.venv/bin/python -I tools/check_outputs.py
```

This checks every file in the output folders (`models_out`, `anims_out`, `levels_out`, `cinematics_out`, `textures_out`, `ibl_out`, `audio_out`, `fonts_out`, `text_out`) and writes the problems it finds to `work/check_outputs.csv`, with a summary per folder. It finishes in about a minute.

* glTF files: the file structure and sizes, that every internal reference points at something that exists, that each texture file a model uses is present, skins, animations, and the node tree.
* Images, audio, fonts and text: each file is complete and readable, and every playlist entry exists.
* Index files: every output listed in `anims_out/_index.csv`, `levels_out/_index.csv`, `cinematics_out/_index.csv`, `audio_plan.csv` and each voice-line `_lines.csv` exists.
* Errors are broken or missing files. Warnings are things that may be intended, such as materials without textures (glass, flat colours) or animation clips in which nothing moves.

Options:

| Option | Effect |
|---|---|
| `--deep` | Also decode every image and audio file and check the glTF data for invalid numbers and out-of-range indices (about 10 minutes on 8 cores) |
| `--only A,B` | Only check these output folders |
| `--report PATH` | Write the report here instead of `work/check_outputs.csv` |
| `-j N` | Number of parallel processes |

## 7. Mario Kart Live: Home Circuit (textures, models, animations, levels, audio and fonts)

Home Circuit (Switch 1) runs an older version of the same engine. The exporters below also read it; they detect the older formats themselves, so the Star Fox commands above are unchanged. Keep its files in their own folder, e.g. `MKLHC/`.

```
.venv/bin/python -I tools/extract.py <update romfs>/data.zip MKLHC/extracted --names tools/names_mklhc.json
.venv/bin/python -I tools/texture_export.py MKLHC/extracted MKLHC/textures_out
.venv/bin/python -I tools/guid_index.py MKLHC/extracted MKLHC/work/guid_index.json
.venv/bin/python -I tools/model_export.py MKLHC/extracted MKLHC/models_out --textures MKLHC/textures_out
.venv/bin/python -I tools/anim_export.py MKLHC/extracted MKLHC/models_out MKLHC/anims_out
.venv/bin/python -I tools/level_export.py MKLHC/extracted MKLHC/models_out MKLHC/textures_out MKLHC/levels_out
.venv/bin/python -I tools/audio_map.py MKLHC/extracted MKLHC/audio_wem/embedded MKLHC/audio_plan.csv
.venv/bin/python -I tools/audio_convert.py MKLHC/audio_plan.csv MKLHC/audio_out --vgmstream bin/vgmstream/vgmstream-cli --album "Mario Kart Live: Home Circuit"
.venv/bin/python -I tools/font_export.py MKLHC/extracted MKLHC/fonts_out
```

* The base game's `data.zip` stores real paths, so it needs no names file: `tools/extract.py <base romfs>/data.zip MKLHC/extracted_v0`. Its assets are JSON; `texture_export.py` reads those too.
* `tools/names_mklhc.json` names 12,182 of the update's 12,211 files.
* `texture_export.py` uses the game's own type database, `MKLHC/extracted/data/game/types.c.import`, found from its first argument.
* The update (v196608): 3,656 textures and 403 models (characters in every costume, karts, items, track pieces, effects), skinned where the game skins them, with their materials. `model_export.py` reads the GUID index from the `work/` folder beside its first argument. Animations: 1,250 of the 1,253 clips, each with its matched model (characters, karts, items); the 3 paint-bucket clips drive bones their rig lacks.
* Levels: 95 of the 108 levels the game loads directly, 287 placed models in all: 54 gates (start gates and the themed gates in their variants), the hub world, 30 costume-kart levels with one kart each (`kart_<costume>_<mario|luigi>_dv`), and 10 character and kart scenes. The other 13 hold no models (scripts, effect references and loaders; the Thwomp level, for one, places only PopcornFX effects, which aren't exported). `level_export.py` reads the GUID index from the `work/` folder beside its first argument.
* Audio: all 2,060 sounds (5.7 hours, 2.0 GB of FLAC), in `default_sound_bank/` and `_unreferenced/`. 1,944 are linked to an event; 1,784 of those are named after one (446 of the 552 event names are known, from `tools/wwise_names_mklhc.txt`), e.g. `vo_overtake__316163610.flac`, `get_coin_09__705582997.flac`; the others keep `event_<id>`. The 712 voice clips (`vo_*`, 22 call-outs) have no subtitles, and their file names don't say which character speaks. The game has no dialogue files (`.locs`), so there is no text to export.
* Fonts: the 10 original font files, unchanged: Nintendo's NewRodin and PointNum UI fonts, the Korean and Chinese fonts (AsiaKDREAM3, DFPHeiW7-GB, DFPHeiBold-B5), Droid Sans, IBM Plex Mono and the two Font Awesome icon fonts. Like the game's own copies, they are subsets (`.reduced`).
* Not supported yet: effects (PopcornFX), timelines (UI and HUD animations; there are no story cutscenes), the `movie/sizzle.h264` video, shaders.
