# SPIOMetrologyViewer

Finds dirt and defects in microscope images of the devices on a wafer, using classical image
processing plus hand-set rules. No training data is needed. Every detection is saved as a crop
with features, so a labelled dataset builds up as you use it.

## Getting started

The code is on GitHub. The data is on Nextcloud, organised in **projects** (e.g. `17013_2`):

- The shared **workspace** folder (`8 Software/24 SPIOMetrologyViewer`) holds `projects.yaml`, the
  list of projects.
- Each project has a **project folder** inside its metrology folder, e.g.
  `1 Projects/…/05 Metrology/17013_2/SPIOMetrologyViewer/`. It holds `project.yaml` (the design: plates,
  units per wafer, lens and mirror values, legacy wafers), `measurements.yaml`, `configs/`,
  `tolerances/`, `tunings/`, the position map, `inventory/` and `output/`.
- The measurement files are read where the microscopes saved them, in the metrology folder
  (`05 Metrology/17013_2/P1 … P5/<wafer>/`). They are not copied.

Everyone works in the same folders, so tunings, tolerances and results are shared as soon as Nextcloud
has synced them. The bar at the top of the window shows the current project. Pick another one there
(the program restarts), or make one with **New project...**: give its name, its metrology folder
and the design. Its project folder is made from `project_template/`. Each PC remembers its current
project in `settings.yaml`.

One-time setup on a Windows PC (Linux: see below):

1. Install [Git for Windows](https://git-scm.com) and [Python 3.14](https://www.python.org/downloads/)
   (keep "py launcher" ticked).
2. In the Nextcloud desktop client, sync the shared `24 SPIOMetrologyViewer` folder.
3. Clone the code to a short path, e.g. in a command prompt:
   `cd %USERPROFILE%\Documents` then `git clone https://github.com/SPIO-Victor/SPIOMetrologyViewer.git`.
4. Double-click `start.bat` in the clone. The first start installs the Python packages (about
   2 minutes). Then it asks for the workspace: choose the Nextcloud `24 SPIOMetrologyViewer` folder. The
   choice is saved in `settings.yaml` in the clone. Delete that file to choose again. Nextcloud must
   also have the projects' metrology folders (the whole `SPIO Systems` folder, or at least
   `1 Projects` next to `8 Software`).

After that, start the program with `start.bat` (make a desktop shortcut to it). Every start fetches
the latest version from GitHub (`git pull`) and installs new packages if `requirements.txt` changed.

On **Linux Mint** (or Ubuntu), in a terminal:

1. Python 3.14 with tkinter, from the deadsnakes PPA:
   ```
   sudo add-apt-repository ppa:deadsnakes/ppa
   sudo apt install git python3.14 python3.14-venv python3.14-tk
   ```
   Without sudo, [uv](https://docs.astral.sh/uv) also works (`curl -LsSf https://astral.sh/uv/install.sh | sh`),
   but its Python's Tk can only use old bitmap fonts, so the GUI looks rough. `start.sh` prefers the
   system Python 3.14 and switches an existing uv `.venv` over to it.
2. Get the Nextcloud files to `~/Nextcloud`, either way:
   - Sync the `24 SPIOMetrologyViewer` folder with the Nextcloud desktop client (`sudo apt install nextcloud-desktop`).
   - Or, without a full local copy, mount Nextcloud with rclone (only opened files are cached, at most 50 GB).
     In Nextcloud, Settings → Security → "Create new app password", then:
     ```
     sudo apt install rclone
     rclone config create nextcloud webdav vendor=nextcloud url=https://nextcloud.spiosystems.com/remote.php/dav/files/<your login>/ user=<your login> pass=<app password> --obscure
     mkdir -p ~/.config/systemd/user && cp nextcloud-rclone.service ~/.config/systemd/user/
     systemctl --user enable --now nextcloud-rclone
     ```
     (run the `cp` in the clone, after step 3). It then mounts at every login.

   The Nextcloud entry of the desktop's "Online Accounts" doesn't work: the program can't create
   files or folders through it, so batch runs and saving new tunings or tolerances fail.
3. `cd ~/Documents && git clone https://github.com/SPIO-Victor/SPIOMetrologyViewer.git`
4. `cd SPIOMetrologyViewer && ./start.sh`. The first start takes a few minutes. Choose the
   Nextcloud folder when asked, e.g. `~/Nextcloud/SPIO Systems/8 Software/24 SPIOMetrologyViewer`.

`start.sh` does the same as `start.bat`. For a menu or desktop shortcut, edit the paths in
`spiometrologyviewer.desktop` and copy it to `~/.local/share/applications/`. Run
`./start.sh --console` to keep the program in the terminal and see its error messages. Without uv,
`start.sh` uses the system Python; that needs `sudo apt install python3-venv python3-tk`.

Working together:

- **Batch runs:** a running batch leaves `RUNNING.txt` (who, when) in the type's output folder.
  "Run on all images" warns if someone else is running the same type. Running it twice at once
  overwrites results and makes Nextcloud conflict copies.
- **Tunings** are named after who made them (`..._20261026_101500_vit.yaml`).
- **Saved parameters:** "Save parameters..." over a file in `configs/` changes the defaults for
  everyone.
- **Paths** in `projects.yaml` and the image paths in `results.csv` are relative to the workspace
  (`../../1 Projects/…`), so they work on every PC with the same Nextcloud folder tree. Paths inside a
  project folder are relative to it: the metrology folder is `..`.

### Releasing changes (for the maintainer)

Commit and push to `main` (PyCharm: Git → Commit / Push). Colleagues get the change the next time
they start the program. When a change can alter the results, bump `__version__` in
`spiometrologyviewer/__init__.py`. It goes into `results.csv` as `code_version`, and Statistics warns when
the ticked wafers were made with different versions (`?` = before versions were recorded).

When adding a package, add it with its version to `requirements.txt`. `project_template/` holds
the defaults for a new project. The live configs and tolerances are those in each project folder.

Where the workspace is found: the environment variable `SPIOMETROLOGYVIEWER_WORKSPACE`, else
`settings.yaml` (`workspace: <folder>`), else the repo folder itself. The current project:
`SPIOMETROLOGYVIEWER_PROJECT`, else `settings.yaml` (`project: '17013_2'`), else the first in
`projects.yaml`. A workspace without `projects.yaml` is its own project (as before projects). Data in
the repo folder is ignored by git (see `.gitignore`).

## Plates and measurement types

The wafers go through several plates (P1 … P5, listed in `project.yaml`), and each plate has images of
one or more **measurement types**. Each type has its own images, parameters, tolerances and results.
They are listed in the project's `measurements.yaml`. Image folders are relative to the metrology
folder. For 17013_2:

| Plate | Type | Images | Analysed |
|---|---|---|---|
| P1 | Aperture | `P1/<wafer>/Aperture/*COLOR2D.tif` | width, length and edges of the opening; dirt on the coating around it |
| P1 | Slit | `P1/<wafer>/Slit/*COLOR2D.tif` | the same at higher magnification |
| P1 | Nanolab | `P1/<wafer>/Nanolab/` (any image, also in subfolders) | nothing: the images can be browsed |
| P2 | Without mirror | `P2/<wafer>/*COLOR2D.tif` | the lens surface (no mirror, so no offset, rotation or edge chips) |
| P2 | With mirror | `P2/<wafer>/coated/*_G001.lext` (or `coating/`) | the mirror rectangle, plus its offset to the lens, on the LEXT laser intensity |
| P2 | With mirror (legacy) | `P2/<wafer>/*COLOR2D.tif` of the legacy wafers | as With mirror, with the COLOR2D parameters |
| P2 | 3D profile | `P2/<wafer>/coated/*_G001.lext` | off-axis parabolic mirror shape from the same LEXT scans' height: focal length, off-axis angle, residual to the fitted and to the design OAP (disk and mirror rectangle), Zernike terms, stitching, bumps and pits; compared with Master 2 |
| M2 | 3D profile | `Master2/<folder>/*_M2_*.lext` | the same for the master the P2 mirrors are replicated from |
| P3 | Alignment | `P3/<wafer>/Alignment/` | offset of the dark-line pattern vs the bright-line pattern; particles, fibres, rings, stains |
| P3 | Grating | `P3/<wafer>/Grading/` | particles, streaks (comets) and discoloured spots on the grating |
| P3 | Mirror | `P3/<wafer>/Mirror/` | small particles and large defects on the cream mirror (gold strip ignored) |
| P4 | 3D profile | `P4/<wafer>/*_P4_*.lext` | lens shape from LEXT 3D scans: radius of curvature, residual to the sphere, Zernike terms, stitching, bumps and pits |
| T4 | Lens | `Templates/T4/<wafer>/<timestamp>/*_I.tif` | particles, fibres / scratches and large defects on the template lens (no centring) |
| P4 | 3D profile | `P4/<wafer>/*_P4_*.lext` | lens shape from LEXT 3D scans: radius of curvature, residual to the sphere, Zernike terms, stitching, bumps and pits; compared with Master 4 |
| M4 | 3D profile | `Master4/<folder>/*_M4_*.lext` | the same for the master the P4 lenses are replicated from |
| P5 | Mirror | `P5/<wafer>/<timestamp>/*_C.tif` | width and length of the mirror; particles, large defects and stains on it |
| Full Stack | Layer thicknesses | `FullStacks/<stack>/ThicknessMeasurementsLext/*.tif*` | thickness of every glass, glue and polymer layer from a LEXT cross-section (one tall stitched image per device) |

A plate in `project.yaml` without measurement types gets a Browse tab by itself (`analysis: none`).

**Legacy wafers.** Wafers scanned before the current folder layout are listed under `legacy:` in
`project.yaml`. For 17013_2 that is P2_04_f … P2_09, whose own folder holds the COLOR2D images *with*
mirror. In every type they are listed in the step-by-step tab's wafer box as "(legacy, not analysed)".
They can be browsed there, but batch runs skip them, except in a type with `legacy: only`
(P2 With mirror (legacy)), which analyses only them. Such a type is hidden when the project has no
legacy wafers for its plate.

**Design values** in `project.yaml` (`lens.nominal_roc_um`, `mirror.size_um`, `oap.xof_um` /
`pf_um` / `theta_rad`, `aperture.size_um`, `slit.size_um`, `p5_mirror.size_um`, `full_stack.nominal_um`)
replace those in the configs of the analyses that use them. The tuning tab shows them locked.
`lens.master_roc_um` replaces `lens.nominal_roc_um` for the master type (M4): the master was made with
R = 15.546 mm, and the replicas come out at the nominal 16.198 mm after the polymer shrinks while curing.

**Masters.** A 3D-profile type with `master: <plate/type>` in `measurements.yaml` (P2 → `M2/3D profile`,
P4 → `M4/3D profile`) compares every scan with the master scan of the same device number (see
[Master comparison](#master-comparison)). The master's plate needn't be in `plates:`.

Per type:

- `configs/<type>.yaml`: pipeline parameters. `analysis:` sets which analysis runs (`mirror`,
  `lens`, `alignment`, `grating`, `p3_mirror`, `t4_lens`, `lens3d`, `oap3d`, …; see `spiometrologyviewer/analyses.py`). The P2 configs
  have no `analysis` key and use `region: "mirror"` / `"lens"` instead. Each config file is also
  the template it is saved from (it keeps the comments).
- `tolerances/<type>.yaml`: pass / warn / fail cutoffs.
- `output/<plate>/<type>/<wafer>/`: results.

The `input.image_glob` of a config picks the files: `*COLOR2D` images for P2 without mirror and P3
(`.tif` for P2, `.jpg` for P3), `.lext` scans for P2 with mirror and P4. Wafers that only have LSM2D
laser scans (`17013_2_T2_102`) are left out. LEXT scans are read over the network: about 120 MB each
for P4, 4 GB per wafer. P2 with mirror uses the scan's laser intensity, binned 4 × 4 (`input.bin_px`)
to 2.50 µm/px, close to the COLOR2D images' 2.51. A scan at another scale stops with an error rather
than being measured wrongly.

### Adding a plate or measurement type

Add it to the project's `measurements.yaml` (and the plate to `plates:` in `project.yaml`), copy a config
of the same analysis to `configs/`, and restart the GUI. The tolerances file is created when you first
press "Save" in its wafer map. If the type folder sits inside the wafer folder (`P3/<wafer>/Mirror`),
write `images: P3/*/Mirror`; the wafer is then named after the `*` folder. With `recursive: true`,
a wafer's images may also lie in subfolders (P5).

## Run

`start.bat` starts the GUI. From a command prompt in the clone (after `start.bat` has set up `.venv`):

```
.venv\Scripts\python -m spiometrologyviewer.gui                                   # the GUI
.venv\Scripts\python -m spiometrologyviewer.cli --measurement "P2/With mirror"    # batch for one type
.venv\Scripts\python -m spiometrologyviewer.cli --all --skip-done                 # every type, new wafers only
.venv\Scripts\python -m spiometrologyviewer.cli --project 17013_2 --all           # another project than this PC's current one
.venv\Scripts\python tools\cluster_crops.py <project folder>\output\P2\WithMirror\<wafer> --k 8   # optional: group crops
```

On Linux, use `.venv/bin/python` and `/` in the paths.

A wafer is every folder in the type's image folder (at any depth) that directly holds at least
`input.min_images` (10) matching images; it is named after its folder. `--skip-done` skips wafers
that already have a `results.csv`. A wafer of 33 images takes about 20 s. The old form,
`cli <image folder> --out <folder> [--config ...]`, still works.

## GUI

One tab per plate; inside it, one tab per measurement type; inside that:

- **Statistics** (opens first): plots comparing the type's wafers (below).
- **Wafer map**: one wafer at a time, device by device.
- **Step-by-step tuning**: the pipeline on one image, with that type's parameters. It is only
  loaded when you first open it. Its wafer box lists every wafer with images, legacy ones too.

Types without an analysis (P1 Nanolab) have one **Browse** tab instead: pick a wafer and step through its
images.

After the plates come the **Inventory** and **Performance** tabs (below).

**Status bar** (bottom):
- **Left:** what the program is doing right now, e.g. "P4/3D profile: reading the results of
  17013_2_P4_21..." or "Opening 17013_2_P4_001_G001.lext...". The mouse pointer is busy meanwhile.
- **After it:** "Ready", followed by the last step that took longer than half a second and how long
  it took. A pause can then be traced to its cause, usually a file read from Nextcloud for the first
  time.
- **Right, in orange:** work running in the background, such as step computations in the tuning tab,
  a batch run ("Run on all images") or thumbnails being made.

**Text size** (project bar, top right):
- The size of all text and plots on this PC: 100–175 %. Changing it restarts the program.
- It is saved in `settings.yaml` as `text_scale`.
- The default is 130 % on Linux, where laptop screens are often denser than the 96 dpi X reports,
  and 100 % on Windows, which scales by itself.

## Step-by-step tuning

Goes through the pipeline one step at a time on one image: the image (with that step's result)
on the left, the step's parameters on the right. Changing a parameter recomputes and redraws
straight away; **Next step** moves on. "Show" switches between views of the step (e.g. the
flattened image, or the texture energy behind the residue threshold). Use `<` / `>` at the top
to check the same parameters on other images. Mouse wheel zooms, drag pans, double-click fits.
For "Without mirror", step 2 is **Find the lens** instead of the mirror and lens steps.

Defaults come from the type's config file; changed values are marked with their default in
orange. On the last step:

- **Save parameters...** writes them to a YAML file. Overwrite the type's file in `configs/` to
  make them its new defaults.
- **Run on all images...** runs the batch with them over all the type's wafers into its output
  folder. If some wafers already have results, it asks whether to run those again. When it
  finishes, Statistics and Wafer map reload.

Every batch run also saves the parameters it used as `config_used.yaml` next to the results.

## Tunings

Every set of parameters that is run or saved is kept as a **tuning**: a timestamped copy in
`tunings/<config name>/`, e.g. `tunings/P2_with_mirror/P2_with_mirror_20261026_101500_vit.yaml`
(time and user who made it; older ones have no user).

- Running or saving parameters identical to an existing tuning reuses its name. Anything else
  creates a new file. The `output` section (crop and thumbnail sizes) doesn't change the numbers,
  so it isn't part of the comparison.
- The batch writes the tuning's name into every row of `results.csv` (column `tuning`). Older
  results without that column are named by matching their `config_used.yaml` against the tunings.
- The tuning tab shows, at the top, which tuning the current parameters are. While you change
  them it shows "new" until you save or run them.
- **Wafer map** shows the tuning of the wafer on screen.
- **Statistics** shows:
  - the tuning under each wafer and in the summary table
  - at the bottom of the plot, which also appears in saved images, the tuning of what is plotted
  - a red warning when the ticked wafers were analysed with different tunings
- "Run on all images" also warns before you run only the new wafers when the existing ones were
  made with another tuning.

## Wafer map

**Wafer map** shows every device of one wafer at its position from
`DevicePositionMap.xlsx`, as a thumbnail of its image in a coloured frame. The device number is
the last number in the image name: `..._P2_001_COLOR2D` is device 1. Y points down by default;
tick "Flip Y" to flip it.

- **Data**:
  - The wafers are the subfolders with a `results.csv` in the type's output folder. **Wafer**
    (or `<` / `>`) picks the one shown. "Results folder..." picks another batch output folder.
  - Statistics and counts are for the wafer shown; the tolerances apply to every wafer of the type.
- **Thumbnail**: "Raw" (the image), "Result" (with detections outlined) or "Off" (plain coloured
  blocks). The bottom strip shows the device number and the failures / the chosen metric's value.
- **Colour**: each device's frame is green (pass), yellow (warn) or red (fail). The rule per metric is
  `value <= Pass` → pass, `value > Fail` → fail, anything in between → warn. Offsets and
  rotation are compared as absolute values.
- **Colour by**: "Overall" (the default) uses each device's worst status over the ticked
  metrics. You can also pick a single metric.
- **Tolerances**: one row per metric:
  - the dataset's min, mean, max and median
  - how many devices pass, warn, fail or have no data
  - the Pass and Fail cutoffs

  Changing a cutoff recolours the map (and the Statistics tab) straight away. "Save" writes the
  type's `tolerances/<type>.yaml`, which is loaded at start-up; "Reset to defaults" restores the
  built-in defaults. "Without mirror" has no offset, rotation or edge chip metrics.
- **A device**:
  - Click a device to see its values. Double-click it (or use "Open device...") to open a
    window with the result image or the raw image, all its results with their status, and
    every detected object.
  - Click an object to mark it on the image, or double-click it to zoom in. Column headers
    sort the list.
  - "Open in step-by-step tuning" loads the device's image into the first tab.

## Wafer statistics

The **Statistics** tab compares the wafers of one measurement type. On the left:
tick the wafers to include (each has a fixed colour), choose a view and the parameter. The
parameters are the tolerance metrics, every other numeric `results.csv` column, and the offsets
and rotation with their sign (`offset_x_um (signed)`). Yes/no columns such as `particles_present`
count as 1 / 0, so their mean is the share of devices.

| View | Shows |
|---|---|
| Yield bars | % (and number) of devices that pass / warn / fail per wafer, for the overall status or one metric |
| Distribution curves | Per wafer, the % of devices at or below each value; the dashed lines are the pass / fail cutoffs |
| Average wafer map | Per device position, the mean / median / max / std over the ticked wafers, or the % of wafers where it fails. Hover a square for details |
| Parameter vs parameter | One dot per device, coloured by wafer, with the Spearman rank correlation per wafer. Click a dot to see which device it is; double-click opens it |

Below the plot is a summary table per wafer (n, mean, median, std, min, max, % pass / warn / fail),
which "Export table CSV..." saves. The toolbar zooms, pans and saves the plot as an image.
Changing a tolerance in the Wafer map tab updates the plots straight away. Double-clicking a dot in
"Parameter vs parameter" shows that wafer in the Wafer map tab and opens the device.

## Inventory

The **Inventory** tab (after the plates) keeps track of the wafers and stacks. It is saved in the
project folder, so everyone sees the same inventory of a project:

| File | Content |
|---|---|
| `inventory/wafers.csv` | One row per wafer: plate, status, when it was added, who changed its status and when, its stack, notes |
| `inventory/stacks.csv` | One row per stack: its two items, status, date, who recorded it, the stack it is used in, the good and defective devices when it was recorded, notes |

The files are read again before every change and written straight away. Don't keep them open in
Excel (Windows locks open files, and saving fails).

- **Wafers**: every wafer with images or results in any measurement type. New wafers are added as
  *in stock* when the tab is opened, on "Refresh", after "Run on all images" and after a CLI batch
  (`--measurement` / `--all`).
  - Per wafer, the devices that pass / warn / fail: the worst status over the plate's measurement
    types that have results for it, with their saved tolerances. Types on another position map
    (P3 Alignment: the 5 marks) are left out. Good % = devices that don't fail.
  - Select wafers and use **Release for stacking** (passed QC; for now this is a human choice),
    **Reject** or **Back to stock**. Double-click a wafer to open it in its wafer map.
- **Plan a stack**: choose items A and B: released wafers and available stacks ("Also wafers in
  stock" adds the rest). It shows both maps and the stacked map. A stacked device is good only if
  it is good in both items, so the best pairs have their defects on the same positions
  (dark grey: overlapping defects).
  - A device is defective if it fails; tick "Count warn as defective" to include warn.
  - **Best partners for A** ranks every other item by the number of good stacked devices, then by
    overlapping defects. **Suggest pairing of all** pairs all items, best pair first (greedy).
  - Click a suggestion to show it. **Record A + B as stacked...** records it as a stack.
- **Stacks**: the stacks, with their items (substacks open inside their stack). **Add stack (stacked
  in production)...** records a stack of any two items: wafers or stacks. Its wafers become
  *stacked*, a substack gets "Used in" the new stack, and the new stack is *available* to be
  stacked again. Wafers not released yet are allowed after a warning.

Assumptions: a wafer is named after its folder (unique over the plates). Device *n* of one item
lies on device *n* of the other, all on `DevicePositionMap.xlsx`.

### Spectrometers

The **Spectrometers** tab of the Inventory tracks the finished units of each full stack. It replaces
the overview spreadsheet. Choose a stack: its units 1–33 are listed in order. The data is saved in
`inventory/spectrometers.csv`.

**Columns:**
- The same columns as the spreadsheet: Punctured?, Focus FWHM in air, Focus-to-contact distance,
  Glued?, and (where a stack has them) the curing columns.
- Then Delivered analysis, **Location/Status** and Notes.
- Values are kept as typed. Mean and Std rows sum up the numeric columns.

**Rows:**
- Units with a characterization are shown bold, with ✓.
- Rows are coloured by Location/Status, and can be filtered by it. Choose from In lab,
  Characterized, Shipped to FOSS, At FOSS, Returned or Destroyed, or type your own.
- Double-click a unit (or **Edit unit...**) to change its fields.

**Delivered analysis (right):**
- Shows every analysis of the selected unit, newest first, with its worst accuracy, fitted FWHM,
  corrected stray light and failed checks.
- Select one and **Set as delivered** (or double-click it); **Clear** removes it. The delivered one
  is marked ★.
- The Performance tab uses it in "Delivered" mode.

**Import buttons:**
- **Import .ods...** fills the empty fields from the overview spreadsheet: one sheet per stack, named
  like `17013_2_FS01`. Values already in the inventory are kept, so it can be run again.
- **Delivered from calibration folder...** reads a delivered calibration package (one folder per unit
  with its `analysis_<time>` folder). It sets the delivered analysis, and the Location/Status
  "Shipped to FOSS", where those are still empty.

## Performance

The **Performance** tab (after Inventory) sets the optical specs of the finished spectrometers,
characterized in the SPIO Spectrometer App, against every metrology parameter of the plates they
are made of. It shows how sensitive each spec is to each measured parameter.

**Setup.** Copy the spectrometer sessions from the spectrometer's `~/spio-data` (the batch folders,
e.g. `17013_2_FS01`) to a folder next to the plates, and name it in `project.yaml`:

```yaml
spectrometer:
  data: ../Spectrometer          # relative to the project folder
  id_pattern: '^(?P<stack>.+_FS\d+)_U(?P<unit>\d+)'   # 17013_2_FS01_U06DG -> stack 17013_2_FS01, unit 6
```

Every `results.json` below `data` is read. The raw frames of a session are skipped, so this is
quick. Of each unit, the newest analysis of its newest session counts (sorted by their timestamped
folder names, as in the spectrometer app). With **Analysis: Delivered** (above the units), a unit's
delivered analysis is used instead, as picked in Inventory > Spectrometers. Units without one keep
their newest, and the table's Analysis column says which was used.

The **focus-to-contact distance** (Inventory > Spectrometers) is in the tab twice:
- as a parameter ("Spectrometer: Focus-to-contact distance"), to see how it relates to the specs;
- as a spec, to see which plate parameters relate to it.

It is not correlated with itself.

**Specs evaluated** (`performance.SPECS`):

| Spec | From `results.json` | Limit line |
|---|---|---|
| Wavelength accuracy mean / std / worst | `accuracy_nm` | worst: < 0.2 nm |
| Wavelength repeatability mean | `repeatability_nm.mean` | < 0.05 nm (the spec is for the worst line) |
| Resolution FWHM mean / std / worst | `fwhm_fit_nm`: the fitted line widths, as in the resolution check | worst: < 10 nm |
| Stray light uncorrected max | `straylight.max_percent` | – |
| Notch filter absorbance max (uncorrected) | `notch.absorbance_max` (higher is better) | – |
| SNR at max and at 1050 nm | `snr.max`, `snr.at` (1049 nm) | > 100, > 30 |
| SRM 2065 976 nm error | check `srm_976_nm` | its certificate uncertainty |
| Measurement points max / min | `pixel_distance_nm` | max: < 1 nm/px |

Analyses made before the fitted FWHM existed (e.g. 17013_2_FS01_U19DG of 19 Nov) have no fitted
widths, so their FWHM is left empty. Run the analysis again in the spectrometer app to fill it in.
The exported CSV also has every check's value from `results.json`, as `check:<name>`.

**Linking a unit to its plates.**
- The unit number is the device number on every plate of the stack.
- The plates come from the Inventory: the stack's top-level row in `inventory/stacks.csv` (e.g.
  `17013_2_FS01_P12345`), followed down to its wafers.
- A stack that isn't recorded there gets no plate data. Record it in the Inventory tab and the tab
  reloads. A note lists such stacks.
- Results kept under the stack's own name (Full Stack layer thicknesses: `17013_2_FS01`) are used
  either way.

**Views.**

| View | What it shows |
|---|---|
| Sensitivity matrix | The Spearman rank correlation of each parameter (rows) with each spec (columns), with the number of units under it. The rows are the strongest parameters for the selected spec (boxed). Click a cell for that pair. |
| Ranking for one spec | The parameters ordered by the strength of their correlation with the spec. Click a bar for that pair. |
| Parameter vs spec | One point per unit, coloured by stack and labelled `FS01-U06`. Shows the spec limit (dotted) and the parameter's pass / fail cutoffs (dashed). |

**Filters and table.**
- Filter the parameters by plate and by "Only those with tolerances". Untick units to leave them
  out, e.g. a unit whose characterization is not valid.
- "Min. units" (default 4) hides correlations over fewer units: with 3 units a rank correlation can
  only be ±1 or ±0.5.
- The table lists the units, their failed checks and their wafers. **Export joined table CSV...**
  writes everything in one row per unit.
- The same is available without the GUI:
  `python -m spiometrologyviewer.performance --csv joined.csv --spec fwhm_max_nm`.

With a few units, a correlation only says where to look. Check the scatter, and wait for more
units before you trust it.

## Output

| File | Content |
|---|---|
| `output/<plate>/<type>/wafers.csv` | The wafers of the last run, with their image folders. The files below are in `output/<plate>/<type>/<wafer>/` (shortened to `output/` here) |
| `output/results.csv` | One row per image: `dirt_coverage_inner_pct`, `dirt_coverage_edge_pct`, counts and `*_present` flags for particles / fibres / residue / edge chips, `saturated_pct_inner`, and the alignment columns below. Without a mirror: `lens_area_mm2` and only the lens columns, no edge chips |
| `output/objects.csv` | One row per detected object: class from the rules, features, and an empty `label` column for you to fill in |
| `output/overlays/*.png` | Each image with detections outlined: red = particle, blue = fibre, magenta = residue, orange = edge chip, cyan = unknown. Bright green = analysed area, yellow = inner/edge boundary, hatched = overexposed |
| `output/crops/*.png` | One crop per object, named `<object_id>.png` |
| `output/thumbs/*.jpg`, `output/thumbs_result/*.jpg` | Small raw / result images for the wafer map (`output.thumb_px`) |
| `output/plots/*.png` | P4: per lens, R vs aperture, the radial residual profile, the Zernike terms and the mean stitch tile ("Plots" in the device window). P2 3D: residual profiles along and across the off-axis direction instead of R. With a master, a third column: the difference map to the master and its profiles |
| `output/<plate>/<type>/master_cache/*.npz` | 3D profiles with a master: each master scan analysed with this type's parameters (binned leveled heights and its results row), named after the scan and a hash of the parameters; delete to redo |
| `output/clusters/*.png` | Crop grids per feature cluster (from `cluster_crops.py`) |
| `output/config_used.yaml` | The parameters this run used (its tuning is the `tuning` column of `results.csv`) |

### Alignment columns (`results.csv`)

| Column | Meaning |
|---|---|
| `offset_x_um`, `offset_y_um` | Mirror centre minus lens centre, in image axes: **+x = mirror right of the lens centre, +y = mirror below it** |
| `offset_um` | Length of that offset |
| `mirror_cx_px`, `mirror_cy_px`, `lens_cx_px`, `lens_cy_px` | The two centres in image pixels |
| `lens_diameter_um`, `lens_found` | Fitted lens (outer edge of the dark round lens) |
| `mirror_angle_deg` | Mirror rotation against the image axes |
| `lens_ring_offset_um` | Quality check: centre of the thin bright ring inside the lens, fitted separately, vs the lens centre. Normally 0–3 um; much more means one of the fits went wrong |

The mirror centre is the middle of the fitted rectangle. For images where a mirror side was placed
from the expected size (`mirror_sides_from_size`), the centre along that axis relies on
`mirror.size_um`, so it is less certain.

## How it works

1. Mask the burned-in green/yellow grid and scale bar, then fill those pixels in.
2. Fit the mirror rectangle from log-brightness edges. The mirror is the innermost edge going
   out from the centre. If an edge is lost in shadow, it is placed using the known mirror size
   (`mirror.size_um`; reported in `mirror_sides_from_size`).
3. Fit the round lens: on 720 rays from the mirror centre, the strongest dark-to-bright step is
   its outer edge; a circle is fitted while dropping outliers (reflections, dirt, cables).
   The mirror centre minus the lens centre gives the alignment offset.
4. Leave out of the analysis: the bevel rim (`border_ignore_um`), the chamfered corners
   (`corner_exclude_um`), and reflection arcs from the housing plus their shadows.
5. Even out the lighting (`ratio = image / background`). Dark objects are `ratio < dark.t_ratio`.
6. **Residue**: fine relief texture (band-pass energy) and dense clusters of small dark blobs.
   **Edge chips**: dark notches reaching `edge_chip.min_depth_um` into the mirror outline.
   **Fibre vs particle**: by elongation and skeleton shape.

All thresholds are in the type's config file.

### P3

Every step below has its own step in the tuning tab, with its parameters and views.

**Alignment** (5 marks per wafer):
1. **Line patterns**: thin bright lines (top-hat filter) and thin dark lines (black-hat filter).
   Only long straight vertical and horizontal pieces are kept, so dirt, rings and the white
   square drop out. Dark lines are bridged where a bright line crosses them. The line positions
   come from the column and row profiles.
2. **Offset**: each pattern is mirror-symmetric about its centre. The centre is the position that
   most of its lines have a mirror partner about, so missing or extra lines hardly matter.
   - `offset_x_um`, `offset_y_um` = dark centre − bright centre (+x right, +y down in the image).
   - `fit_quality` = the smallest share of lines that found a partner. `offset_ok` = no when it
     is below `lines.min_quality`.
3. **Dirt**: the lines are filled in from their surroundings, so dirt crossing a line stays one
   piece. The background is the lower of a median along x and one along y, which keeps the shaded
   channels between close lines out of the dirt. Dark objects are then classed as:
   - **ring**: a droplet or bubble rim, whose outline encloses much more than itself
   - **fibre**
   - **particle**
   - **stain**: a broad, faint darkening

   Dirt is reported inside the mark (`dirt_coverage_mark_pct`) and outside it.

**Grating**:
- **Region**: the dark olive area. The light background and the overexposed white rectangle
  drop out.
- **Dark objects**: cores below `dark.t_ratio`, grown into touching fainter pixels, so a comet
  keeps its tail. Long thin ones are **streaks**, the rest **particles**. Objects touching the
  edge of the grating are dropped (the shading along it).
- **Discoloured spots**: colour difference from the grating's median colour in hue and saturation
  only (Lab a/b, so shading doesn't count), smoothed. Clean grating stays below about 5; the
  green and blue spots reach 15–30.

**Mirror**:
- **Region**: the cream square, found by colour (blue at least `mirror.min_blue_ratio` of red).
  Its sides are where the share of mirror-coloured pixels per column or row drops, so the gold
  strip and pale patches on it are left out.
- **Dark objects**: as for the grating. Objects at least `large_min_diam_um` wide or
  `large_min_length_um` long (largest extent) are **large defects** (fibres, flakes, debris);
  the rest are **particles**.
- **Mirror width**: `mirror_width_um` varies along the wafer (about 1610–1740 µm, height 2080 µm),
  because the strip covers more or less of the mirror.

The grid overlay on P3 Grating and Mirror is found by its colour relative to the surroundings
(`overlay.local_px`), because the mirror itself is yellowish.

### P4 3D profile

One LEXT `.lext` scan per lens (Evident OLS5500, 20x objective, 9 x 9 stitched tiles; a TIFF with
the height map, the laser intensity and an invalid-pixel mask). Lengths are µm, residual heights nm.

1. **Load**: the height map in the file's own scale (`HeightDataPerPixelX/Y/Z`), times our
   **calibration factors**: from a LEXT CSV export in the wafer folder (its header has
   `X Calibration  = ,100.697519,` etc.; only the header is read) if there is one, else
   `calibration:` in the config (now X 100.697519 %, Y 100.516137 %, Z 100 %). R scales with the
   square of the lateral factor, so these matter: +0.6 % laterally is +1.2 % in R. The factors and
   their source go into `results.csv` (`cal_x_pct`, `cal_y_pct`, `cal_z_pct`, `cal_source`).
   The map is binned (`bin_px` 4, ~3.9 µm), and pixels far off their neighbours (the steep rim)
   are left out.
2. **Level**: a plane fitted to the corners outside the lens (beyond `level.corner_radius_um` from
   the scan centre), with outliers clipped, is subtracted (`tilt_x_pct`, `tilt_y_pct`, `corner_rms_um`).
3. **Lens**: the rim is the lowest point along 360 rays from the apex, fitted with a circle
   (`lens_diameter_um`, `rim_roundness_um`, ±~10 µm), `sag_um` = apex − rim. The analysed aperture
   ends `lens.edge_margin_um` inside the rim (`aperture_um`).
4. **Sphere**: geometric least-squares sphere fit (shortest distance of each point to the sphere,
   robust to outliers) to `sphere.fit_frac` (0.9) of the aperture radius: `roc_um`, and
   `roc_dev_pct` vs `nominal_roc_um` (16198). **R vs aperture**: the centre is kept and R is refitted
   to 10 %, 20 %, … 100 % of the aperture radius (`roc_10pct` … `roc_100pct`); a flat curve means a
   spherical lens, `roc_spread_pct` = max − min from 30 % on. A conic fit gives `conic_roc_um` and
   `conic_k` (0 = sphere).
5. **Shape**: the residual to the sphere (normal to it; `residual_rms_nm`, `residual_pv_nm`) is split
   into Zernike terms over the aperture (Noll, up to `zernike.n_max` 6): `astig_nm` (saddle / warp),
   `coma_nm`, `trefoil_nm`, `spherical_nm` (rms values), all of them together `lowfreq_rms_nm`, and
   the rest `midfreq_rms_nm` (stitching, defects, noise).
6. **Stitching**: the tile period is the strongest repeat of the residual's structure (2D
   autocorrelation), searched around the tile step in the scan's `matl.omp2info`. Folding the residual
   with it averages all tiles into one mean tile; its rms is `stitch_rms_nm`, the error every tile
   shares. Each tile also has its own offset and tilt, which this does not capture.
7. **Bumps and pits**: local deviations from the residual (grey-level top-hat over
   `defect.window_um`) higher / deeper than `defect.min_height_nm` (`bump_count`, `pit_count`,
   `bump_max_height_nm`, `pit_max_depth_nm`, `defect_max_nm`). They are in `objects.csv` with
   `height_nm`.

The result image is the residual map (red above the sphere, blue below; scale in the text at the
bottom left) with bumps outlined black and pits white.

### T4 lens (templates)

One LEXT laser-intensity image per device (`*_G001_I.tif`, grey, 1 µm/px), the lens filling the image.
Only particles and defects are measured: the lens is found just to know what to analyse.

1. **Find the lens**: as for P2 without mirror (outer edge of the dark lens, then the thin bright ring
   inside it), searched from the image centre. The analysed disk ends `lens.inner_margin_um` inside the
   ring. A disk of `lens.apex_exclude_um` around the apex, with its concentric measurement rings, is left out.
2. **Lighting**: the background is a median over `illumination.median_um`. Unlike a smooth background,
   it follows the step at the 2 × 2 stitching seam. The **noise map** is the local spread of
   image / background. The dark outer zone is grainy (noise ~0.08 against ~0.017 inside), so the outer
   `edge_band_um` is reported separately.
3. **Dark objects**: a core is below `dark.t_ratio` and also more than `k_noise` × the local noise
   below 1, so the grain doesn't count. Cores grow into touching fainter pixels. Holes up to
   `fill_holes_um2` are filled, so a defect that shows only its dark outline isn't taken for a fibre.
4. **Classes**: long and thin = **fibre** (also scratches), at least `large_min_diam_um` wide or
   `large_min_length_um` long = **large defect**, the rest **particle**.

`results.csv` has the dirt coverage of the inner area and of the edge band, the count and largest size
per class, `noise_inner` / `noise_edge`, and `lens_found` as a check.

### P2 3D profile (off-axis parabola)

The P2 mirror is an off-axis parabola (OAP) coated on an imprinted dome, ~2 mm across and ~64 µm high
in a recess. The same LEXT scans as P2 With mirror are used, but their height map (0.625 µm/px, binned
4 × 4 to 2.5 µm). Load, level, rim, stitching and bumps / pits are those of P4 (with the dome's radii:
`level.corner_radius_um` 1250, `lens.rim_search_um` 750–1150; the apex the rim search starts from is
found after smoothing by `lens.apex_smooth_um` 50 µm, as particles up to 40 µm tall sit on some
domes). Then:

1. **OAP fit**: the design surface, with x along the off-axis direction,

   sag(x, y) = −x cot θ + csc²θ · (2 √(Pf (Pf + Pf cos 2θ − 2 Xof sin θ)) − √(4 Pf² − y² + (4 Pf² + y²) cos 2θ − 8 Pf (x + Xof) sin θ)) / √2

   (`oap3d.oap_sag`; 17013_2: Xof 2411.54 µm, Pf 3507.72 µm, θ −0.32914 rad, from `project.yaml oap:`)
   is fitted as z = z0 − sag(u, v), (u, v) the scan coordinates around the vertex (x0, y0) turned
   by φ, to `oap.fit_frac` of the analysed disk (robust least squares). The **design fit** frees only
   x0, y0, z0, φ (from `oap.rotation_deg` 0: all 17013_2 masters and plates are within ±3°;
   `oap.rotation_search` also tries 7 more starts 45° apart, but then a wrong 180° solution can win): `oap_rot_deg`, `vertex_dx_um` / `vertex_dy_um`
   (vertex − rim centre), `design_fit_rms_nm`. The **free fit** also frees Pf and θ: `oap_pf_um`,
   `pf_dev_pct`, `oap_theta_mrad`, `theta_dev_mrad`, `free_fit_rms_nm`. Xof stays at the design value
   (`oap.free_xof`): with a free vertex it changes the fit hardly at all. No tilt is fitted
   (`oap.fit_tilt`): the map is leveled on the corners already, and for a curved surface a tilt is
   nearly the same as a shift of the vertex, which then wanders by hundreds of µm.
2. **Shape**: the residual to the free fit (vertical, nm) on the disk (`residual_rms_nm`,
   `residual_pv_nm`, the Zernike terms as for P4) and in the **mirror rectangle** (`mirror.size_um`
   1213 × 1630 µm; its corners stop `oap.rect_rim_margin_um` inside the rim: `residual_rect_rms_nm`,
   `residual_rect_pv_nm`, `rect_valid_pct`). The rectangle sits on the coated mirror, which is much
   brighter than the bare polymer in the laser intensity: the largest bright patch inside the rim
   (Otsu threshold), if its size is within `oap.mirror_size_tol_pct` of the design (`mirror_found`,
   `mirror_dx_um` / `mirror_dy_um` from the rim centre, `mirror_angle_deg`, `mirror_w_um`,
   `mirror_h_um`). Otherwise (the uncoated masters) it is centred on the rim, turned by
   `oap.mirror_angle_deg`. On 17013_2_P2_13 the mirror sits ~(−80, +80) µm off the dome's centre.
   The coating is ~0.2 µm thick: it shows as a step in the residual on the disk and in the difference to
   the (uncoated) master, but not inside the rectangle. `oap.fit_in_rect` fits only the rectangle. The residual to the design fit: `residual_design_rms_nm`,
   `residual_design_rect_rms_nm`.

The result image is the residual to the free fit, with the mirror rectangle (cyan) and the fitted
vertex (magenta).

### Master comparison

The P2 mirrors and the P4 lenses are replicated from masters (Master2, Master4), and the replicas keep
the master's orientation and polarity. A plate scan is compared with the master scan of the same device
number (`17013_2_P4_007_G001` with `17013_2_M4_007_G001`):

1. The master scan is analysed with **the plate's parameters** (so both are fitted the same way), except
   the master's own design values (its nominal R, `lens.master_roc_um`), and cached in
   `output/<plate>/<type>/master_cache/`. A change of parameters analyses the masters again.
2. **Parameter changes** (plate − master): P4 `master_roc_um`, `d_roc_um`, `d_roc_pct`, `d_conic_k`,
   `d_sag_um`, `d_lens_diameter_um`, `d_residual_rms_nm`, `d_astig_nm`, `d_coma_nm`, `d_spherical_nm`;
   P2 `master_pf_um`, `d_pf_um`, `d_pf_pct`, `d_theta_mrad`, `d_rot_deg`, `d_vertex_dx_um` / `dy`,
   `d_sag_um`, `d_residual_rms_nm`, `d_residual_rect_rms_nm`, `d_residual_design_rms_nm`, `d_astig_nm`,
   `d_coma_nm`. P4 against the design: `master_nominal_roc_um`, `d_roc_design_pct` = the change of R by
   design (16.198 vs 15.546 mm: +4.19 %) and `d_roc_vs_design_pct` = the measured change beyond it
   ((R / R_master) / (16.198 / 15.546) − 1: positive = the replica shrank more than designed).
3. **Residual to the master**: the master's leveled height map is moved onto the plate's (the plate's
   shift against the master, rim centres on each other, `master_dx_um` / `master_dy_um`, and its turn
   `master_rot_deg`, same signs as `d_vertex_*` / `d_rot_deg`; P4 without rotation, a sphere has no
   direction), scaled in height (`height_vs_master_pct` = plate / master
   − 100 %: negative = the plate is flatter, e.g. shrinkage) and given a piston by least squares over
   the analysed area (outliers dropped). The rest is the plate's error with respect to its master:
   `to_master_rms_nm`, `to_master_pv_nm` (P2 also `to_master_rect_rms_nm`), its Zernike terms
   `to_master_focus_nm`, `to_master_astig_nm`, `to_master_coma_nm`, and without them
   `to_master_midfreq_rms_nm`. `master.fit_rotation`, `fit_scale`, `fit_tilt` and `flip` (a mirrored
   replication) set what is fitted. `master_image` names the master scan; it is empty when there is none.

The tolerances of the comparison start disabled (out of the overall colour) until set from a few wafers.

### P1 aperture and slit, P5 mirror

The rectangle is found anywhere in the image and each side is followed line by line: the edge is where
the signal is halfway between the levels just outside and just inside. A straight line through those
points gives the size (`width_um` along x, `length_um` along y, and their deviation from the design
value). The scatter around the line is the edge roughness (`edge_rms_um`, without defects), and a stretch
further from the line than `defect_um` is an `edge_defect`.

The burned-in grid hides the pixels under it. A side under a grid line is bridged and flagged
(`edge_hidden`, up to about 1 px off). On P5 the red and green channels are clipped on the mirror
(`clipped_pct`), so its surface is judged on blue only.

### Full Stack layer thicknesses

Ported from ThicknessImageProcessor (`fullstack.py`, algorithms in `fullstack_profiles.py`). One
stitched LEXT cross-section per device, about 1000 x 16000 px; the layers run horizontally. The image is
levelled (the shear that gives the sharpest row profile). The glass is speckled with vertical streaks and
glue and polymer are smooth, so a texture profile per row finds the six glass plates. Inside each
interface the layer boundaries are thin dark lines: polymers lie between the deepest of them, and glues
between a rising and a falling edge of the vertical intensity gradient (a glue too thin for a light
interior is the dark band itself). P3_Polymer and P3P4_Glue are measured together. Each glass runs
between the layers next to it. The layer list (top to bottom) is `layers:` in `configs/FS_thickness.yaml`.

`results.csv` has per layer `<layer>_px` and `<layer>_method` (glass / lines / edges / dark band),
`stack_px`, `tilt_deg` and `missing_layers`. The images carry no scale, so thicknesses are in px until
`um_per_px` is set in the config. That adds `<layer>_um`, `stack_um`, and with a design thickness in
`project.yaml` (`full_stack: nominal_um: {P2_Polymer: 20, ...}`) `<layer>_dev_um`, which the tolerances
look at (switch them on in the wafer map). Until then the wafer map is coloured by missing layers only.
The result image is drawn at half width and saved as JPEG (a full-size PNG is about 30 MB); the wafer
map thumbnails are the squeezed stack (Raw) or a table of the layers (Result).

## Known limits

- In the overexposed centre (hatched, 20–80% of the inner area) faint residue cannot be seen,
  so residue numbers are a lower bound there. Dark particles are still found.
- Smallest reliable object ≈ 5 µm (2 px at 2.51 µm/px).
- Residue area is the *affected area* (a closed outline), not the exact material pixels.
- Droplet fields with widely spaced droplets can come out as several "particles".
- Dirt touching a corner triangle or a reflection arc is not counted.
- With mirror: tuned on wafer `17013_2_P2_08`. On wafers where the mirror sits far off-centre,
  its edge can be hidden behind the dark lens rim and the fit can go wrong (check devices with a
  large offset in their result image).
- Without mirror: only the analysed area is set up (the disk inside the lens's bright ring, minus
  `lens.inner_margin_um` = 60 um, which keeps the dark band along the ring out). The detection
  thresholds are still the mirror's; faint dark specks on the lens are missed at `dark.t_ratio`
  0.6, so this type still needs a tuning pass.
- P3: first defaults, set by eye on contact sheets of all three wafers, not against labelled data.
  - **Alignment**: the offset was checked against the line positions on all 15 marks. Rings cut
    in two by a line can come out as fibres. Very faint stains (such as the blurred brown spot on
    19 / mark 1) are just at the threshold.
  - **Grating**: faint green hazes below the colour-difference threshold are not counted as
    discoloured.
  - **Alignment wafer map**: shows the marks in a row until `AlignmentMarkPositions.xlsx`
    (columns Position, X, Y, like `DevicePositionMap.xlsx`) is added.
- T4 lens: first defaults, set by eye on wafers 17013_02_T4_08 … 12; the tolerances are provisional.
  Only dark objects are found, not bright ones. In the grainy outer zone only clearly dark objects
  count. The same defects are found on device 31 (and on device 1) of several wafers: they probably
  come from the master.
- Batch runs skip an image that can't be read (e.g. a truncated file, 17013_02_T4_09 device 26) and
  say so. That device has no data on the wafer map.
- P2 and P4 3D profiles scan the convex outer side of the metal, but the optically active surface
  is the concave inner side. The two are the same only up to variations in coating thickness. P2 could be
  scanned from the back side (through the glass and polymer: heights then need a calibrated
  refraction factor), which isn't implemented yet (ToDo.txt); P4 can't.
- P4 3D profile: first defaults, checked on a synthetic lens (R, tilt, astigmatism, a bump and a
  stitch ripple are recovered to < 0.01 % / a few %) and on wafer `17013_2_P4_26`.
  - The apex of every scan shows concentric rings (a measurement effect of the laser microscope on
    the smooth apex) and the centre sits ~200 nm below the sphere; R fitted to small apertures
    (10–20 %) is therefore unreliable. `lens.apex_exclude_um` leaves a disk around the apex out.
  - The stitching measure is the pattern all tiles share; per-tile offsets and tilts are not
    modelled, so `stitching.remove` (subtract the mean tile before looking for defects) is off.
  - A regular grid of small marks (about every 530 µm) is counted as pits; whether they are on the
    lens or come from the microscope is not known yet.
  - Peak memory ~1.3 GB per scan (the full-resolution file is read before binning).

## Building labels → a trained model

1. Fill in `label` in `objects.csv` (look at `crops/` or the `clusters/` grids). A good
   starting point is to correct the rule class, and add new names for things that keep recurring
   (e.g. `droplet`, `rod`).
2. With about 30–50 labels per class, train a random forest on the same feature columns and
   swap it in for `classify.classify_dark`.
3. Much later, a CNN or segmentation model can be trained, using these masks as starting
   annotations.
