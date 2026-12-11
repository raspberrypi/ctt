# CTT CLI

The command-line tuning tool. Takes a directory of DNG calibration images and
produces a JSON tuning file for the PiSP or VC4 ISP platforms. See
[Installation](installation.md) first.

## Usage

### Full calibration

```bash
python3 -m ctt -i <image_dir> [-o <output_dir>] [--name <name>] [-t pisp] [-t vc4] [-c config.json]
```

All outputs (JSON tuning file, log file, Macbeth chart PNGs) are written to the
output directory. If `-o` is not specified, the current directory is used.

Output filenames are `<name>_<target>.json` and `<name>_<target>.log`. If
`--name` is not specified, the name is derived from the input directory. You
can pass `-t` multiple times or use a comma-separated list (e.g. `-t pisp,vc4`).
If no `-t` is given, both targets are run (e.g. `imx219_pisp.json` and
`imx219_vc4.json`).

### ALSC-only calibration

```bash
python3 -m ctt --alsc-only -i <image_dir> [-o <output_dir>] [-t pisp] [-t vc4]
```

### Colour-only calibration (AWB + CCM)

```bash
python3 -m ctt --colour-only -i <image_dir> [-o <output_dir>] [-t pisp] [-t vc4]
```

### Black-level-only calibration

Measures the sensor black level from dark frames (`dark_<n>.dng`, captured with
the lens cap on / no light) and writes it to `rpi.black_level`:

```bash
python3 -m ctt --blacklevel-only -i <image_dir> [-o <output_dir>] [-t pisp] [-t vc4]
```

### Update an existing tuning file

Re-run calibrations using an existing file as a template. The target (pisp or
vc4) is read from the tuning file; do not use `-t` with `--update`. The file is
updated **in place**.

```bash
python3 -m ctt -i <image_dir> --update <existing.json>

python3 -m ctt -i <image_dir> --update <existing.json> -o <output_dir> --name imx219
```

With `--alsc-only`, `--colour-only` or `--blacklevel-only`, only that section is
re-calibrated; all other algorithm blocks in the file are left unchanged.

```bash
python3 -m ctt --alsc-only -i <image_dir> --update <existing.json>
```

### Use a custom template

```bash
python3 -m ctt -i <image_dir> -o <output_dir> -t pisp --template my_base.json
```

### Convert between VC4 and PiSP

Interpolates the ALSC grids, swaps the denoise block (`rpi.denoise` <-> `rpi.sdn`)
and the AGC metering weights for the target's defaults, and leaves the calibrated
values (black level, lux, noise, GEQ, AWB, CCM) untouched. Converting to VC4 also
flattens a multi-channel AGC to its first channel and drops the PiSP-only
`rpi.cac`, `rpi.hdr` and `rpi.nn.awb` blocks. Converting to PiSP does not add
those blocks; run a calibration for the PiSP target to get them.

```bash
python3 -m ctt --convert -t pisp input_vc4.json output_pisp.json
python3 -m ctt --convert -t vc4 input_pisp.json                    # in-place
```

### Prettify a tuning file

```bash
python3 -m ctt --prettify [-t pisp|vc4] <input.json> [output.json]
```

## Options

| Flag | Description |
|------|-------------|
| `-i`, `--input` | Calibration image directory |
| `-o`, `--output` | Output directory (default: current directory) |
| `--name` | Base name for output files (default: derived from input directory) |
| `-t`, `--target` | Target platform(s): repeat for multiple (e.g. `-t pisp -t vc4`) or use `-t pisp,vc4`. Default: both. |
| `-c`, `--config` | Configuration file (see below) |
| `--template` | Custom template JSON file |
| `--update` | Existing tuning file to update in place (target taken from file; cannot use `-t`) |
| `--plot` | Show matplotlib debug plot for algorithm (e.g. `awb`, `alsc`, `geq`, `noise`). Can be repeated or comma-separated. |
| `--alsc-only` | Run only ALSC (lens shading) calibration |
| `--colour-only` | Run only AWB and CCM calibrations |
| `--blacklevel-only` | Run only the black level measurement (requires dark frames) |
| `--convert` | Convert tuning file between VC4 and PiSP |
| `--prettify` | Prettify an existing tuning file |

## Configuration file

An optional JSON config file controls calibration behaviour. See
`ctt/data/config_example.json` for the full set of options:

```json
{
    "disable": [],
    "plot": [],
    "alsc": {
        "do_alsc_colour": 1,
        "luminance_strength": 0.8,
        "max_gain": 8.0
    },
    "awb": {
        "greyworld": 0
    },
    "blacklevel": -1,
    "macbeth": {
        "small": 0,
        "show": 0
    },
    "ccm": {
        "matrix_selection": "average",
        "test_patches": [1, 2, 5, 8, 9, 12, 14],
        "flare_compensation": 1
    },
    "gamma": {
        "target": "sRGB"
    }
}
```

- **disable** - List of algorithm keys to skip (e.g. `["rpi.noise"]`)
- **plot** - List of algorithm names for matplotlib debug plots. Use short names (`awb`, `alsc`, `geq`, `noise`) or full keys (`rpi.awb`, etc.). Supported: **rpi.awb** (colour curve hatspace + dehatspace), **rpi.alsc** (3D vignetting surfaces), **rpi.geq** (fit and scaled fit), **rpi.noise** (per-image noise fit). Can also be set via `--plot` on the command line.
- **alsc.do_alsc_colour** - Enable colour shading calibration (default: 1)
- **alsc.luminance_strength** - Luminance correction strength, 0.0-1.0 (default: 0.8)
- **alsc.max_gain** - Maximum lens shading gain (default: 8.0)
- **awb.greyworld** - Use grey world AWB instead of Macbeth-based (default: 0)
- **blacklevel** - Override black level; -1 to auto-detect (default: -1)
- **macbeth.small** - Use small Macbeth chart detection (default: 0)
- **macbeth.show** - Display detected Macbeth chart (default: 0)
- **ccm.matrix_selection** - Delta E statistic the CCM fit minimises: `average` (default), `maximum`, or `patches` (sum over `test_patches`)
- **ccm.test_patches** - Macbeth patch indices used by the `patches` selection (default: `[1, 2, 5, 8, 9, 12, 14]`)
- **ccm.flare_compensation** - Co-fit a scalar stray-light offset with each CCM so uniform veiling flare on the calibration scene does not distort the matrix; the offset itself is never written to the tuning (default: 1). The fitted flare is logged and reported in the metrics (`flare_pct`, and per-patch `de_flare` for the flare-discounted accuracy); a warning is raised when it exceeds 1.5% of full scale, which usually means the chart needs a darker surround or should fill more of the frame.
- **gamma.target** - Target transfer function the gamma verification reports against: `sRGB` (default), `rec709`, `rec2020`, or a power law `power:<n>` (e.g. `power:2.2`). Diagnostic only - the gamma curve is never tuned.

## Calibration images

The tool looks only in the **root** of the input directory and uses **`.dng`
files only** (no subdirectories, no JPEGs).

- **ALSC images**: Filenames containing `alsc` and a colour temperature (e.g. `alsc_3000k_0.dng`). Uniform flat-field images at multiple colour temperatures.
- **Macbeth images**: Filenames must encode colour temperature and lux in the form `...<temp>k_<lux>l.dng` (e.g. `d65_5858k_1344l.dng`). Images of a Macbeth ColorChecker chart for AWB, CCM, noise, lux, and GEQ.
- **Dark frames**: Filenames containing `dark` (e.g. `dark_0.dng`), no other tags needed. Zero-light captures (lens cap on) used to measure the sensor black level; the measured value replaces the DNG metadata value throughout the run. Capture several at different shutter/gain settings to check black level stability against exposure.

If a file is skipped (e.g. missing colour temp/lux in the filename, or Macbeth
chart not found in the image), the tool prints a short message (e.g. colour
temp/lux not in filename, or Macbeth not found) with the filename.

Images are reduced at load to the statistics their calibrations use, so memory
use scales mainly with the number of Macbeth images (or burst groups) rather
than the total file count. ALSC frames keep only their grid cell means and dark
frames their channel statistics. A Macbeth image holds roughly 2 bytes per
pixel, or 4 per pixel for a burst group. As a guide, a 50 MP sensor with 8
Macbeth burst groups, 20 ALSC frames and 5 dark frames peaks at about 3 GB.

## Calibrations performed

| Algorithm | Key | Description |
|-----------|-----|-------------|
| Black level | `rpi.black_level` | Sensor black level measured from dark frames |
| ALSC | `rpi.alsc` | Lens shading correction (colour and luminance) |
| AWB | `rpi.awb` | Auto white balance calibration |
| CCM | `rpi.ccm` | Colour correction matrices per illuminant |
| CAC | `rpi.cac` | Chromatic aberration correction (PiSP only) |
| Noise | `rpi.noise` | Noise profile characterisation |
| Lux | `rpi.lux` | Lux level calibration |
| GEQ | `rpi.geq` | Green equalisation threshold |
| Gamma | _(none)_ | Tone-curve verification - measures the achieved tone response against a target; reports to metrics only, never tunes |
