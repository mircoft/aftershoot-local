# Aftershoot2

Lokálny nástroj na automatický výber fotiek (culling), aplikáciu LUT a export do JPG. Beží na Windows s voliteľnou podporou NVIDIA GPU cez TensorFlow (analýza výrazu tváre).

## Čo robí

1. **Culling** — skenuje priečinok s fotkami a rozdelí ich na dobré / zlé:
   - **Rozmazanie** — Laplacian variance (OpenCV)
   - **Exponovanie** — pod-/preexponovanie a orezané tiene/svetlá
   - **Výraz tváre** — knižnica FER (angry, disgust, fear, prekvapenie bez úsmechu → zlé; happy a sad → povolené = smiech/plač)
2. **Zlé fotky** — presun do `output/rejected/` (alebo kópia s `--copy-rejected`)
3. **Dobré fotky** — voliteľný `.cube` LUT, export JPG do `output/selected/`
4. **Report** — `output/report.json` s dôvodmi zamietnutia

## Požiadavky

- Windows 10/11
- Python 3.10–3.12
- Odporúčané: NVIDIA GPU + [CUDA ovládače](https://developer.nvidia.com/cuda-downloads) pre rýchlejšiu detekciu tvárí

## Inštalácia

```powershell
cd C:\Users\Mirco\Projects\Aftershoot2
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### NVIDIA GPU (voliteľné)

Analýza výrazu (FER/TensorFlow) na **natívnom Windows** od TensorFlow 2.11+ väčšinou beží len na **CPU**. Pre GPU zvážte WSL2 + CUDA alebo experimentálny TensorFlow-DirectML plugin.

Blur a exponovanie (OpenCV) sú rýchle na CPU; GPU nie je nutné pre základný culling.

## LUT / preset

- Vložte svoj `.cube` súbor do `presets/` alebo uveďte cestu cez `--lut`.
- Ak `--lut` neuvediete a v `presets/` je práve jeden `.cube`, použije sa automaticky.
- Lightroom `.xmp` presety zatiaľ nie sú podporované — použite export LUT ako `.cube`.

## Použitie

```powershell
# Fotky v .\photos, výstup do .\output, vlastný LUT
python main.py --input .\photos --output .\output --lut .\presets\moj_lut.cube

# Bez analýzy tváre (rýchlejší beh)
python main.py --input .\photos --output .\output --skip-faces

# Zlé fotky kopírovať namiesto presunu
python main.py --input .\photos --output .\output --copy-rejected

# Jemnejšia kontrola ostrosti (nižšie = prísnejšie)
python main.py --input .\photos --output .\output --blur-min 120 -v
```

### Výstupná štruktúra

```
output/
  selected/     # JPG po LUT
  rejected/     # zamietnuté originály
  report.json   # súhrn a metriky
```

## Podporované formáty

`.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff`, `.webp`

## Obmedzenia (MVP)

- Výraz tváre je heuristika nad modelom FER, nie profesionálny retušér.
- RAW súbory nie sú priamo podporované — najprv export do JPG/PNG.
- Jedna 3D LUT (.cube); žiadna lokálna úprava ako v Lightroome.
- Prvé spustenie s FER stiahne modely (internet).

## Ďalšie kroky

- Doladiť prahy v `aftershoot/config.py` alebo rozšíriť CLI
- Pridať podporu `.xmp` / DNG
- InsightFace / ONNX GPU ako alternatíva k FER
- Náhľad pred exportom v jednoduchom UI
