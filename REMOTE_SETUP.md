# Remote conversion server setup (filmcutter)

These commands are for the user to run manually in a PowerShell session on
`filmcutter`; shadowshelf does not install anything on the server. The target
root is `C:\Users\dm5635\shadowshelf` and all temporary conversion artefacts,
job chunks, logs, worker temp files, and Hugging Face model cache stay inside
that directory.

The server has an Intel i7-10700 (16 logical CPUs), 32 GB RAM, an NVIDIA
GeForce GTX 1660 Ti (6 GB VRAM) and driver 610.88. Do not run full-scale jobs
through the existing Python interpreter from `C:\Users\xn2402\...`; create the
dedicated venv below. The worker clamps CodeFormulaV2 to the configured
`pipeline.formula_max_tokens` and skips unnecessary Tesseract OSD subprocesses
for explicit OCR languages; see the remote tuning notes in `README.md`.

The default Linux-side configuration (`~/conf/shadowshelf/shadowshelf.yml`,
linked to `~/.config/shadowshelf/config.yml`) runs one detached worker with
`threads: 8`, `batch_size: 2` and Windows priority `below_normal`. Each Docling
worker loads its own full model set and peaks around 3-5 GB VRAM in fp16 plus
13-14 GB system RAM. A second worker on the 6 GB GTX 1660 Ti duplicates model
and activation memory, spills into shared memory and pressures host RAM; one
worker uses the same GPU pipeline (staged layout/OCR/table/formula execution)
without that contention. If a worker hits CUDA out-of-memory on the 6 GB card,
lower `batch_size` first; if the server has a 12 GB+ GPU with ample host RAM
later, raise `workers` cautiously.

## 1. Install Python 3.12 and Tesseract

Open a PowerShell where `winget` is available (use an elevated shell if the
installer requests it):

```powershell
winget install -e --id Python.Python.3.12 --scope user
winget install -e --id UB-Mannheim.TesseractOCR
```

Start a new PowerShell after `winget` finishes so PATH updates. Verify:

```powershell
py -3.12 --version
& 'C:\Program Files\Tesseract-OCR\tesseract.exe' --version
```

If Python was installed under the user profile instead of the launcher, use
`$env:LOCALAPPDATA\Programs\Python\Python312\python.exe` explicitly below.

## 2. Create the project venv and install GPU Docling

```powershell
$root = 'C:\Users\dm5635\shadowshelf'
New-Item -ItemType Directory -Force -Path $root | Out-Null
py -3.12 -m venv "$root\.venv"
$py = "$root\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip

# CUDA-enabled PyTorch first so Docling keeps the GPU build.
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install "docling==2.157.0" pypdfium2 PyYAML

& $py -c "import torch; print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available(), 'device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
& $py -c "from importlib.metadata import version; print('docling', version('docling'))"
```

Expected: `cuda_available True` and device `NVIDIA GeForce GTX 1660 Ti`.

## 3. Tesseract German language data

Ubuntu/Debian packages usually include `deu`; the Windows installer may only
include `eng`/`osd`. Install the fast German model next to the existing
English model (adjust the tessdata directory if your installer used a
different location):

```powershell
$tessdata = 'C:\Program Files\Tesseract-OCR\tessdata'
Invoke-WebRequest -Uri 'https://github.com/tesseract-ocr/tessdata_fast/raw/main/deu.traineddata' -OutFile "$tessdata\deu.traineddata"
& 'C:\Program Files\Tesseract-OCR\tesseract.exe' --list-langs
```

Expected output includes `eng` and `deu`.

If `tesseract` is not on the PATH seen by SSH sessions, set this in
`~/.config/shadowshelf/config.yml` (the link to
`/home/dm5635/conf/shadowshelf/shadowshelf.yml`) on the Linux side instead:

```yaml
remote:
  tesseract_cmd: C:/Program Files/Tesseract-OCR/tesseract.exe
  tessdata_prefix: C:/Program Files/Tesseract-OCR/tessdata
```

## 4. Pre-cache the Docling models

The worker forces offline Hugging Face loading, so download the local model
repos once into the project cache. Note that the table-structure model uses
`docling-project/docling-models` at revision `v2.3.0`, not `main`; downloading
only `main` causes `LocalEntryNotFoundError` in offline mode.

```powershell
$root = 'C:\Users\dm5635\shadowshelf'
$py = "$root\.venv\Scripts\python.exe"
$env:HF_HOME = "$root\.cache\huggingface"
& $py -c "from huggingface_hub import snapshot_download as d; d(repo_id='docling-project/docling-models', revision='v2.3.0'); [d(repo_id=r) for r in ('docling-project/docling-layout-heron','docling-project/CodeFormulaV2')]"
```

The cache is at `C:\Users\dm5635\shadowshelf\.cache\huggingface` and is reused
by the worker started from `shadowshelf push`. The worker sets
`USE_HUB_KERNELS=NO` so Transformers does not attempt to download extra
community GPU kernels (such as `kernels-community/activation`) in offline mode.

## 5. Verify from the Linux side

```sh
shadowshelf status
shadowshelf doctor
shadowshelf push --only TEST_KEY --verbose
shadowshelf status
shadowshelf pull --only TEST_KEY --verbose
```

`shadowshelf push` uploads `shadowshelf_remote.py` and
`shadowshelf_docling_worker.py` to the remote root and starts the detached
worker. Remote status is shown by `shadowshelf status`; incomplete/error jobs
can be retried by pushing again after fixing the cause (completed outputs wait
for `shadowshelf pull`).

## Cleanup note

All server-side temporary data is kept under `C:\Users\dm5635\shadowshelf`:

- `incoming/` — uploaded PDFs and manifests, removed after processing;
- `jobs/<attachmentkey>/` — resumable page chunks, removed after completion;
- `out/` — completed Markdown/metadata plus `<key>.assets.zip` figure/OCR
  archive awaiting `shadowshelf pull`;
- `workers/` — per-process worker status files used by `shadowshelf status`;
- `locks/` — per-job locks so multiple workers claim jobs without duplicating
  work;
- `logs/` — shared worker log (`worker.log`);
- `tmp/` — Docling/Tesseract temporary files;
- `.cache/huggingface/` — pre-cached local models.
