# Run the BreakHis app on your own computer

**Research use only. Not a medical device.** The app takes one breast-tissue microscope photo and answers in two
steps: benign or malignant, and, if malignant, ductal, lobular, mucinous or papillary carcinoma. It also shows
Grad-CAM heatmaps. Everything runs on your computer: no cluster, no cloud.

You need three things that are not in this repository:

| What | Size | Where it comes from |
| --- | ---: | --- |
| Code | 336 MB | This repository (`main`) |
| Fitted model heads and 10 labelled sample photos | 14 MB | A private zip from Sahith (`breakhis-app-private.zip`) |
| UNI2-h and CONCH encoder weights | 3.5 GB | Hugging Face, with **your own** approved access (license CC-BY-NC-ND 4.0: they may not be passed on) |

## What your computer needs

- **System:** a Mac with Apple silicon (M1 or later), Linux, or Windows 10/11 through WSL2 with Ubuntu. Intel Macs
  can't run it, because PyTorch 2.6 has no build for them.
- **Memory:** 8 GB RAM at minimum; 16 GB is comfortable. The models take about 4 GB.
- **Disk:** about 10 GB free: 3.5 GB of weights, 0.7 GB for Python packages, 0.6 GB for web packages, plus room
  for downloads. On Linux the PyTorch build includes NVIDIA CUDA libraries and needs a few GB more.
- **GPU:** optional. The app uses an NVIDIA GPU or an Apple-silicon GPU when it finds one, and the CPU otherwise.
- **Tools:**

| Tool | Check | Install |
| --- | --- | --- |
| git | `git --version` | macOS: `xcode-select --install` · Ubuntu: `sudo apt install git` |
| curl | `curl --version` | Ubuntu: `sudo apt install curl` |
| uv | `uv --version` | `curl -LsSf https://astral.sh/uv/install.sh \| sh` (macOS: `brew install uv`) |
| Node.js 20.9 or newer | `node --version` | https://nodejs.org (LTS), or `nvm install --lts` |
| pnpm | `pnpm --version` | `corepack enable` (or `npm install -g pnpm`) |

uv downloads Python 3.11 by itself if it is missing.

**Windows:** run `wsl --install` in an administrator PowerShell, restart, and open the Ubuntu terminal. Do every
step below inside Ubuntu, and clone into your Linux home folder (`~`), not under `/mnt/c`, which is much slower.
The app then opens in your normal Windows browser at http://localhost:3000.

## Steps

### 1. Get access to the two encoders on Hugging Face (once)

1. Create or log in to a Hugging Face account.
2. Open https://huggingface.co/MahmoodLab/UNI2-h and https://huggingface.co/MahmoodLab/CONCH. On each page, fill in
   the access form and accept the terms. Wait until each page shows that you have access.
3. Create a **Read** token at https://huggingface.co/settings/tokens.

Hugging Face needs the token only while setup downloads the weights. The app itself runs offline.

### 2. Get the private package

Ask Sahith for `breakhis-app-private.zip`, and keep it private: don't commit it or post it. It holds the fitted
model heads, the model card and 10 sample photos with their true labels. It contains no encoder weights.

### 3. Clone and set up (once, 5–20 minutes, mostly the 3.5 GB download)

```bash
git clone https://github.com/Sahith59/MagSet-Histo.git
cd MagSet-Histo
export HF_TOKEN=hf_your_read_token          # the token from step 1; it is not saved anywhere
app/setup.sh --share ~/Downloads/breakhis-app-private.zip
```

`app/setup.sh` works in four steps and stops with a clear message if anything is missing:

1. Creates `app/api/.venv` (Python 3.11, PyTorch, UNI2-h and CONCH code).
2. Unpacks the package into `.local/` after checking every file's SHA-256, then downloads UNI2-h and CONCH at the
   exact versions the model was trained with and checks their SHA-256.
3. Installs the web app's packages.
4. Runs the API's 89 unit tests.

If a download is interrupted, run the same command again: it resumes and skips files that are already verified.

### 4. Start the app (every time)

```bash
app/start.sh
```

It starts the API on http://127.0.0.1:8000 and the web app on http://localhost:3000. It waits until the model has
loaded, then opens your browser. Press **Ctrl+C** in that terminal to stop both servers.

- `app/start.sh --no-browser`: don't open a browser.
- `APP_DEVICE=cpu app/start.sh`: force the CPU.
- Logs are in `.local/app-logs/api.log` and `.local/app-logs/web.log`.

### 5. Try it

Drag a photo onto **Add photos** and press **Analyze**. Ten test photos are in `.local/app-samples/`, and their true
labels are in `.local/app-samples/samples.json`. The app expects BreakHis-style H&E photos (700 × 460 px, 40×–400×).
Other images are analysed too, but with a warning, and the model was never validated on them.

## What to expect

Measured on a fresh clone with exactly these steps:

| Machine | Model load | Per photo, with Grad-CAM++ |
| --- | ---: | ---: |
| Apple M4 Pro, GPU (MPS) | 15 s | 0.3 s (the first photo 1.4 s) |
| Apple M4 Pro, CPU only | 14 s | 0.6–1.0 s |

A typical laptop CPU will be several times slower, roughly a few seconds per photo, but it works. The API needs
about 4 GB of RAM.

On held-out test patients the model gets 70.0% of five-category answers right (benign plus four carcinoma types)
and 92.4% of benign-vs-malignant answers right (mean of 10 patient splits). Rare types (lobular, mucinous, papillary)
are often called ductal. The **Models** and **Method** pages in the app give the details.

## Troubleshooting

| Message | Fix |
| --- | --- |
| `Hugging Face refused MahmoodLab/...` | Access isn't granted yet, or `HF_TOKEN` belongs to a different account. Check both model pages while logged in, then rerun `app/setup.sh` |
| `no model bundle at .../bundles/...` | Run `app/setup.sh --share PATH/TO/breakhis-app-private.zip` |
| `... does not match its SHA-256 ...` | The package or a download is damaged. Ask for a new package, or delete the file named in the message and rerun setup |
| `this Mac has an Intel processor` | Use an Apple-silicon Mac, Linux, or Windows with WSL2 |
| `port 8000 (or 3000) is already in use` | The app or another program is already running there. Stop it; the web app must use port 3000 |
| `not enough disk space` | Free the amount it names, then rerun setup |
| The page loads but says the API is offline | Check `.local/app-logs/api.log`. The model may still be loading on a slow CPU |

Linux and WSL2 run the same scripts as macOS, but so far they have been tested end to end only on macOS (Apple silicon).

## For the person sharing the app

On the computer that has the private files in `.local/` (fitted bundle and sample photos):

```bash
app/api/.venv/bin/python app/api/tools/share_assets.py package
```

This writes `.local/share/breakhis-app-private.zip`, with a SHA-256 for every file. Send it privately, for example
as a direct file or a private Drive link. Never send the UNI2-h or CONCH weights themselves: each person gets
them from Hugging Face.
