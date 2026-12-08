# Car Scan

**Live: https://carscan.mridulmerges.ca**

Point your phone at a car. It lights up, and you get what it is, what shape it's in and what it's worth, like scanning a ride in an open-world game.

Everything runs in your browser. A segmentation model outlines the car, CLIP guesses the make and model and grades the condition, and a small built-in price table turns that into an **estimated value (not Kelley Blue Book)**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mridulsharma2002/car-scan/blob/main/notebooks/train_car_scanner.ipynb) ← how you'd train the segmentation model yourself · [training results](docs/training-results.md) (mask mAP@50 0.67 on held-out test images)

## What you can do

| | |
|---|---|
| **Open camera** | Back camera on a phone (or a webcam). Aim, tap **Scan**, the frame freezes and gets scanned. |
| **Upload a photo** | Any picture of a car. Also works by dragging a file onto the page or pasting an image. This is the laptop path. |
| **Several cars** | Up to four vehicles are outlined. Tap one to see its card. |

## How it works

1. **Freeze a frame.** The photo is shrunk to at most 960 px and handed to a Web Worker, so the page stays smooth.
2. **Find the car.** [DETR ResNet-50](https://huggingface.co/Xenova/detr-resnet-50) (Apache-2.0) puts a box round every car and truck. [SlimSAM](https://huggingface.co/Xenova/slimsam-77-uniform) (Apache-2.0) then traces the exact outline inside each box, which is drawn over the photo. The first version used DETR's panoptic mode alone; on a real test photo (a Model S Plaid next to a Corvette ZR1X on an open airfield) it labelled the whole picture as background and found no cars, while the box model found both at 100% confidence.
3. **Name it.** The car is cropped out and given to [CLIP ViT-B/32](https://huggingface.co/Xenova/clip-vit-base-patch32) (MIT). CLIP turns the picture and a sentence like "a photo of a Honda Civic, a compact car" into lists of numbers and measures how close they are. The closest of 102 cars wins, and the percentage is how far ahead it was.
4. **Guess the years.** Same trick, with sentences like "a photo of a 2015 Honda Civic" for a few year ranges.
5. **Grade it.** Same trick again with seven sentences (spotless, clean, dirty, scratched, dented, rusty, wrecked), mapped to Excellent / Good / Fair / Rough / Salvage.
6. **Price it.** `src/data/cars.json` holds a hand-typed approximate US sticker price for each car. Value = sticker price × age curve × condition (`src/catalog.js`): the first year loses 16%, each later year about 12% (less for cars that hold value, like a Tacoma), never below 7%. The range comes from the oldest and newest year in the guessed range, widened by 8% each way.

Models run with [Transformers.js](https://github.com/huggingface/transformers.js) 4.3.2 on WebAssembly. They are downloaded from Hugging Face the first time (about 200 MB in total) and cached by the browser after that.

### Optional: your own YOLO car finder

If `public/models/car-seg/config.json` exists, the app uses that YOLO-seg ONNX model instead of DETR + SAM. It is about 12 MB instead of about 55 MB and a lot faster. The [notebook](notebooks/train_car_scanner.ipynb) exports one (section 4): unzip `car-seg.zip` into `public/models/` and rebuild. That folder is in `.gitignore` on purpose: Ultralytics YOLO weights are AGPL-3.0, so read that licence before you commit or deploy them.

## The notebook

[`notebooks/train_car_scanner.ipynb`](notebooks/train_car_scanner.ipynb) is the training story, made for a free Colab T4 GPU:

- loads the public Carparts-seg dataset (about 3,800 car photos, 23 hand-traced parts, downloads itself)
- fine-tunes YOLO11n-seg on it
- shows training curves, test scores and predictions on unseen photos
- exports to ONNX and packs it for the browser

The parts model it trains is **not** wired into the app yet. The app can use the plain car model the notebook also exports (see above).

## Limits (honest list)

- **Make and model is a guess.** CLIP was never trained to tell cars apart. It mixes up look-alikes (most compact SUVs), and it only knows the 102 cars on the list, so anything else gets the nearest wrong answer. Under 30% it is marked "Best guess".
- **The year range is a weaker guess** than the model. Generations of one car often look the same to CLIP.
- **Condition is a rough guess** from one photo. It cannot see mileage, the engine, the interior, accident history or the other side of the car. Shadows and reflections can read as damage.
- **The price is an estimated value — not Kelley Blue Book.** There is no free public KBB API and this app does not call any pricing service. It is a hand-typed table of approximate US prices in USD and one depreciation formula. No trim levels, mileage, options or local market. Collector cars and exotics are especially wrong. Do not buy or sell a car off this number.
- **Speed.** The default models run on the CPU (WebAssembly). Expect a few seconds per scan on a laptop and longer on a phone, plus a large first download. Older phones may run out of memory.
- **It scans a frozen frame**, not live video.
- **No built-in demo photos yet.** Add freely licensed ones in `public/demo/` and list them in `src/demos.js` (with credit).

## How this was tested

Stated plainly, because the build machine could not reach Hugging Face:

- The **YOLO path** (step 2 with a real YOLO11n-seg ONNX export) was run for real in headless Chromium: real masks on a real street photo.
- The **default DETR and CLIP code** was run end to end only against stand-in model files with the right shapes and made-up weights. That checks the plumbing, not the answers. The first real run of DETR + CLIP happens in your browser.
- The notebook's code was smoke-tested on a CPU with a tiny slice of the data, not with a full Colab run.

## Run locally

```
npm install
npm run dev          # http://localhost:5173
```

Phones need HTTPS for the camera, so test the camera on a deployed copy or through a tunnel. Upload works anywhere.

## Deploy (Cloudflare Workers static assets)

```
npm run deploy       # vite build + wrangler deploy
```

Pushes to `main` deploy automatically through Cloudflare Workers Builds to **carscan.mridulmerges.ca**. A small Worker (`worker/index.js`) serves the site and passes the model downloads through `/hf/`, because Hugging Face blocks browser downloads from some hosts (it refused `*.workers.dev`).

## Privacy

Photos and camera frames never leave your device. The only downloads are the model files (from Hugging Face, passed through this site's own `/hf/` path) and the ONNX runtime (from jsDelivr). Nothing is uploaded and nothing is saved.

## Credits

- DETR: Facebook AI Research, ONNX build by Xenova (Apache-2.0)
- SlimSAM: Zigeng Chen et al., ONNX build by Xenova (Apache-2.0)
- CLIP: OpenAI, ONNX build by Xenova (MIT)
- Fonts: Barlow, Barlow Condensed (OFL), IBM Plex Mono (OFL)

Inspired by GTA. Not made by or affiliated with Rockstar Games. Not affiliated with Kelley Blue Book. Car names are trademarks of their makers and are used only to label guesses.
